"""PPO training and held-out evaluation for the learned candidate scorer.

    python -m mental_map_agent.train --out runs/ppo
    python -m mental_map_agent.train --out runs/ppo_jepa --jepa 0.5
    python -m mental_map_agent.train --evaluate runs/ppo/model.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .adapters.minigrid_adapter import MiniGridAdapter
from .envs.multi_key_rooms import MultiKeyRoomsEnv
from .nav.config import NavConfig
from .nav.controller import MiniGridController
from .policy.base_policy import DecisionPolicy
from .policy.heuristic_policy import HeuristicPolicy
from .runner import AgentLoop, EpisodeRunner, warm_up

# Training draws seeds below this; evaluation starts here, so they never mix.
HELD_OUT_SEED = 1_000_000_000


def make_loop() -> AgentLoop:
    return AgentLoop(MiniGridAdapter(MultiKeyRoomsEnv()), MiniGridController(), NavConfig())


def _worker(pipe, count: int, seed: int) -> None:
    from .macro_env import MacroStepEnv

    warm_up()
    rng = np.random.default_rng(seed)
    envs = [MacroStepEnv(make_loop()) for _ in range(count)]
    fresh = lambda env: env.reset(seed=int(rng.integers(HELD_OUT_SEED)))[0]
    stack = lambda items: {k: np.stack([o[k] for o in items]) for k in items[0]}
    pipe.send(stack([fresh(env) for env in envs]))
    while True:
        actions = pipe.recv()
        if actions is None:
            return
        observations, rewards, dones, infos = [], [], [], []
        for env, action in zip(envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            observations.append(fresh(env) if done else obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info if done else None)
        pipe.send((stack(observations), np.float32(rewards), np.float32(dones), infos))


class VectorMacroEnv:
    def __init__(self, workers: int, per_worker: int, seed: int):
        context = mp.get_context("forkserver")
        self.per_worker = per_worker
        self.pipes, self.processes = [], []
        for index in range(workers):
            ours, theirs = context.Pipe()
            process = context.Process(
                target=_worker, args=(theirs, per_worker, seed * 1000 + index), daemon=True
            )
            process.start()
            self.pipes.append(ours)
            self.processes.append(process)

    def reset(self) -> Dict[str, np.ndarray]:
        return self._merge([pipe.recv() for pipe in self.pipes])

    @staticmethod
    def _merge(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def step(self, actions: np.ndarray):
        for index, pipe in enumerate(self.pipes):
            pipe.send(actions[index * self.per_worker : (index + 1) * self.per_worker])
        parts = [pipe.recv() for pipe in self.pipes]
        return (
            self._merge([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
            [info for p in parts for info in p[3] if info is not None],
        )

    def close(self) -> None:
        for pipe in self.pipes:
            pipe.send(None)
        for process in self.processes:
            process.join(timeout=5)


def train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn

    from .policy.learned_policy import VALUE_SCALE, CandidateScorer

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    model = CandidateScorer(jepa=args.jepa > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, eps=1e-5)
    envs = VectorMacroEnv(args.workers, args.envs_per_worker, args.seed)
    n, horizon = args.workers * args.envs_per_worker, args.horizon
    iterations = args.macro_steps // (n * horizon)
    obs = {k: torch.from_numpy(v) for k, v in envs.reset().items()}

    recent: deque = deque(maxlen=400)
    primitive_steps = episodes = 0
    started = time.time()
    log = open(out / "curve.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(
        ["macro_steps", "episodes", "success_rate", "episode_steps", "entropy", "jepa", "seconds"]
    )

    for iteration in range(iterations):
        remaining = 1.0 - iteration / iterations
        entropy_weight = args.entropy * remaining
        for group in optimizer.param_groups:
            group["lr"] = args.lr * remaining

        store: Dict[str, List[Any]] = {
            k: [] for k in ("map", "candidates", "mask", "next_map", "action", "logp",
                            "value", "reward", "done")
        }
        for _ in range(horizon):
            with torch.no_grad():
                policy, value, _ = model(obs["map"], obs["candidates"], obs["mask"])
                action = policy.sample()
            following, reward, done, infos = envs.step(action.numpy())
            for key in ("map", "candidates", "mask"):
                store[key].append(obs[key])
            obs = {k: torch.from_numpy(v) for k, v in following.items()}
            store["next_map"].append(obs["map"])
            store["action"].append(action)
            store["logp"].append(policy.log_prob(action))
            store["value"].append(value)
            store["reward"].append(torch.from_numpy(reward))
            store["done"].append(torch.from_numpy(done))
            for info in infos:
                recent.append((info["success"], info["primitive_steps"]))
                episodes += 1

        with torch.no_grad():
            _, last_value, _ = model(obs["map"], obs["candidates"], obs["mask"])
        advantages, gae = [], torch.zeros(n)
        for t in reversed(range(horizon)):
            alive = 1.0 - store["done"][t]
            following_value = last_value if t == horizon - 1 else store["value"][t + 1]
            delta = store["reward"][t] + args.gamma * following_value * alive - store["value"][t]
            gae = delta + args.gamma * args.gae_lambda * alive * gae
            advantages.append(gae)
        batch = {k: torch.cat(v) for k, v in store.items()}
        advantage = torch.cat(advantages[::-1])
        returns = advantage + batch["value"]

        entropies, jepa_losses = [], []
        for _ in range(args.epochs):
            for index in torch.randperm(n * horizon).split(args.minibatch):
                policy, value, z = model(
                    batch["map"][index], batch["candidates"][index], batch["mask"][index]
                )
                ratio = (policy.log_prob(batch["action"][index]) - batch["logp"][index]).exp()
                gain = advantage[index]
                gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                actor = -torch.min(
                    ratio * gain, ratio.clamp(1 - args.clip, 1 + args.clip) * gain
                ).mean()
                critic = 0.5 * ((value - returns[index]) / VALUE_SCALE).pow(2).mean()
                # Categorical.entropy() is NaN with -inf logits; masked terms are 0.
                entropy = -(policy.probs * policy.logits.clamp(min=-1e9)).sum(-1).mean()
                loss = actor + 0.5 * critic - entropy_weight * entropy
                if args.jepa > 0:
                    # Auto-reset replaces the map after `done`: nothing to predict.
                    alive = batch["done"][index] == 0
                    chosen = batch["candidates"][index][torch.arange(len(index)),
                                                        batch["action"][index]]
                    aux = model.jepa_loss(
                        z[alive], chosen[alive], batch["next_map"][index][alive]
                    )
                    loss = loss + args.jepa * aux
                    jepa_losses.append(aux.item())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
                if args.jepa > 0:
                    model.update_target()
                entropies.append(entropy.item())

        primitive_steps = (iteration + 1) * n * horizon
        success, steps = np.mean(recent, axis=0) if recent else (0.0, 0.0)
        writer.writerow(
            [primitive_steps, episodes, f"{success:.4f}", f"{steps:.2f}",
             f"{np.mean(entropies):.4f}",
             f"{np.mean(jepa_losses):.4f}" if jepa_losses else "", f"{time.time() - started:.0f}"]
        )
        log.flush()
        if iteration % 10 == 0 or iteration == iterations - 1:
            print(
                f"{primitive_steps:>8} macro steps  success {success:.3f}  "
                f"steps {steps:6.1f}  {time.time() - started:.0f}s", flush=True,
            )
            torch.save({"model": model.state_dict(), "jepa": args.jepa > 0}, out / "model.pt")
    log.close()
    envs.close()


class NearestFrontierPolicy(HeuristicPolicy):
    """Ablation: Phase 1 priorities, but frontiers ranked by distance alone."""

    def __init__(self) -> None:
        super().__init__(alpha=0.0, stickiness=0.0)


def _evaluate_shard(job) -> List[Any]:
    name, checkpoint, seeds = job
    warm_up()
    policy: DecisionPolicy
    if checkpoint is not None:
        import torch

        from .policy.learned_policy import LearnedPolicy

        torch.set_num_threads(1)
        policy = LearnedPolicy.load(checkpoint)
    else:
        policy = {"heuristic": HeuristicPolicy, "nearest_frontier": NearestFrontierPolicy}[name]()
    runner = EpisodeRunner(make_loop(), policy)
    results = [runner.run(seed) for seed in seeds]
    # An unsolved episode costs the full budget, so giving up is never cheap.
    budget = runner.loop.adapter.env.unwrapped.max_steps
    return [(r.success, r.steps if r.success else budget) for r in results]


def evaluate(checkpoints: List[Path], episodes: int, workers: int) -> Dict[str, Dict[str, Any]]:
    """Paired comparison on the same held-out layouts for every policy."""
    policies = {"heuristic": None, "nearest_frontier": None}
    policies.update({str(path): path for path in checkpoints})
    seeds = np.arange(HELD_OUT_SEED, HELD_OUT_SEED + episodes).tolist()
    shards = [seeds[i::workers] for i in range(workers)]
    jobs = [(name, path, shard) for name, path in policies.items() for shard in shards]
    with mp.get_context("forkserver").Pool(workers) as pool:
        outputs = pool.map(_evaluate_shard, jobs, chunksize=1)

    report: Dict[str, Dict[str, Any]] = {}
    baseline: Optional[np.ndarray] = None
    for index, name in enumerate(policies):
        parts = outputs[index * workers : (index + 1) * workers]
        success, steps = np.concatenate([np.array(p, dtype=float) for p in parts]).T
        report[name] = {
            "success_rate": float(success.mean()),
            "mean_steps": float(steps.mean()),
        }
        if baseline is None:
            baseline = steps
        else:
            delta = steps - baseline
            report[name]["steps_vs_heuristic"] = float(delta.mean())
            report[name]["steps_vs_heuristic_se"] = float(delta.std(ddof=1) / len(delta) ** 0.5)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--evaluate", type=Path, nargs="*", help="checkpoints to compare")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--jepa", type=float, default=0.0, help="auxiliary loss weight")
    parser.add_argument("--macro-steps", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    # Undiscounted: the time penalty alone prices delay. A discount per macro
    # step would charge for decisions made rather than for steps walked.
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    args = parser.parse_args()

    if args.evaluate is not None:
        report = evaluate(args.evaluate, args.episodes, args.workers)
        print(json.dumps(report, indent=2))
    else:
        train(args)


if __name__ == "__main__":
    main()
