"""PPO training and paired evaluation of the learned decisions in 3D.

    python -m cube_room_agent.train_explorer --out runs/explorer
    python -m cube_room_agent.train_explorer --out runs/explorer --resume
    python -m cube_room_agent.train_explorer --out runs/explorer_jepa --jepa 0.5
    python -m cube_room_agent.train_explorer --evaluate runs/explorer/model.pt
    python -m cube_room_agent.train_explorer --evaluate runs/explorer/model.pt --tsdf

Training maps the world by ray casting, which is several times faster than the
TSDF pipeline. `--tsdf` evaluates on the real one, which is what counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from .core.candidate import Candidate
from .core.mental_map import MentalMapState
from .nav.config import load_yaml
from .policy.explorer import (
    CommittedExplorer,
    ExplorerNet,
    Foresight,
    LearnedExplorer,
    Observation,
    as_batch,
    encode,
    shortlist,
)
from .policy.heuristic_policy import HeuristicPolicy
from .runner import CONFIG_DIR, AgentLoop, EpisodeRunner, make_miniworld_loop, warm_up
from .train import HELD_OUT_SEED

CONFIG = CONFIG_DIR / "miniworld_slam.yaml"
# Rewards and values count thousands of control steps, so they are of order one.
STEP_COST = 1e-3
# Charged on top of the shortest finish when an episode ends unsolved.
UNSOLVED_COST = 1.0


class _AskingPolicy(CommittedExplorer):
    """Notes down the options whenever there is something to decide."""

    def reset(self) -> None:
        super().reset()
        self.options: List[Candidate] = []

    def decide(self, state: MentalMapState, options: List[Candidate]) -> Candidate:
        self.options, scores = shortlist(self, state, options)
        self.observation = encode(self, state, self.options, scores)
        return self.options[0]

    def _note(self, state: MentalMapState, choice: Optional[Candidate]) -> None:
        if not self.options:  # Otherwise `settle` follows with the actual choice.
            super()._note(state, choice)

    def settle(self, state: MentalMapState, index: int) -> Candidate:
        option, self.options = self.options[index], []
        self._note(state, option)
        return option


class ExplorationEnv:
    """The agent loop, paused whenever there is something to decide.

    The interface mirrors gymnasium's, except that an episode may finish without
    ever offering a choice; `reset` then moves on to the next seed.
    """

    def __init__(self, loop: AgentLoop, policy: Dict[str, Any], max_steps: int):
        self.loop = loop
        self.max_steps = max_steps
        self.policy = _AskingPolicy(**policy)

    def reset(self, rng: np.random.Generator) -> Observation:
        while True:
            self.seed = int(rng.integers(HELD_OUT_SEED))
            self.loop.reset(self.seed)
            self.policy.reset()
            self.steps = 0
            self._idle = 0
            observation, _, done, _ = self._run()
            if not done:
                return observation

    def step(self, index: int) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        plan, reason = self._pending
        self.loop.commit(plan, self.policy.settle(self.loop.state, index), reason)
        return self._run()

    def _run(self) -> Tuple[Optional[Observation], float, bool, Dict[str, Any]]:
        loop, before = self.loop, self.steps
        success = False
        while True:
            reason = loop.replan_reason()
            if reason is not None:
                plan = loop.plan()
                choice = self.policy.select(loop.state, plan.candidates)
                if self.policy.options:
                    self._pending = plan, reason
                    observation = self.policy.observation
                    rest, first, carrying, doors = loop.adapter.shortest_finish()
                    observation["oracle"] = np.array(
                        [-rest * STEP_COST, -first * STEP_COST, carrying, doors / 4], np.float32
                    )
                    return observation, (before - self.steps) * STEP_COST, False, {}
                loop.commit(plan, choice, reason)
                self._idle = self._idle + 1 if choice is None else 0
            success = loop.act().terminated
            self.steps += 1
            if success or self.steps >= self.max_steps or self._idle > loop.config.rescan_steps:
                break
        reward = (before - self.steps) * STEP_COST
        if not success:
            reward -= UNSOLVED_COST + loop.adapter.shortest_finish()[0] * STEP_COST
        return None, reward, True, {"success": success, "steps": self.steps, "seed": self.seed}


class _Player:
    """Plays the current policy and keeps its episode between batches."""

    def __init__(self, args: argparse.Namespace, seed: int):
        self.rng = np.random.default_rng(seed)
        config = load_yaml(CONFIG)
        loop = make_miniworld_loop(config, raycast=True)
        self.env = ExplorationEnv(loop, config["policy"], args.max_steps)
        self.gae_lambda = args.gae_lambda
        self.foresee = args.jepa > 0
        self.observation = self.env.reset(self.rng)

    @torch.no_grad()
    def play(self, net: ExplorerNet, decisions: int):
        """A batch of decisions, and (success, steps, seed) of the episodes that ended."""
        rows: List[Observation] = []
        actions, logps, values, rewards, dones, finished = [], [], [], [], [], []
        for _ in range(decisions):
            choice, value = net(as_batch(self.observation))
            action = choice.sample()
            rows.append(self.observation)
            actions.append(int(action))
            logps.append(float(choice.log_prob(action)))
            values.append(float(value))
            self.observation, reward, done, info = self.env.step(int(action))
            rewards.append(reward)
            dones.append(done)
            if done:
                finished.append((info["success"], info["steps"], info["seed"]))
                self.observation = self.env.reset(self.rng)
        values.append(float(net(as_batch(self.observation))[1]))

        # Undiscounted: the cost per step alone prices delay.
        advantages, running = np.zeros(decisions, np.float32), 0.0
        for t in reversed(range(decisions)):
            alive = 1.0 - dones[t]
            delta = rewards[t] + alive * values[t + 1] - values[t]
            running = delta + self.gae_lambda * alive * running
            advantages[t] = running
        batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        if self.foresee:
            batch["next_map"] = np.stack([row["map"] for row in (*rows[1:], self.observation)])
            batch["alive"] = 1.0 - np.array(dones, np.float32)
        batch.update(
            action=np.array(actions), logp=np.float32(logps), advantage=advantages,
            value=np.float32(values[:-1]),
        )
        return {k: torch.from_numpy(v) for k, v in batch.items()}, finished


def _average(*tensors: torch.Tensor) -> None:
    """Replace each tensor by its mean over all workers."""
    flat = torch.cat([t.reshape(-1) for t in tensors])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    for tensor, part in zip(tensors, flat.split([t.numel() for t in tensors])):
        tensor.copy_(part.view_as(tensor))


def _learn(rank: int, args: argparse.Namespace, meeting_point: str) -> None:
    """One worker. All of them play, average their gradients, and stay identical."""
    os.nice(10)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{meeting_point}", rank=rank, world_size=args.workers
    )
    torch.manual_seed(args.seed)
    net = ExplorerNet()
    foresight = Foresight(net) if args.jepa > 0 else None
    head = [*net.focus.parameters(), *net.correct.parameters(), net.trust]
    ids = {id(p) for p in head}
    optimizer = torch.optim.Adam(
        [
            {"params": [p for p in net.parameters() if id(p) not in ids], "rate": args.lr},
            # Starts at zero, so it gets small gradients and needs larger steps.
            {"params": head, "rate": args.head_lr},
        ]
    )
    if foresight is not None:
        predictor = list(foresight.predictor.parameters())
        optimizer.add_param_group({"params": predictor, "rate": args.lr})
    checkpoint = args.out / "model.pt"
    start, spent, episodes = 0, 0.0, 0
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["explorer"])
        if foresight is not None:
            foresight.load_state_dict(saved["foresight"])
        optimizer.load_state_dict(saved["optimizer"])
        start, spent, episodes = saved["iteration"], saved["seconds"], saved["episodes"]

    seed = args.seed * 1_000_003 + start * 1009 + rank
    torch.manual_seed(seed)
    warm_up()
    player = _Player(args, seed)
    per_worker = args.batch // args.workers
    iterations = args.decisions // (per_worker * args.workers)
    recent: Deque[Tuple[bool, int, int]] = deque(maxlen=300)
    started = time.time() - spent

    for iteration in range(start, iterations):
        remaining = 1.0 - iteration / iterations
        for group in optimizer.param_groups:
            group["lr"] = group["rate"] * max(remaining, 0.05)
        clock = time.time()
        batch, finished = player.play(net, per_worker)
        played = time.time() - clock
        stats = _update(net, foresight, optimizer, batch, args, args.entropy * remaining)
        everyone: List[Any] = [None] * args.workers
        dist.all_gather_object(everyone, finished)
        if rank != 0:
            continue

        done = [episode for part in everyone for episode in part]
        recent.extend(done)
        episodes += len(done)
        for ok, count, layout in done:
            if not ok:
                print(f"unsolved: seed {layout} after {count} steps", flush=True)
        steps = np.array([count for _, count, _ in recent] or [np.nan], dtype=float)
        row = {
            "decisions": (iteration + 1) * per_worker * args.workers, "episodes": episodes,
            "success_rate": f"{np.mean([ok for ok, _, _ in recent] or [np.nan]):.4f}",
            "steps": f"{steps.mean():.0f}", "steps_se": f"{steps.std() / len(steps) ** 0.5:.0f}",
            **{k: f"{v:.4f}" for k, v in stats.items()},
            "trust": f"{net.trust.exp().item():.2f}", "play_s": f"{played:.0f}",
            "seconds": f"{time.time() - started:.0f}",
        }
        with open(args.out / "curve.csv", "a", newline="") as log:
            writer = csv.DictWriter(log, row)
            if iteration == 0:
                writer.writeheader()
            writer.writerow(row)
        print("  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
        saved = {
            "explorer": net.state_dict(), "optimizer": optimizer.state_dict(),
            "iteration": iteration + 1, "seconds": time.time() - started, "episodes": episodes,
        }
        if foresight is not None:
            saved["foresight"] = foresight.state_dict()
        torch.save(saved, args.out / "partial.pt")
        os.replace(args.out / "partial.pt", checkpoint)  # Never leaves half a file behind.
        if (iteration + 1) % args.keep_every == 0:
            torch.save({"explorer": net.state_dict()}, args.out / f"model_{row['decisions']}.pt")
    dist.destroy_process_group()


def train(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "model.pt"
    if checkpoint.exists() and not args.resume:
        raise SystemExit(f"{checkpoint} exists; pass --resume or choose another --out")
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.start_processes(
            _learn, (args, f"{folder}/store"), args.workers, start_method="forkserver"
        )


def _update(
    net: ExplorerNet,
    foresight: Optional[Foresight],
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    entropy_weight: float,
) -> Dict[str, float]:
    """PPO on this worker's decisions, in step with the other workers."""
    advantage = batch["advantage"]
    returns = advantage + batch["value"]
    moments = torch.stack([
        advantage.mean(), advantage.pow(2).mean(), returns.mean(), returns.pow(2).mean(),
        (returns - batch["value"]).pow(2).mean(),
    ])
    _average(moments)
    mean, square, return_mean, return_square, error = moments
    scaled = (advantage - mean) / ((square - mean**2).sqrt() + 1e-8)
    explained = 1 - (error - mean**2) / (return_square - return_mean**2)

    trained = [p for group in optimizer.param_groups for p in group["params"]]
    entropies, surprises, kl = [], [], 0.0
    for _ in range(args.epochs):
        divergences = []
        for index in torch.randperm(len(returns)).split(args.minibatch // args.workers):
            part = {k: v[index] for k, v in batch.items()}
            z, each = net.look(part)
            choice, value = net.judge(part, z, each)
            change = choice.log_prob(part["action"]) - part["logp"]
            ratio, gain = change.exp(), scaled[index]
            actor = -torch.min(
                ratio * gain, ratio.clamp(1 - args.clip, 1 + args.clip) * gain
            ).mean()
            critic = (value - returns[index]).pow(2).mean()
            entropy = choice.entropy().mean()
            loss = actor + args.value_weight * critic - entropy_weight * entropy
            if foresight is not None:
                chosen = each[torch.arange(len(index)), part["action"]]
                surprise = foresight(z, chosen, part["map"], part["next_map"], part["alive"])
                loss = loss + args.jepa * surprise
                surprises.append(surprise.item())
            optimizer.zero_grad()
            loss.backward()
            _average(*(p.grad for p in trained))
            nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
            if foresight is not None:
                foresight.follow(net)
            entropies.append(entropy.item())
            divergences.append((ratio - 1 - change).mean().item())
        summary = torch.tensor(
            [np.mean(divergences), np.mean(entropies), np.mean(surprises or [0.0])]
        )
        _average(summary)
        kl = float(summary[0])
        if kl > args.max_kl:
            break
    return {
        "entropy": float(summary[1]), "kl": kl, "explained": float(explained),
        "jepa": float(summary[2]),
    }


def _evaluate_one(job: Tuple[str, Optional[str], int, bool]) -> Tuple[str, int, bool, int, int]:
    name, checkpoint, seed, tsdf = job
    config = load_yaml(CONFIG)
    if tsdf not in _LOOPS:
        os.nice(10)
        torch.set_num_threads(1)
        # The TSDF would start a thread per core in every one of these processes.
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[mp.current_process()._identity[-1] % len(cores)]})
        warm_up()
        _LOOPS[tsdf] = make_miniworld_loop(config, raycast=not tsdf)
    policy = (CommittedExplorer if name == GUARDED else HeuristicPolicy)(**config["policy"])
    if checkpoint is not None:
        policy = LearnedExplorer.load(checkpoint, **config["policy"])
    result = EpisodeRunner(_LOOPS[tsdf], policy).run(seed, config["max_steps"])
    # An unsolved episode costs the full budget, so giving up is never cheap.
    steps = result.steps if result.success else config["max_steps"]
    return name, seed, result.success, steps, result.collisions


_LOOPS: Dict[bool, AgentLoop] = {}  # One per evaluation process.
# The rules with the same guard against circling as the network, which is what an
# untrained network amounts to. The gap to this one is what training has brought.
GUARDED = "heuristic, guarded"


def evaluate(
    checkpoints: List[Path], seeds: List[int], workers: int, tsdf: bool
) -> Dict[str, Dict[str, Any]]:
    """Every policy on the same layouts, compared seed by seed with the heuristic."""
    policies: Dict[str, Optional[str]] = {"heuristic": None, GUARDED: None}
    policies.update({str(path): str(path) for path in checkpoints})
    jobs = [(name, path, seed, tsdf) for seed in seeds for name, path in policies.items()]
    steps: Dict[str, Dict[int, int]] = {name: {} for name in policies}
    solved = {name: 0 for name in policies}
    collisions = {name: 0 for name in policies}
    with mp.get_context("forkserver").Pool(workers) as pool:
        for name, seed, success, count, hits in pool.imap_unordered(_evaluate_one, jobs):
            steps[name][seed] = count
            solved[name] += success
            collisions[name] += hits

    report: Dict[str, Dict[str, Any]] = {}
    baseline = np.array([steps["heuristic"][s] for s in seeds], dtype=float)
    for name in policies:
        mine = np.array([steps[name][s] for s in seeds], dtype=float)
        delta = mine - baseline
        report[name] = {
            "success_rate": solved[name] / len(seeds), "mean_steps": float(mine.mean()),
            "collisions": collisions[name],
            "steps_vs_heuristic": float(delta.mean()),
            "steps_vs_heuristic_se": float(delta.std(ddof=1) / len(delta) ** 0.5),
            "steps": mine.astype(int).tolist(),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--evaluate", type=Path, nargs="+", help="checkpoints to compare")
    parser.add_argument("--tsdf", action="store_true", help="evaluate on the TSDF pipeline")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=HELD_OUT_SEED)
    parser.add_argument("--json", type=Path, help="write the evaluation here")
    parser.add_argument("--out", type=Path, default=Path("runs/explorer"))
    parser.add_argument("--resume", action="store_true", help="continue from --out")
    parser.add_argument("--decisions", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--batch", type=int, default=6144, help="decisions per update")
    parser.add_argument("--max-steps", type=int, default=15000, help="per training episode")
    parser.add_argument("--keep-every", type=int, default=20, help="iterations per snapshot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--head-lr", type=float, default=5e-3, help="for the correction")
    parser.add_argument("--gae-lambda", type=float, default=0.9)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--max-kl", type=float, default=0.03, help="ends an update early")
    parser.add_argument("--entropy", type=float, default=0.003)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--jepa", type=float, default=0.0, help="weight of the JEPA loss, e.g. 0.5")
    args = parser.parse_args()

    if not args.evaluate:
        train(args)
        return
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    report = evaluate(args.evaluate, seeds, args.workers, args.tsdf)
    if args.json:
        args.json.write_text(json.dumps({"seeds": seeds, **report}, indent=2) + "\n")
    for name, row in report.items():
        print(name, json.dumps({k: v for k, v in row.items() if k != "steps"}))


if __name__ == "__main__":
    main()
