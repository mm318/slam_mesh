# Stereo Data And Motion Feed Notes

This note is for the next agent that needs to export interactive stereo camera data and motion data from the Habitat-Sim viewer to another recipient.

The current repo already has the core pieces needed for this:

- Stereo RGB sensors exist in `src/utils/viewer/viewer.cpp` behind `--stereo-rgb`.
- The left/right cameras are 10 cm apart (`stereoCameraBaseline = 0.10f`).
- The viewer already renders the left and right cameras every frame and blits them side-by-side for display.
- User interactivity already resolves into pose changes through `moveAndLook()` and `pointerMoveEvent()`.

The important part is deciding where to tap the data, what pose to treat as authoritative, and whether the recipient gets data by push or by pull.

## Current hook points

### Stereo camera creation

In `src/utils/viewer/viewer.cpp`, `addSensors(...)` creates:

- `rgba_left_camera`
- `rgba_right_camera`

The sensors are placed at:

- left: `{-0.05, 1.5, 0.0}`
- right: `{+0.05, 1.5, 0.0}`

relative to the agent body node.

### Stereo rendering path

In `Viewer::drawEvent()`:

1. `simulator_->drawObservation(stereoLeftCameraUuid);`
2. `simulator_->drawObservation(stereoRightCameraUuid);`
3. `simulator_->getRenderTarget(...)` is used to get both render targets
4. each render target is blitted to one half of the default framebuffer

This is the cleanest place to publish stereo frames because:

- both cameras are rendered in the same viewer tick
- the GL context is already current
- timestamps can be aligned to a single frame id

### Sensor readback APIs

There are two practical ways to read the pixels.

High-level:

- `Simulator::getSensorObservation(sensorUuid, observation)`
- `Simulator::getSensorObservationSpace(sensorUuid, space)`

Files:

- `src/esp/sim/Simulator.cpp`
- `src/esp/sensor/Sensor.h`
- `src/esp/sensor/VisualSensor.cpp`

Low-level:

- `Simulator::getRenderTarget(sensorUuid)`
- `RenderTarget::readFrameRgba(...)`
- CUDA build only: `RenderTarget::readFrameRgbaGPU(...)`

Files:

- `src/esp/sim/Simulator.cpp`
- `src/esp/gfx/RenderTarget.h`

Use the high-level path if you want the least custom code. Use the render-target path if you want tighter control over timing, memory ownership, or GPU-native export.

### Interactive motion path

The viewer does not currently create an IMU sensor object in this path. Motion has to be synthesized from node transforms.

Relevant code is in `src/utils/viewer/viewer.cpp`:

- `drawEvent()`
- `moveAndLook(int repetitions)`
- `rotateAgentBody(...)`
- `tiltAgentSensors(...)`
- `pointerMoveEvent(...)`

Behavior today:

- `W/A/S/D` translate `agentBodyNode_`
- left/right arrow keys rotate `agentBodyNode_` around yaw
- up/down arrow keys rotate sensor nodes around pitch
- mouse look does the same split: yaw on body, pitch on sensors
- `Z/X` currently translate the sensor nodes, not the body node

That last point matters. If you export only `agentBodyNode_` pose, you will miss:

- look up/down pitch
- `Z/X` vertical motion

So for camera and IMU-style export, the reference pose should not be the body alone.

## Recommended reference frame

Use the center RGB camera node, or add a dedicated virtual "imu rig" node colocated with it.

Reason:

- it carries the current camera pitch
- it participates in the same local vertical movement as the cameras
- it sits between the left and right stereo sensors conceptually

If you do not want to add a new node, use the existing `rgba_camera` sensor node as the motion reference. Use the left/right sensor nodes only for actual image payloads and their exact camera extrinsics.

## Recommended data model

Publish raw left/right frames separately. The side-by-side blit is a debug display, not the primary transport shape.

Suggested frame payload:

```cpp
struct PoseSample {
  double t_sec;
  Magnum::Vector3 position_world;
  Magnum::Quaternion orientation_world;
};

struct MotionSample {
  uint64_t sequence;
  double t_sec;
  PoseSample rig_pose_world;
  Magnum::Vector3 linear_velocity_world;
  Magnum::Vector3 angular_velocity_body;
  Magnum::Vector3 linear_accel_world;
  Magnum::Vector3 specific_force_body;
};

struct StereoFrameSample {
  uint64_t sequence;
  double t_sec;
  PoseSample rig_pose_world;
  PoseSample left_pose_world;
  PoseSample right_pose_world;
  int width;
  int height;
  std::vector<uint8_t> left_rgba;
  std::vector<uint8_t> right_rgba;
};
```

Notes:

- keep one timestamp for both left and right images
- keep left/right poses with the frame, even though the baseline is fixed
- keep image encoding as `RGBA8` because that is the native readback path here

## How to synthesize IMU-like data

Do not derive IMU directly from raw key presses or mouse deltas. Derive it from the resulting rig pose on each viewer tick.

Use a fixed sample cadence tied to the viewer's motion loop:

- `agentActionsPerSecond = 60.0f`
- physics stepping also uses `1.0 / 60.0`

That is the right place to compute kinematics.

Given pose history at `t_(n-1)` and `t_n`:

- linear velocity: `(p_n - p_(n-1)) / dt`
- linear acceleration: `(v_n - v_(n-1)) / dt`
- angular velocity: quaternion delta over `dt`

For accelerometer-style output:

- world acceleration: `a_world = (v_n - v_(n-1)) / dt`
- body specific force: `f_body = R_bw * (a_world - g_world)`

where:

- `R_bw` rotates world vectors into the rig/body frame
- `g_world` is gravity in world coordinates, usually `{0, -9.81, 0}`

If the downstream consumer wants "IMU-like" rather than physically exact IMU, send:

- rig pose
- linear velocity
- angular velocity
- specific force

and leave bias/noise modeling to the recipient.

## Push model

Push is the better default if the viewer owns the render loop.

### Where to hook

Add the export hook inside `Viewer::drawEvent()` after motion has been applied. Sample motion once in that tick, then read stereo frames after the left/right `drawObservation(...)` calls and before the blit to the default framebuffer.

That gives this order:

1. update motion with `moveAndLook(...)`
2. compute the current rig pose and derived motion sample
3. render left and right sensors
4. read left and right frame buffers
5. push one synchronized stereo sample + motion sample to the recipient
6. keep the existing side-by-side display blit

### Suggested interface

```cpp
class FrameMotionSink {
 public:
  virtual ~FrameMotionSink() = default;
  virtual void publishMotion(const MotionSample& sample) = 0;
  virtual void publishStereo(const StereoFrameSample& sample) = 0;
};
```

Then add a nullable sink to `Viewer`.

### Readback choice for push

Prefer the render-target path in the push case:

1. `simulator_->drawObservation(stereoLeftCameraUuid);`
2. `simulator_->drawObservation(stereoRightCameraUuid);`
3. `auto* left = simulator_->getRenderTarget(stereoLeftCameraUuid);`
4. `auto* right = simulator_->getRenderTarget(stereoRightCameraUuid);`
5. `left->readFrameRgba(...)`
6. `right->readFrameRgba(...)`

Reasons:

- no second tree lookup through `getSensorObservation()`
- no duplicate render if you already called `drawObservation()`
- easier to switch to `readFrameRgbaGPU(...)` later

### Transport options for push

In-process:

- direct callback
- SPSC queue between viewer thread and consumer thread

Cross-process:

- shared-memory ring buffer
- ZeroMQ / gRPC / WebSocket / custom TCP framing

If you go cross-process, publish metadata and image bytes separately or use fixed-size slots. Reallocating and copying large vectors every frame will become the bottleneck before rendering does.

### Important threading constraint

OpenGL readback must happen on the thread that owns the GL context. Do not let an external worker thread call `drawObservation()` or `readFrameRgba()` directly.

Have the viewer thread produce the sample, then hand off plain CPU buffers or GPU handles.

## Pull model

Pull is workable if the recipient wants control over when samples are retrieved.

There are two clean pull variants.

### Pull variant A: cached latest sample

This is the safest pull design if the viewer is already running interactively.

Implementation:

1. the viewer produces `latestMotionSample_` and `latestStereoFrameSample_` every frame
2. protect them with a mutex or use a lock-free double buffer
3. expose getters that return a copy or shared snapshot

Suggested API:

```cpp
const MotionSample& Viewer::latestMotionSample() const;
const StereoFrameSample& Viewer::latestStereoFrameSample() const;
```

Use this when the recipient is another thread, another module, or an RPC layer inside the same process.

This avoids:

- pulling from the wrong thread
- redundant re-rendering
- timestamp skew between motion and stereo

### Pull variant B: on-demand capture

Use this only if the caller controls execution on the viewer/render thread.

Implementation:

1. call `simulator_->getSensorObservation("rgba_left_camera", obs)`
2. call `simulator_->getSensorObservation("rgba_right_camera", obs)`
3. read current rig and camera node transforms
4. compute motion from pose history

This is acceptable for tools and tests, but less ideal for a live recipient because every pull can trigger rendering and readback work.

### Pull transport options

In-process:

- direct method call on `Viewer`
- thin service object that wraps `Viewer`

Cross-process:

- local RPC endpoint whose handler reads from the cached latest sample
- shared-memory reader that polls a ring buffer sequence number

For cross-process pull, do not have the RPC handler trigger GL readback itself unless it is guaranteed to run on the viewer thread.

## What I would implement first

I would keep the existing viewer behavior and add a small exporter layer with these rules:

1. use `rgba_camera` as the rig/IMU reference pose
2. keep `rgba_left_camera` and `rgba_right_camera` as the stereo image sources
3. compute motion once per `drawEvent()` after `moveAndLook(...)`
4. render left/right once per frame
5. read left/right pixels from `RenderTarget`
6. publish a synchronized sample into a latest-sample cache
7. support both:
   - push by optional sink callback
   - pull by cached getter

That gives one production path and two delivery styles, instead of two separate code paths that drift.

## One subtle behavior to preserve or patch

Today the viewer splits motion across nodes:

- body node carries translation in `W/A/S/D` and yaw
- sensor nodes carry pitch and `Z/X` motion

That means:

- body pose is not full camera pose
- an IMU attached to the camera rig should follow sensor-node transforms
- an IMU attached to the abstract body node will not see pitch or `Z/X`

If the downstream system expects a rigid body whose pose fully explains both cameras and the IMU, I would patch the viewer to introduce an explicit rig node:

- body node: navigation/platform motion
- rig node: camera pitch and local vertical adjustments
- left/right camera nodes: baseline offsets
- optional imu node: colocated with rig center

That is a cleaner long-term model than inferring semantics from the current body/sensor split.

## Minimal implementation checklist

1. add `MotionSample` and `StereoFrameSample` structs
2. add a monotonic sequence number and timestamp source
3. add a helper that reads absolute transforms for:
   - `rgba_camera`
   - `rgba_left_camera`
   - `rgba_right_camera`
4. add a helper that computes velocity and acceleration from the rig pose history
5. add a helper that reads left/right RGBA buffers from the render targets
6. store the latest synchronized sample
7. optionally push to a sink callback
8. expose pull getters over the cached sample

## Bottom line

Use `Viewer::drawEvent()` as the single source of truth for synchronized export.

Use the center RGB sensor pose as the motion reference unless you first add a dedicated rig or IMU node.

Use push when the viewer owns timing. Use pull from a cached latest sample when the recipient owns timing.

Do not export only `agentBodyNode_` pose if the consumer cares about actual camera orientation or IMU-like motion.
