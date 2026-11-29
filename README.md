# ActiveVision.jl

Differentiable calibration and active gaze control for camera heads and robot
arms, in Julia.

* **SE(3) on the Lie algebra.** Transforms are optimised as `exp(ξ^)`, so
  updates always yield valid rotations. Zygote and ForwardDiff give finite
  gradients even at the identity.
* **Differentiable kinematics on RigidBodyDynamics.jl.** A pure
  `forward_kinematics` with a `ChainRulesCore.rrule` built from the analytic
  geometric Jacobian. ForwardDiff duals flow through it too.
* **Calibration**:
  * `OnlineHandEyeCalibrator` estimates the head-to-camera transform alone, in
    0.5 ms per frame.
  * `OnlineCalibrator` estimates the full rig: several cameras, an unknown
    board pose, camera-to-encoder time offset, joint zero offsets, and
    intrinsics with lens distortion.
  * `observability` shows what the data actually determines, and
    `next_best_view` picks the most informative head pose (active calibration).
  * Batch `AX = XB` (Park & Martin) is included.
* **Gaze control.** Visual servoing by AD, with:
  * a Kalman `TargetTracker`;
  * saccade/pursuit switching (`track_step`);
  * receding-horizon control (`GazeMPC`);
  * pan–tilt–zoom (`PTZController`);
  * occlusion avoidance (`SphereOccluder`).

  Every command passes through `safe_command`, whose bounds are proven with
  interval arithmetic.
* **Perception and data.** Streaming encoder and keypoint filters (including a
  motion-compensated one), stereo `triangulate`, ROS 2 bag record and replay,
  and closed loops through rendered images.

## Quick start

```julia
using ActiveVision, StaticArrays

head = pan_tilt_head()                       # or KinematicChain("robot.urdf", "base_link", "head_link")
cam  = CameraModel(500, 500, 320, 240)
cal  = OnlineCalibrator(head, cam, board_points; X0=X_cad, T_bt0=T_board_guess,
                        estimate_target=true, estimate_time_offset=true,
                        estimate_intrinsics=true, estimate_distortion=true)

# every camera frame: encoder angles and velocities at the image stamp, and pixels (NaN = missing)
update!(cal, q, qdot, pixels)

observability(cal)                            # per-parameter σ and how much comes from the data
q_goal, _ = next_best_view(cal, candidate_views(JointLimits(head), 40); q_current=q)

# gaze control with the calibrated mount
ctrl    = GazeController(head, handeye_transform(cal), CameraIntrinsics(camera_models(cal)[1]); dt=1/60)
tracker = TargetTracker()
predict!(tracker, ctrl.dt); correct!(tracker, target_xyz)
q_cmd, mode = track_step(ctrl, q, tracker)    # :saccade or :pursuit; limits enforced
```

## Results (simulation)

| scenario | result |
|---|---|
| Hand-eye only, surveyed landmarks; walking, backlash, encoder spikes, 0.5 px noise, 2 % outliers (`examples/closed_loop_demo.jl`) | 0.005° / 0.18 mm after 400 frames |
| Same, through rendered images and a blob detector (SpatialRender) | 0.002° / 0.11 mm after 40 frames |
| Full rig (mount, board, time offset, 8 intrinsics), one board, 0.5 px noise (`examples/full_rig_demo.jl`) | 0.1° / 4 mm mount, 0.9 mm board, 0.002 ms time offset after 120 frames |
| Active vs passive scan, same 30 frames | uncertainty volume about e²⁰ smaller |
| ROS 2 bag replay with a 15 ms camera delay | delay recovered as 15.07 ms |
| Moving target: pursuit or MPC vs reactive control | mean tracking error 1.0 px vs 3.1 px |

Self-calibrating everything from a single board is weaker on mount translation
than calibrating against surveyed landmarks, because that translation trades
off against board position and focal length. More boards, more depth
variation, or a known target close the gap. `observability` reports the
weakest direction.

## Performance

Both calibrators linearise analytically: the chain rule through the projection,
the SE(3) right perturbations and RigidBodyDynamics' base-frame spatial
Jacobian, assembled into preallocated buffers. The tests check every analytic
Jacobian against ForwardDiff and hold the hot paths to allocation budgets.
`benchmark/benchmarks.jl` (BenchmarkTools) measures the times below, which are
medians on one laptop core:

| operation | time | memory |
|---|---|---|
| `OnlineCalibrator` frame (21 parameters, 40 keyframes) | 0.64 ms | 71 KiB |
| `next_best_view` (40 candidates) | 1.1 ms | 2 MiB |
| `OnlineHandEyeCalibrator` frame (window of 10) | 45 µs | 11 KiB |
| `mpc_step!` (horizon 8) | 105 µs | 183 KiB |
| `gaze_step` | 5 µs | 7 KiB |
| `forward_kinematics` | 0.4 µs | 0.2 KiB |

The analytic rewrite made the rig calibrator 10× faster with 230× less
memory, next-best-view 8× faster, and the hand-eye calibrator 3.6× faster.
The first call is precompiled: about 0.2 s to the first calibration and control
step.

```bash
julia --project=benchmark benchmark/benchmarks.jl
```

## Saving and deploying a calibration

```julia
save_calibration("head.toml", cal)              # mounts, intrinsics, distortion, target, time offset, joint offsets
c = load_calibration("head.toml")               # (; state, cameras, joint_names, camera_names)
write_camera_info("head_cam.yaml", c.cameras[1]; camera_name="head_cam")   # ROS camera_info_manager format
cm = read_camera_info("head_cam.yaml")
```

## Gauge freedoms

Some parameters are invisible to any camera:

* the last joint's zero offset is the same as rotating the camera mount about
  that joint;
* with an unknown board, the first joint's offset is the same as rotating the
  board.

Those blocks carry weak priors, and `observability` flags them. On a pan–tilt
head with an unknown board, both offsets are flagged and the predictions are
still exact. Estimating them needs a surveyed target or a longer chain; the
tests check a three-joint neck, where only the last offset is flagged.

For the same reason the full calibrator does not use sliding-window
marginalisation. Merging frames linearised at different estimates invents
information along these unobservable directions. It keeps the most informative
keyframes instead and re-linearises them every step.

## Layout

| file | contents |
|---|---|
| `src/se3_manifold.jl` | `exp_se3`, `log_se3`, ⊕/⊖, error metrics |
| `src/kinematics_ad.jl` | `KinematicChain`, `forward_kinematics` + `rrule`, `JointLimits`, `pan_tilt_head`, `serial_chain` |
| `src/calibration.jl` | projection, Huber loss, `OnlineHandEyeCalibrator`, `solve_ax_xb` |
| `src/camera_model.jl` | `CameraModel` (distortion), `undistort_pixel`, `ZoomLens` |
| `src/calibration_full.jl` | `OnlineCalibrator`, `observability`, `next_best_view` |
| `src/gaze_control.jl` | `GazeController`, `gaze_step`, occluders, `safe_command` |
| `src/gaze_advanced.jl` | `TargetTracker`, `track_step`, `GazeMPC`, `PTZController` |
| `src/io.jl` | `save_calibration` / `load_calibration` (TOML), ROS `camera_info` YAML |
| `src/perception.jl` | `MotionKeypointFilter`, `triangulate`, `detect_color_blobs` |
| `src/preprocessing.jl` | `HampelFilter`, `EncoderFilter`, `KeypointFilter` |
| `src/simulation.jl` | plants, `simulate_calibration`, `simulate_rig_calibration` |
| `ext/` | KaosCleaner (`clean_sensor_log`); SpatialRender (rendering, `replay_bag`, image-space loop) |
| `test/` | about 67k checks: AD vs finite differences, convergence, observability, controllers, extensions, verification, Aqua |
| `docs/` | Documenter site: guides plus API |
| `benchmark/` | BenchmarkTools suite of the real-time paths |

## Tests, docs, CI

Run the tests (about 2.5 minutes):

```bash
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
```

Build the docs locally; this works before the first commit:

```bash
AV_LOCAL_DOCS=1 julia --project=docs docs/make.jl
```

`.github/workflows/CI.yml` runs the tests on Julia 1.12 and the latest release.
The rendered-image tests run under Xvfb with Mesa, and are skipped if no OpenGL
context is available. The workflow also builds and deploys the docs.

`test/verification.jl` includes:

* an **interval-arithmetic proof** that, over every real command and every
  position inside the limits, a joint never passes a hard stop and never moves
  faster than `vmax·dt`;
* randomised closed-loop property tests, with VeriJul functional coverage
  making sure every input region was exercised;
* statistical calibration-error bounds.

## Limitations

* The time offset is modelled to second order (`q + t_d q̇ + ½t_d² q̈`) when
  joint accelerations are passed to `update!` (`qddot=`); otherwise to first
  order, which leaves about 0.1 px of model error for delays of tens of
  milliseconds during fast motion.
* Occlusion avoidance is local. An obstacle exactly on the line of sight's
  symmetry axis can stall it.
* The image-space loop uses coloured-dot detection as a stand-in for a
  fiducial detector. SpatialRender's camera cannot model an off-centre principal
  point or distortion, so rendered-image tests use a centred, undistorted camera.
* Keypoints in bags use `geometry_msgs/PolygonStamped` (one point per
  landmark). Adapt `read_bag_streams` if your detector publishes another type.

## References

* Tsai & Lenz (1989), hand/eye calibration.
* Park & Martin (1994), AX = XB on the Euclidean group.
* Solà, Deray & Atchuthan (2018), *A micro Lie theory for state estimation in robotics*.
* Chaumette & Hutchinson (2006), *Visual servo control I*.
* Furgale, Rehder & Siegwart (2013), *Unified temporal and spatial calibration for multi-sensor systems* (time offsets).
