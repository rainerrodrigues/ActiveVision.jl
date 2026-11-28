# ActiveVision.jl

Differentiable calibration and active gaze control for camera heads and arms.

* **Lie-group parameterisation.** Transforms are optimised on SE(3) with
  `exp_se3` / `log_se3`, so gradient steps always yield valid rotations.
* **Differentiable kinematics** on RigidBodyDynamics.jl, with a custom
  `rrule` from the analytic geometric Jacobian. ForwardDiff duals also flow
  through it.
* **Calibration**:
  * a fast hand-eye-only estimator, [`OnlineHandEyeCalibrator`](@ref);
  * a full rig estimator, [`OnlineCalibrator`](@ref). It covers several
    cameras, an unknown target pose, camera-to-encoder time offset, joint zero
    offsets, and intrinsics with lens distortion;
  * an [`observability`](@ref) report and active
    [`next_best_view`](@ref) selection.
* **Gaze control**: visual servoing by AD, a Kalman [`TargetTracker`](@ref),
  pursuit/saccade switching ([`track_step`](@ref)), receding-horizon control
  ([`GazeMPC`](@ref)), pan–tilt–zoom ([`PTZController`](@ref)) and occlusion
  avoidance. Every command passes through a proven safety filter.
* **Data**: streaming encoder and keypoint filters, stereo triangulation, and
  ROS 2 bag record/replay. Rendered-image closed loops go through SpatialRender.jl.

## Installation

```julia
pkg> add https://github.com/rainerrodrigues/ActiveVision.jl
```

Optional extensions load automatically with `using KaosCleaner` (offline log
cleaning) or `using SpatialRender` (rendering, ROS 2 bags).

## Quick start

```julia
using ActiveVision, StaticArrays

head = pan_tilt_head()                     # or KinematicChain("robot.urdf", "base_link", "head_link")
cam  = CameraModel(500, 500, 320, 240)
cal  = OnlineCalibrator(head, cam, board_points; X0=X_cad, T_bt0=T_board_guess,
                        estimate_target=true, estimate_time_offset=true, estimate_intrinsics=true)

# every camera frame:
update!(cal, q, qdot, pixels)               # encoder angles/velocities at the image stamp
observability(cal)                          # which parameters the data pins down
q_goal, _ = next_best_view(cal, candidate_views(JointLimits(head), 40))
```
