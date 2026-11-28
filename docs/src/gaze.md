# Gaze control

[`GazeController`](@ref) differentiates the projection with respect to the
joint angles. Its Jacobian equals the classical IBVS interaction matrix composed
with the kinematic chain. [`gaze_step`](@ref) takes one damped Gauss–Newton
step. Forward-mode AD through the kinematics makes this about 10 µs for a neck.

## Moving targets

* [`TargetTracker`](@ref) is a constant-velocity Kalman filter with outlier
  gating. It is fed by, for example, stereo [`triangulate`](@ref).
* [`track_step`](@ref) switches between:
  * *saccades*: maximum-speed steps when the target is far off-centre;
  * *smooth pursuit*: feedback plus velocity feed-forward. In simulation this
    cuts the tracking error about 3× compared with reactive control.
* [`GazeMPC`](@ref) optimises the next `horizon` joint increments against the
  predicted target trajectory, with velocity and position limits enforced by
  projection.

## Zoom

[`PTZController`](@ref) controls the head joints and a [`ZoomLens`](@ref)
jointly. The joints centre the target and the zoom sets its apparent size,
through the log-ratio residual ``\log(f r / d / s^\star)``.

## Occlusion

[`SphereOccluder`](@ref)s add a penalty on [`line_of_sight_clearance`](@ref).
On a chain that can translate the camera (for example torso yaw plus neck), the
controller moves to see past the obstacle while keeping the target centred.

!!! note
    The penalty is local and gradient-based. If the obstacle sits exactly on the
    symmetry axis of the line of sight, the sideways gradient vanishes and the
    controller can stall. Planning-level avoidance is outside its scope.

## Safety

Every command, from any controller, ends in [`safe_command`](@ref). It replaces
non-finite values, clamps each joint into its limits, and rate-limits it to
``v_{max}\,dt``. See [Verification](verification.md).
