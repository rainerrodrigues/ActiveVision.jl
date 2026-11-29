# Calibration

## Models

For landmark ``P_i`` (target frame) seen by camera ``c`` in a frame stamped
``t``, with encoder reading ``q`` and velocity ``\dot q``:

```math
q^\star = q + t_d\,\dot q + \Delta q, \qquad
\hat u_i = \pi_{\theta_c}\!\left( \big(T^{base}_{head}(q^\star)\, X_c\big)^{-1} T^{base}_{target} P_i \right)
```

| block | meaning | enabled by |
|---|---|---|
| ``X_c`` | head → camera ``c`` (SE(3)) | always |
| ``T^{base}_{target}`` | calibration-board pose | `estimate_target` |
| ``t_d`` | the image is exposed ``t_d`` s after its stamp | `estimate_time_offset` |
| ``\Delta q`` | joint zero offsets | `estimate_joint_offsets` |
| ``f_x, f_y, c_x, c_y`` | pinhole intrinsics | `estimate_intrinsics` |
| ``k_1, k_2, p_1, p_2`` | radial–tangential distortion | `estimate_distortion` |

Pass joint accelerations (`update!(cal, q, q̇, pixels; qddot=q̈)`) to model the
time offset to second order, ``q^\star = q + t_d\dot q + \tfrac12 t_d^2\ddot q + \Delta q``.
Without them, the neglected term is about 0.1 px for ``t_d`` of tens of
milliseconds during fast head motion.

## Linearisation

Both calibrators use analytic Jacobians:

* camera mount (right perturbation): ``\partial p/\partial\delta = [-I\;\; p^\wedge]``;
* target: ``R_{cb}R_{bt}[I\;\; -P^\wedge]``;
* joints: ``\partial p/\partial q_i = -R_{cb}(v_i + \omega_i\times P_b)``, using the
  base-frame spatial Jacobian from [`fk_spatial_jacobian!`](@ref);
* intrinsics and distortion: a static forward-mode derivative of the projection.

Everything is assembled into preallocated buffers. The tests check each block
against ForwardDiff.

## Saving

[`save_calibration`](@ref) / [`load_calibration`](@ref) store a full calibration
as TOML. [`write_camera_info`](@ref) / [`read_camera_info`](@ref) use the ROS
`camera_info` YAML format.

## Solvers

[`OnlineHandEyeCalibrator`](@ref) estimates only ``X``, from landmarks known in
the base frame. It is a sliding-window Levenberg–Marquardt solver with
marginalisation into a prior, and takes about 0.5 ms per frame.

[`OnlineCalibrator`](@ref) estimates the full model. It keeps up to
`max_keyframes` frames, selected to maximise ``\log\det`` of the information,
and re-linearises all of them every step. This keeps unobservable directions
exactly unobservable. With sliding-window marginalisation they would pick up
spurious information, because the model's null space depends on the estimate.

## Observability and gauge freedoms

Some parameters cannot be told apart by any camera data:

* The last joint's zero offset is equivalent to rotating ``X`` about that joint's axis.
* With an unknown target, the first joint's offset is equivalent to rotating
  the target about that joint's axis.

These blocks carry weak priors, and [`observability`](@ref) reports how much of
each parameter's certainty comes from the images. On a pan–tilt head with an
unknown board, both offsets show up as weak. Predictions are still exact,
because the gauge is invisible to the images. On a three-joint neck with a
surveyed target, only the last offset is weak.

## Active calibration

[`next_best_view`](@ref) scores candidate joint configurations by the
information a frame there would add:

* `:d_optimal` — log-det gain;
* `:e_optimal` — smallest scaled eigenvalue.

When moving from `q_current`, the motion counts toward time-offset information.
In simulation, 30 actively chosen frames gave an uncertainty volume about
``e^{20}`` smaller than 30 frames of a Lissajous scan.

## Batch AX = XB

[`solve_ax_xb`](@ref) gives the closed-form Park–Martin solution and
[`refine_ax_xb`](@ref) refines it on the manifold. Use them when you have
target poses from PnP rather than raw keypoints.
