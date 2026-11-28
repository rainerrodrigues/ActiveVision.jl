# Full rig calibration: unknown board pose, camera-to-encoder time offset,
# intrinsics and lens distortion, with an observability report and active
# (next-best-view) head motion compared against a passive scan.
#
#   julia --project=. examples/full_rig_demo.jl

using ActiveVision, StaticArrays, LinearAlgebra, Random, Printf

head     = pan_tilt_head()
cam_true = CameraModel(510.0, 505.0, 325.0, 236.0; k1=-0.12, k2=0.03, p1=1e-3, p2=-5e-4)
cam_nom  = CameraModel(500.0, 500.0, 320.0, 240.0)               # datasheet values
Xtrue    = optical_mount(; offset=(0.05, 0.01, 0.03), rpy=(0.02, -0.01, 0.03))
T_board  = homogeneous(exp_so3(SVector(0.0, 0.0, 0.3)), SVector(2.0, 0.1, 0.5))
rng      = MersenneTwister(7)
board    = [SVector(0.0, 0.25(i - 4), 0.2(j - 3)) .+ 0.05 .* randn(rng, SVector{3, Float64}) for i in 0:8 for j in 0:6]
truth    = RigTruth(X=[Xtrue], cameras=[cam_true], T_bt=T_board, td=0.02)

for NF in (30, 120), strategy in (:scan, :active)
    cal = OnlineCalibrator(head, cam_nom, board;
                           X0=Xtrue * exp_se3(SVector(0.03, -0.02, 0.02, 0.05, -0.05, 0.08)),   # CAD guess
                           T_bt0=T_board * exp_se3(SVector(0.1, -0.1, 0.05, 0.05, 0.05, -0.1)),
                           estimate_target=true, estimate_time_offset=true,
                           estimate_intrinsics=true, estimate_distortion=true, max_keyframes=20)
    res = simulate_rig_calibration(head, truth, board, cal; nframes=NF, strategy, nbv_every=6, rng=MersenneTwister(1))
    e = res.errors[end]
    @printf("%-6s %3d frames: mount %.3f° / %.2f mm, board %.2f mm, time offset err %.3f ms, focal err %.2f px, logdet Σ = %.1f\n",
            strategy, NF, rad2deg(e.X_rot[1]), 1000e.X_trans[1], 1000e.target_trans, 1000e.td, e.focal,
            logdet(Symmetric(calibration_covariance(res.cal; σ_px=0.5))))
    (strategy === :active && NF == 120) && display(observability(res.cal; σ_px=0.5))
end
