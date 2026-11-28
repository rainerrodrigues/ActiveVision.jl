# Closed-loop demo: calibrate the head-to-camera transform online while the head
# scans and walks, then use it to fixate a target with differentiable visual servoing.
#
#   julia --project=. examples/closed_loop_demo.jl

using ActiveVision, StaticArrays, Random, Printf

rng   = MersenneTwister(42)
head  = pan_tilt_head()                                   # or KinematicChain("robot.urdf", "base_link", "head_link")
K     = CameraIntrinsics(500.0, 500.0, 320.0, 240.0; width=640, height=480)
Xtrue = optical_mount(; offset=(0.05, 0.01, 0.03), rpy=(0.02, -0.01, 0.03))
P     = random_landmarks(30; rng)                         # known 3-D landmarks in the base frame

# A CAD guess that is 5 cm / ~11° off
ξ0 = log_se3(Xtrue * exp_se3(SVector(0.05, -0.04, 0.03, 0.1, -0.1, 0.15)))

res = simulate_calibration(head, Xtrue, K, P; ξ0, nframes=400, rng,
                           σ_px=0.5, outlier_frac=0.02, walking_amp=0.01, backlash=0.002,
                           encoder_σ=2e-4, spike_prob=0.01)
for k in (1, 10, 30, 100, 200, 400)
    @printf("frame %3d   rotation error %.4f°   translation error %.3f mm\n",
            k, rad2deg(res.rot_err[k]), 1000res.trans_err[k])
end
C = calibration_covariance(res.calibrator; σ_px=0.5)
@printf("1σ bounds: translation %.3f mm, rotation %.4f°\n",
        1000sqrt(maximum(C[i, i] for i in 1:3)), rad2deg(sqrt(maximum(C[i, i] for i in 4:6))))

# Gaze control with the calibrated transform
ctrl   = GazeController(head, res.X, K; dt=1 / 60)
target = SVector(2.0, 0.8, 0.9)
q      = [0.0, 0.0]
for k in 1:300
    global q = gaze_step(ctrl, q, target)
    if k in (1, 30, 100, 300)
        e = gaze_error(q, ctrl, target, image_center(K))
        @printf("gaze step %3d   q = [%.3f, %.3f]   image error %.2f px\n", k, q..., hypot(e[1], e[2]) * K.fx)
    end
end
