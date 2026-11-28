# Precompile the common real-time paths so the first calibration / control
# step does not wait for compilation.

@setup_workload begin
    @compile_workload begin
        head = pan_tilt_head()
        K = CameraIntrinsics(500.0, 500.0, 320.0, 240.0)
        X = optical_mount()
        P = [SVector(2.0, 0.1y, 0.5 + 0.1z) for y in -3:3 for z in -2:2]
        T = forward_kinematics(head, [0.1, 0.0])
        Zygote.gradient(q -> sum(forward_kinematics(head, q)), [0.1, 0.0])
        u, _ = simulate_observations(T, X, K, P; σ_px=0.0)
        cal = OnlineHandEyeCalibrator(K, P; ξ0=log_se3(X))
        update!(cal, head, [0.1, 0.0], u)
        ctrl = GazeController(head, X, K)
        gaze_step(ctrl, [0.0, 0.0], SVector(2.0, 0.5, 0.8))
        safe_command([0.1, 0.0], [0.0, 0.0], ctrl.limits, ctrl.dt)
        ef = EncoderFilter(2); filter_encoders!(ef, [0.0, 0.0])
        kf = KeypointFilter(length(P)); filter_keypoints!(kf, u)
        fc = OnlineCalibrator(head, CameraModel(K), P; X0=X, estimate_time_offset=true)
        update!(fc, [0.1, 0.0], [0.0, 0.0], u)
        observability(fc)
        next_best_view(fc, [[0.0, 0.0], [0.2, 0.1]])
    end
end
