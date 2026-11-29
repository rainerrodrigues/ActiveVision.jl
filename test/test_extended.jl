# Tests for the camera models, the full rig calibrator, active calibration,
# advanced gaze control and the perception helpers.

const PT_HEAD = pan_tilt_head()
const T_BT = homogeneous(exp_so3(SVector(0.0, 0.0, 0.3)), SVector(2.0, 0.1, 0.5))
board(rng) = [SVector(0.0, 0.25 * (i - 4), 0.2 * (j - 3)) .+ 0.05 .* randn(rng, SVector{3, Float64})
              for i in 0:8 for j in 0:6]

@testset "Camera models and zoom" begin
    cm0 = CameraModel(K)
    p = SVector(0.3, -0.2, 2.0)
    @test project(cm0, p) ≈ project(K, p)
    cm = CameraModel(510.0, 505.0, 325.0, 236.0; k1=-0.15, k2=0.04, p1=1e-3, p2=-6e-4)
    u = project(cm, p)
    @test !(u ≈ project(CameraIntrinsics(cm), p))
    @test undistort_pixel(cm, u) ≈ project(CameraIntrinsics(cm), p) atol = 1e-8
    @test normalized_coordinates(cm, u) ≈ [p[1] / p[3], p[2] / p[3]] atol = 1e-10
    @test all(isnan, undistort_points(cm, [SVector(NaN, NaN)])[1])
    g = ForwardDiff.gradient(θ -> sum(project_params(θ, p)), Vector(params(cm)))
    @test all(isfinite, g) && length(g) == 8
    lens = ZoomLens(300.0, 2400.0)
    @test focal_length(lens, 0.0) ≈ 300 && focal_length(lens, 1.0) ≈ 2400
    @test focal_length(lens, 0.5) ≈ sqrt(300 * 2400)
    @test zoom_for_focal(lens, focal_length(lens, 0.37)) ≈ 0.37
    @test intrinsics(lens, 1.0).fx ≈ 2400
    @test_throws ArgumentError ZoomLens(10.0, 5.0)
end

@testset "Full rig calibration" begin
    cam_true = CameraModel(510.0, 505.0, 325.0, 236.0; k1=-0.12, k2=0.03, p1=1e-3, p2=-5e-4)
    cam_nom = CameraModel(500.0, 500.0, 320.0, 240.0)

    # target pose, time offset, intrinsics and distortion from a perturbed guess, noise-free.
    # Not exact: the time offset enters to first order (q + t_d q̇), which leaves
    # ~0.1 px of model error for t_d = 20 ms on this trajectory.
    rng = MersenneTwister(11)
    Pt = board(rng)
    truth = RigTruth(X=[X_TRUE], cameras=[cam_true], T_bt=T_BT, td=0.02)
    cal = OnlineCalibrator(PT_HEAD, cam_nom, Pt; X0=X_TRUE * exp_se3(SVector(0.03, -0.02, 0.02, 0.05, -0.05, 0.08)),
                           T_bt0=T_BT * exp_se3(SVector(0.1, -0.1, 0.05, 0.05, 0.05, -0.1)),
                           estimate_target=true, estimate_time_offset=true, estimate_intrinsics=true,
                           estimate_distortion=true, steps=2)
    @test cal.layout.dim == 6 + 6 + 1 + 8
    res = simulate_rig_calibration(PT_HEAD, truth, Pt, cal; nframes=80, σ_px=0.0, encoder_σ=0.0, rng)
    e = res.errors[end]
    @test e.X_rot[1] < deg2rad(0.03) && e.X_trans[1] < 2e-3
    @test e.target_trans < 2e-3 && e.target_rot < deg2rad(0.03)
    @test e.td < 1e-4 && e.focal < 0.5
    @test maximum(abs.(camera_models(res.cal)[1].θ[5:8] .- cam_true.θ[5:8])) < 1e-3
    # without the time offset the model is exact and so is the solution
    rng = MersenneTwister(15)
    truth0 = RigTruth(X=[X_TRUE], cameras=[cam_true], T_bt=T_BT)
    cal0 = OnlineCalibrator(PT_HEAD, cam_nom, Pt; X0=X_TRUE * exp_se3(SVector(0.03, -0.02, 0.02, 0.05, -0.05, 0.08)),
                            T_bt0=T_BT * exp_se3(SVector(0.1, -0.1, 0.05, 0.05, 0.05, -0.1)), estimate_target=true,
                            estimate_intrinsics=true, estimate_distortion=true, steps=2,
                            X_prior=nothing, target_prior=nothing, σ_focal=Inf, σ_center=Inf, σ_k=Inf, σ_p=Inf)
    e0 = simulate_rig_calibration(PT_HEAD, truth0, Pt, cal0; nframes=80, σ_px=0.0, encoder_σ=0.0, rng).errors[end]
    @test e0.X_rot[1] < 1e-6 && e0.X_trans[1] < 1e-6 && e0.target_trans < 1e-6 && e0.focal < 1e-4
    @test length(res.cal.frames) <= res.cal.max_keyframes

    # observability: on a 2-dof head with an unknown target both joint offsets are gauge
    rng = MersenneTwister(12)
    truth2 = RigTruth(X=[X_TRUE], cameras=[cam_nom], T_bt=T_BT, dq=[0.01, -0.008])
    cal2 = OnlineCalibrator(PT_HEAD, cam_nom, Pt; X0=X_TRUE, T_bt0=T_BT, estimate_target=true,
                            estimate_joint_offsets=true)
    res2 = simulate_rig_calibration(PT_HEAD, truth2, Pt, cal2; nframes=60, rng)
    rep = observability(res2.cal; σ_px=0.5)
    @test sort(rep.weak) == ["joint_offset[pan]", "joint_offset[tilt]"]
    @test rep.eigenvalues[1] < 1e-8
    @test occursin("weak", sprint(show, MIME"text/plain"(), rep))
    # ...yet the calibration predicts the images correctly (the gauge is invisible)
    for q in candidate_views(JointLimits(PT_HEAD), 10; rng)
        u_est, vis = predict_observations(res2.cal, q)
        T = forward_kinematics(PT_HEAD, q .+ truth2.dq) * X_TRUE
        u_true = [project(cam_nom, transform_point(inv_se3(T), transform_point(T_BT, P))) for P in Pt]
        @test maximum(norm(u_est[1][i] - u_true[i]) for i in eachindex(Pt) if vis[1][i]; init=0.0) < 1.0
    end

    # with landmarks known in the base frame and a 3-joint neck, only the last offset is gauge
    neck = serial_chain([[0, 0, 1], [0, 1, 0], [1, 0, 0]], [[0, 0, 0.45], [0, 0, 0.05], [0.03, 0, 0.03]]; limits=(-0.7, 0.7))
    Pb = [transform_point(T_BT, P) for P in Pt]
    rng = MersenneTwister(13)
    truth3 = RigTruth(X=[X_TRUE], cameras=[cam_nom], dq=[0.01, -0.01, 0.005])
    cal3 = OnlineCalibrator(neck, cam_nom, Pb; X0=X_TRUE, estimate_joint_offsets=true)
    res3 = simulate_rig_calibration(neck, truth3, Pb, cal3; nframes=60, rng)
    rep3 = observability(res3.cal; σ_px=0.5)
    @test rep3.weak == ["joint_offset[joint3]"]
    @test abs(joint_offsets(res3.cal)[1] - 0.01) < 1e-3 && abs(joint_offsets(res3.cal)[2] + 0.01) < 1e-3

    # stereo rig: two cameras, both mounts recovered
    X_R = X_TRUE * homogeneous(I(3), SVector(0.12, 0.0, 0.0))
    rng = MersenneTwister(14)
    truth4 = RigTruth(X=[X_TRUE, X_R], cameras=[cam_nom, cam_nom], T_bt=T_BT)
    cal4 = OnlineCalibrator(PT_HEAD, [cam_nom, cam_nom], Pt;
                            X0=[X_TRUE * exp_se3(SVector(0.02, 0, 0, 0, 0.03, 0)), X_R * exp_se3(SVector(0, 0.02, 0, 0.03, 0, 0))],
                            T_bt0=T_BT, estimate_target=true, steps=2)
    res4 = simulate_rig_calibration(PT_HEAD, truth4, Pt, cal4; nframes=60, σ_px=0.0, encoder_σ=0.0, rng)
    @test maximum(res4.errors[end].X_trans) < 1e-5 && maximum(res4.errors[end].X_rot) < 1e-5
    @test size(calibration_covariance(res4.cal)) == (18, 18)

    @test_throws DimensionMismatch update!(cal4, [0.0, 0.0], [0.0, 0.0], [fill(SVector(1.0, 1.0), length(Pt))])
end

@testset "Active calibration (next-best-view)" begin
    cam_true = CameraModel(510.0, 505.0, 325.0, 236.0; k1=-0.12, k2=0.03, p1=1e-3, p2=-5e-4)
    cam_nom = CameraModel(500.0, 500.0, 320.0, 240.0)
    truth = RigTruth(X=[X_TRUE], cameras=[cam_true], T_bt=T_BT, td=0.02)
    ld = Dict{Symbol, Float64}()
    for strategy in (:scan, :active)
        rng = MersenneTwister(21)
        Pt = board(rng)
        cal = OnlineCalibrator(PT_HEAD, cam_nom, Pt; X0=X_TRUE * exp_se3(SVector(0.03, -0.02, 0.02, 0.05, -0.05, 0.08)),
                               T_bt0=T_BT * exp_se3(SVector(0.1, -0.1, 0.05, 0.05, 0.05, -0.1)), estimate_target=true,
                               estimate_time_offset=true, estimate_intrinsics=true, estimate_distortion=true, max_keyframes=20)
        res = simulate_rig_calibration(PT_HEAD, truth, Pt, cal; nframes=30, strategy, nbv_every=6, rng)
        ld[strategy] = logdet(Symmetric(calibration_covariance(res.cal; σ_px=0.5)))
        strategy === :active && @test all(within_limits(JointLimits(PT_HEAD), q; atol=1e-9) for q in res.q_history)
    end
    @test ld[:active] < ld[:scan] - 5          # > e⁵ smaller uncertainty volume
    # the information of a view is positive semidefinite and adds up
    rng = MersenneTwister(22)
    Pt = board(rng)
    cal = OnlineCalibrator(PT_HEAD, cam_nom, Pt; X0=X_TRUE, T_bt0=T_BT, estimate_target=true)
    u, _ = predict_observations(cal, [0.1, 0.0])
    update!(cal, [0.1, 0.0], [0.0, 0.0], u)
    Hv = view_information(cal, [0.3, -0.2])
    @test issymmetric(round.(Hv; digits=6)) && eigmin(Symmetric(Hv)) > -1e-6
    qb, sc = next_best_view(cal, candidate_views(JointLimits(PT_HEAD), 20; rng); criterion=:e_optimal)
    @test length(qb) == 2 && length(sc) == 20 && all(isfinite, sc)
    @test_throws ArgumentError next_best_view(cal, []; )
end

@testset "Advanced gaze control" begin
    ctrl = GazeController(PT_HEAD, X_TRUE, K; dt=1 / 60)
    tgt = SVector(2.0, 0.8, 0.9)
    # forward-mode Jacobian == reverse mode
    r(q) = ActiveVision._gaze_residuals(q, ctrl, tgt, image_center(K), [0.0, 0.0])
    @test ForwardDiff.jacobian(r, [0.1, 0.05]) ≈ Zygote.jacobian(r, [0.1, 0.05])[1] atol = 1e-12

    # Kalman tracker
    tr = TargetTracker(σ_meas=0.01)
    @test !correct!(tr, [NaN, 0, 0])
    rng = MersenneTwister(31)
    v = SVector(0.3, -0.2, 0.1)
    for k in 0:300
        predict!(tr, 0.02)
        correct!(tr, SVector(1.0, 0.0, 0.5) + v * 0.02k + 0.01randn(rng, SVector{3, Float64}))
    end
    @test norm(target_velocity(tr) - v) < 0.05
    @test !correct!(tr, target_position(tr) .+ 5.0)              # gross outlier gated
    @test norm(target_position(tr, 0.5) - (target_position(tr) + 0.5v)) < 0.03

    # moving target: pursuit and MPC beat purely reactive control
    P(t) = SVector(2.0, 0.6sin(0.8t), 0.6 + 0.3cos(0.6t))
    lim = JointLimits(PT_HEAD)
    function run(mode)
        local rng = MersenneTwister(32)
        local tr = TargetTracker(σ_meas=0.005)
        local mpc = GazeMPC(ctrl; horizon=8)
        local q = [0.0, 0.0]
        local qp = copy(q)
        local errs = Float64[]
        local modes = Symbol[]
        for k in 1:480
            t = k * ctrl.dt
            predict!(tr, ctrl.dt); correct!(tr, P(t) + 0.005randn(rng, SVector{3, Float64}))
            qn = if mode === :reactive
                gaze_step(ctrl, q, target_position(tr); q_prev=qp)
            elseif mode === :pursuit
                a, m = track_step(ctrl, q, tr; latency=0.0, q_prev=qp); push!(modes, m); a
            else
                mpc_step!(mpc, q, tr; q_prev=qp)
            end
            @test all(abs.(qn .- q) .<= lim.vmax .* ctrl.dt .+ 1e-12) && within_limits(lim, qn; atol=1e-12)
            qp = q; q = qn
            k > 120 && push!(errs, norm(gaze_error(q, ctrl, P(t + ctrl.dt), image_center(K))[1:2]) * K.fx)
        end
        return sum(errs) / length(errs), modes
    end
    e_react, _ = run(:reactive)
    e_purs, modes = run(:pursuit)
    e_mpc, _ = run(:mpc)
    @test e_purs < e_react / 2 && e_mpc < e_react / 2
    @test :saccade in modes && :pursuit in modes                # starts with a saccade
    @test track_step(ctrl, [0.1, 0.1], TargetTracker())[2] === :hold
    @test mpc_step!(GazeMPC(ctrl), [0.1, 0.1], SVector(NaN, 0, 0)) == [0.1, 0.1]
    # MPC on a static target converges like the reactive law
    mpc = GazeMPC(ctrl; horizon=6)
    q = [0.0, 0.0]
    for _ in 1:200
        q = mpc_step!(mpc, q, tgt)
    end
    @test norm(gaze_error(q, ctrl, tgt, image_center(K))[1:2]) * K.fx < 0.5

    # PTZ: centre the target and zoom to the requested apparent size
    lens = ZoomLens(300.0, 2000.0)
    ptz = PTZController(GazeController(PT_HEAD, X_TRUE, intrinsics(lens, 0.0)), lens)
    q = [0.0, 0.0]; z = 0.0
    for _ in 1:400
        q, z = ptz_step(ptz, q, z, tgt; target_radius=0.1, desired_px=60.0)
        @test 0 <= z <= 1
    end
    T_bc = forward_kinematics(PT_HEAD, q) * X_TRUE
    @test apparent_size(T_bc, tgt, 0.1, focal_length(lens, z)) ≈ 60 rtol = 1e-3
    @test ptz_step(ptz, [0.0, 0.0], 0.2, SVector(NaN, 0, 0); target_radius=0.1) == ([0.0, 0.0], 0.2)

    # occlusion: a torso + neck chain moves the camera to see past an obstacle
    arm = serial_chain([[0, 0, 1], [0, 0, 1], [0, 1, 0]], [[0, 0, 0.5], [0.4, 0, 0], [0.02, 0, 0.05]]; limits=(-1.5, 1.5))
    tgtB = SVector(2.5, 0.0, 0.55)
    occ = SphereOccluder(SVector(1.4, 0.05, 0.55), 0.15)
    c_occ = GazeController(arm, X_TRUE, K; occluders=[occ])
    q = [0.0, 0.0, 0.0]
    @test line_of_sight_clearance(c_occ, q, tgtB)[1] < 0
    for _ in 1:1500
        q = gaze_step(c_occ, q, tgtB)
    end
    @test line_of_sight_clearance(c_occ, q, tgtB)[1] > 0.04
    @test norm(gaze_error(q, c_occ, tgtB, image_center(K))[1:2]) * K.fx < 1.0
end

@testset "Perception helpers" begin
    # motion-compensated keypoint filter survives a fast head turn
    rng = MersenneTwister(41)
    P = [SVector(8.0, 0.0, 0.6) + SVector(0.0, 4randn(rng), 2randn(rng)) for _ in 1:25]   # distant points
    mf = MotionKeypointFilter(length(P), K)
    kf = KeypointFilter(length(P))
    qs = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.15, 0.05], [0.3, 0.1]]   # saccade at frame 5
    kept_m = Int[]; kept_k = Int[]
    for (k, q) in enumerate(qs)
        T = forward_kinematics(PT_HEAD, q) * X_TRUE
        u, _ = simulate_observations(forward_kinematics(PT_HEAD, q), X_TRUE, K, P; σ_px=0.3, rng)
        k == 6 && (u[1] += SVector(40.0, -30.0))                                    # a spike
        om = filter_keypoints!(mf, u, T); ok = filter_keypoints!(kf, u)
        push!(kept_m, count(x -> all(isfinite, x), om)); push!(kept_k, count(x -> all(isfinite, x), ok))
        k == 6 && @test all(isnan, om[1])
    end
    vis_last = count(x -> all(isfinite, x),
                     simulate_observations(forward_kinematics(PT_HEAD, qs[end]), X_TRUE, K, P; σ_px=0.0, rng)[1])
    @test kept_m[end] >= vis_last - 2           # keeps (almost) everything through the saccade
    @test kept_k[end] < kept_m[end]             # the static filter drops the moving points
    @test predict_keypoint(K, I(3), [100.0, 50.0]) ≈ [100.0, 50.0]

    # stereo triangulation
    T_l = forward_kinematics(PT_HEAD, [0.1, 0.0]) * X_TRUE
    T_r = T_l * homogeneous(I(3), SVector(0.12, 0.0, 0.0))
    Pw = SVector(2.0, 0.3, 0.7)
    ul = project(K, transform_point(inv_se3(T_l), Pw)); ur = project(K, transform_point(inv_se3(T_r), Pw))
    Pt, res = triangulate([T_l, T_r], [K, K], [ul, ur])
    @test Pt ≈ Pw atol = 1e-8
    @test res < 1e-6
    @test all(isnan, triangulate([T_l, T_r], [K, K], [ul, SVector(NaN, NaN)])[1])

    # colour blobs on a hand-made image
    cols = landmark_colors(30)
    @test length(unique(cols)) == 30
    img = fill((0x14, 0x14, 0x14), 48, 64)
    img[10:12, 20:22] .= Ref(cols[3])                     # centre (col 21, row 11) → (20.5, 10.5)
    img[30, 40] = cols[7]                                 # single pixel: below min_pixels
    d = detect_color_blobs(img, cols)
    @test d[3] ≈ [20.5, 10.5] && all(isnan, d[7]) && all(isnan, d[1])
end

@testset "Persistence, camera_info and URDF" begin
    # rig calibration round trip
    cam = CameraModel(505.0, 501.0, 322.0, 238.0; k1=-0.1, k2=0.02, p1=1e-3, p2=-5e-4, width=800, height=600)
    rng = MersenneTwister(61)
    Pt = board(rng)
    cal = OnlineCalibrator(PT_HEAD, [cam, cam], Pt; X0=[X_TRUE, X_TRUE * homogeneous(I(3), SVector(0.1, 0, 0))],
                           T_bt0=T_BT, td0=0.012, dq0=[0.01, -0.02], estimate_target=true)
    path = tempname() * ".toml"
    save_calibration(path, cal; camera_names=["left", "right"])
    c = load_calibration(path)
    @test c.state.X ≈ cal.state.X && c.state.T_bt ≈ cal.state.T_bt
    @test c.state.td == 0.012 && c.state.dq == [0.01, -0.02]
    @test c.state.θ == cal.state.θ
    @test c.joint_names == ["pan", "tilt"] && c.camera_names == ["left", "right"]
    @test c.cameras[1].width == 800 && c.cameras[1].height == 600
    hec = OnlineHandEyeCalibrator(K, [SVector(2.0, 0.0, 0.5)]; ξ0=log_se3(X_TRUE))
    save_calibration(path, hec)
    @test load_calibration(path).state.X[1] ≈ X_TRUE
    write(path, "format = \"something else\"\n")
    @test_throws ArgumentError load_calibration(path)

    # ROS camera_info round trip
    yml = tempname() * ".yaml"
    write_camera_info(yml, cam; camera_name="head_cam")
    @test occursin("distortion_model: plumb_bob", read(yml, String))
    cm2 = read_camera_info(yml)
    @test cm2.θ ≈ cam.θ && cm2.width == 800 && cm2.height == 600
    write(yml, "image_width: 640\n")
    @test_throws ArgumentError read_camera_info(yml)

    # URDF: the fixture is pan_tilt_head() with a CAD camera link at optical_mount()
    urdf = joinpath(@__DIR__, "data", "pan_tilt.urdf")
    to_cam = KinematicChain(urdf, "base_link", "camera_link")
    to_head = KinematicChain(urdf, "base_link", "head")
    for q in ([0.0, 0.0], [0.4, -0.3], [-1.2, 0.6])
        @test forward_kinematics(to_head, q) ≈ forward_kinematics(PT_HEAD, q) atol = 1e-12
        @test forward_kinematics(to_cam, q) ≈ forward_kinematics(PT_HEAD, q) * optical_mount() atol = 1e-12
    end
    # a frame of a merged (fixed-joint) link can serve as the tip directly
    merged = KinematicChain(ActiveVision.parse_urdf(urdf), "world", "after_camera_mount")
    @test forward_kinematics(merged, [0.4, -0.3]) ≈ forward_kinematics(to_cam, [0.4, -0.3]) atol = 1e-12
    @test_throws ArgumentError KinematicChain(urdf, "base_link", "no_such_link")
    lim = JointLimits(to_cam)
    @test lim.lower ≈ [-2.0, -0.8] && lim.upper ≈ [2.0, 0.8] && lim.vmax ≈ [3.0, 3.0]
    @test fk_jacobian(to_cam, [0.3, 0.2]) ≈ ActiveVision.fk_jacobian_forwarddiff(to_cam, [0.3, 0.2]) atol = 1e-12
end

@testset "Analytic Jacobians match AD" begin
    rng = MersenneTwister(71)
    Pt = board(rng)
    cams = [CameraModel(505.0, 500.0, 322.0, 238.0; k1=-0.1, k2=0.02, p1=1e-3, p2=-5e-4), CameraModel(K)]
    for (intr, dist) in ((true, true), (false, true), (true, false), (false, false))
        cal = OnlineCalibrator(PT_HEAD, cams, Pt; X0=[X_TRUE, X_TRUE * homogeneous(I(3), SVector(0.1, 0, 0))], T_bt0=T_BT,
                               td0=0.013, dq0=[0.01, -0.02], estimate_target=true, estimate_time_offset=true,
                               estimate_joint_offsets=true, estimate_intrinsics=intr, estimate_distortion=dist)
        q = [0.2, -0.1]; qd = [0.5, -0.3]; qdd = [1.0, 2.0]
        obs, vis = predict_observations(cal, q, qd; qddot=qdd)
        obs = [[o + 0.7 .* randn(rng, SVector{2, Float64}) for o in oc] for oc in obs]
        f = ActiveVision.RigFrame(q, qd, qdd, obs, [Float64.(v) for v in vis])
        z = zeros(cal.layout.dim)
        Jad = ForwardDiff.jacobian(δ -> ActiveVision._frame_residuals(δ, cal, cal.state, f), z)
        m = ActiveVision._frame_linearize!(cal.ws, cal, cal.state, f)
        @test cal.ws.r[1:m] ≈ ActiveVision._frame_residuals(z, cal, cal.state, f) atol = 1e-10
        @test cal.ws.J[1:m, :] ≈ Jad rtol = 1e-10 atol = 1e-9
        # priors
        s2 = ActiveVision._concrete(ActiveVision._apply(cal, cal.state, 0.05 .* randn(rng, cal.layout.dim)))
        r = ActiveVision._prior_residuals(z, cal, s2)
        Jp = ForwardDiff.jacobian(δ -> ActiveVision._prior_residuals(δ, cal, s2), z)
        H = zeros(cal.layout.dim, cal.layout.dim); g = zeros(cal.layout.dim)
        @test ActiveVision._prior_system!(H, g, cal, s2) ≈ sum(abs2, r) / 2
        @test H ≈ Jp' * Jp atol = 1e-10
        @test g ≈ Jp' * r atol = 1e-10
    end
    # spatial Jacobian of the chain against finite differences of FK
    Js = zeros(6, 2)
    q = [0.3, -0.4]
    T = fk_spatial_jacobian!(Js, PT_HEAD, q)
    @test T ≈ forward_kinematics(PT_HEAD, q)
    for i in 1:2
        e = zeros(2); e[i] = 1e-7
        dT = (forward_kinematics(PT_HEAD, q + e) - forward_kinematics(PT_HEAD, q - e)) / 2e-7
        @test dT ≈ hat_se3(SVector{6}(Js[:, i])) * T atol = 1e-7
    end
    # MPC: structured Jacobian == dense AD
    ctrl = GazeController(PT_HEAD, X_TRUE, K; occluders=[SphereOccluder([1.2, 0.1, 0.6], 0.1)])
    mpc = GazeMPC(ctrl; horizon=6); mpc.U .= 0.01 .* randn(rng, 2, 6)
    Ps = [SVector(2.0, 0.3 + 0.01k, 0.8) for k in 1:6]; u★ = image_center(K); Δp = [0.002, -0.001]
    r, J = ActiveVision._mpc_system(mpc, [0.1, -0.05], Ps, u★, Δp)
    u = vec(copy(mpc.U))
    @test r ≈ ActiveVision._mpc_residuals(u, mpc, [0.1, -0.05], Ps, u★, Δp)
    @test J ≈ ForwardDiff.jacobian(x -> ActiveVision._mpc_residuals(x, mpc, [0.1, -0.05], Ps, u★, Δp), u) atol = 1e-12
end

@testset "Allocation and inference budgets" begin
    # hot paths must stay (nearly) allocation-free and type-stable
    q = [0.3, -0.2]
    forward_kinematics(PT_HEAD, q)
    @test (@allocated forward_kinematics(PT_HEAD, q)) <= 256
    @inferred forward_kinematics(PT_HEAD, q)
    Js = zeros(6, 2); fk_spatial_jacobian!(Js, PT_HEAD, q)
    @test (@allocated fk_spatial_jacobian!(Js, PT_HEAD, q)) <= 512
    @test (@allocated exp_se3(SVector(0.1, 0.2, 0.3, 0.4, 0.5, 0.6))) == 0
    rng = MersenneTwister(81)
    Pt = board(rng)
    cal = OnlineCalibrator(PT_HEAD, CameraModel(K), Pt; X0=X_TRUE, T_bt0=T_BT, estimate_target=true,
                           estimate_time_offset=true, estimate_intrinsics=true, estimate_distortion=true)
    obs, vis = predict_observations(cal, q)
    f = ActiveVision.RigFrame(q, [0.1, 0.0], [0.0, 0.0], obs, [Float64.(v) for v in vis])
    ActiveVision._frame_linearize!(cal.ws, cal, cal.state, f)
    @test (@allocated ActiveVision._frame_linearize!(cal.ws, cal, cal.state, f)) <= 1024
    hec = OnlineHandEyeCalibrator(K, [transform_point(T_BT, P) for P in Pt]; ξ0=log_se3(X_TRUE))
    u, _ = simulate_observations(forward_kinematics(PT_HEAD, q), X_TRUE, K, hec.landmarks; σ_px=0.0)
    update!(hec, PT_HEAD, q, u)
    X = handeye_transform(hec)
    ActiveVision._pixel_system(hec, X, hec.frames)
    @test (@allocated ActiveVision._pixel_system(hec, X, hec.frames)) == 0
end
