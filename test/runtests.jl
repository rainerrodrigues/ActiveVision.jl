using ActiveVision
using ActiveVision: hampel!, reset!
using Test
using LinearAlgebra
using Random
using StaticArrays
using Zygote
using ForwardDiff
import Aqua

# central finite-difference gradient for checking AD
function fd_grad(f, x; h=1e-6)
    x = collect(float.(x))
    g = similar(x)
    for i in eachindex(x)
        e = zeros(length(x)); e[i] = h
        g[i] = (f(x .+ e) - f(x .- e)) / 2h
    end
    return g
end

const K = CameraIntrinsics(500.0, 500.0, 320.0, 240.0; width=640, height=480)
const X_TRUE = optical_mount(; offset=(0.05, 0.01, 0.03), rpy=(0.02, -0.01, 0.03))

@testset "ActiveVision.jl" begin

@testset "SE(3) manifold" begin
    rng = MersenneTwister(0)
    for _ in 1:200
        ξ = SVector{6}(randn(rng, 6) .* [1, 1, 1, 0.9, 0.9, 0.9])
        T = exp_se3(ξ)
        @test is_se3(T)
        norm(ξ[4:6]) < π - 1e-3 && @test log_se3(T) ≈ ξ atol = 1e-9
        @test inv_se3(T) * T ≈ I atol = 1e-12
        @test exp_so3(ξ[4:6]) ≈ ActiveVision.rotation_part(T)
    end
    # hat/vee and the generic matrix exponential
    ξ = SVector(0.3, -0.2, 0.1, 0.4, 0.5, -0.6)
    @test exp_se3(ξ) ≈ exp(Matrix(hat_se3(ξ))) atol = 1e-12
    @test vee3(hat3(SVector(1.0, 2.0, 3.0))) == SVector(1.0, 2.0, 3.0)
    @test hat3(SVector(1.0, 2.0, 3.0)) * SVector(4.0, 5.0, 6.0) ≈ cross([1.0, 2, 3], [4.0, 5, 6])
    # tiny and near-π angles
    for θ in (0.0, 1e-10, 1e-5, 1e-3, π - 1e-7, π - 1e-4)
        φ = θ * normalize(SVector(0.3, -0.5, 0.8))
        R = exp_so3(φ)
        @test norm(log_so3(R) - φ) < 1e-6 || norm(log_so3(R) + φ) < 1e-6   # ±axis at π
        @test is_se3(homogeneous(R, zeros(3)))
    end
    @test se3_minus(retract(exp_se3(ξ), SVector(0.01, 0, 0, 0, 0.02, 0)), exp_se3(ξ)) ≈
          SVector(0.01, 0, 0, 0, 0.02, 0) atol = 1e-12
    # finite gradients at the identity, AD agrees with ForwardDiff and finite differences
    f(x) = sum(abs2, exp_se3(x) * SVector(0.3, 0.4, 0.5, 1.0))
    for x0 in (zeros(SVector{6}), SVector{6}(randn(rng, 6)))
        gz = Zygote.gradient(f, x0)[1]
        @test all(isfinite, gz)
        @test gz ≈ ForwardDiff.gradient(f, Vector(x0)) atol = 1e-10
        @test gz ≈ fd_grad(f, x0) atol = 1e-6
    end
    g_log = ForwardDiff.gradient(x -> sum(log_se3(exp_se3(x))), zeros(6))
    @test all(isfinite, g_log)
    # gradient steps on ξ never leave SE(3) (the reason for the parameterisation)
    target = exp_se3(SVector(0.2, -0.1, 0.3, 0.5, -0.4, 0.2))
    loss(ξ) = sum(abs2, exp_se3(ξ) - target)
    ξk = zeros(SVector{6})
    for _ in 1:300
        ξk -= 0.1 * Zygote.gradient(loss, ξk)[1]
        @test is_se3(exp_se3(ξk); atol=1e-12)
    end
    @test exp_se3(ξk) ≈ target atol = 1e-4
end

@testset "Differentiable kinematics" begin
    head = pan_tilt_head()
    @test num_dofs(head) == 2
    # geometry at q = 0: neck offset + tilt offset, identity rotation
    T0 = forward_kinematics(head, [0.0, 0.0])
    @test T0 ≈ homogeneous(I(3), [0.02, 0.0, 0.51])
    # pure pan by π/2 rotates the tilt offset about z
    T = forward_kinematics(head, [π / 2, 0.0])
    @test ActiveVision.translation_part(T) ≈ [0.0, 0.02, 0.51] atol = 1e-12
    @test is_se3(forward_kinematics(head, [0.7, -0.3]))
    @test_throws DimensionMismatch forward_kinematics(head, [0.1])

    lim = JointLimits(head)
    @test lim.lower ≈ [-2.0, -0.8] && lim.upper ≈ [2.0, 0.8] && lim.vmax ≈ [3.0, 3.0]
    @test within_limits(lim, [0.0, 0.5]) && !within_limits(lim, [0.0, 0.9])

    rng = MersenneTwister(1)
    arm = serial_chain([[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]],
                       [[0, 0, 0.3], [0, 0, 0.1], [0.25, 0, 0], [0.2, 0, 0], [0.1, 0, 0], [0.05, 0, 0]])
    arm_fd = serial_chain([[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]],
                          [[0, 0, 0.3], [0, 0, 0.1], [0.25, 0, 0], [0.2, 0, 0], [0.1, 0, 0], [0.05, 0, 0]];
                          jacobian=:forwarddiff)
    for _ in 1:10
        q = randn(rng, 6)
        Ja = ActiveVision.fk_jacobian_analytic(arm, q)
        Jf = ActiveVision.fk_jacobian_forwarddiff(arm, q)
        @test Ja ≈ Jf atol = 1e-12
        # Zygote through the rrule == finite differences, for both rule flavours
        W = randn(rng, 4, 4)
        g(q) = sum(W .* forward_kinematics(arm, q))
        gd = fd_grad(g, q)
        @test Zygote.gradient(g, q)[1] ≈ gd atol = 1e-6
        @test Zygote.gradient(q -> sum(W .* forward_kinematics(arm_fd, q)), q)[1] ≈ gd atol = 1e-6
        # ForwardDiff straight through RigidBodyDynamics
        @test ForwardDiff.gradient(g, q) ≈ gd atol = 1e-6
    end
    # static-vector input keeps its type in the pullback
    gs = Zygote.gradient(q -> sum(forward_kinematics(head, q)), SVector(0.1, 0.2))[1]
    @test gs isa SVector{2}
    # concurrent calls share the locked cache safely
    qs = [randn(rng, 6) for _ in 1:64]
    ref = [forward_kinematics(arm, q) for q in qs]
    par = Vector{Any}(undef, 64)
    Threads.@threads for i in 1:64
        par[i] = forward_kinematics(arm, qs[i])
    end
    @test all(par .≈ ref)
end

@testset "Projection and IBVS" begin
    p = SVector(0.2, -0.1, 2.0)
    @test project(K, p) ≈ [320 + 500 * 0.1, 240 - 500 * 0.05]
    @test is_visible(K, p) && !is_visible(K, SVector(0.0, 0.0, -1.0))
    @test intrinsic_matrix(K) * p / p[3] ≈ [project(K, p)..., 1.0]
    # The AD Jacobian of the projection w.r.t. a camera twist is the classical
    # interaction matrix (Chaumette & Hutchinson 2006).
    rng = MersenneTwister(2)
    for _ in 1:20
        T_bc = exp_se3(SVector{6}(0.3 .* randn(rng, 6)))
        pc = SVector(0.4randn(rng), 0.4randn(rng), 1.5 + rand(rng))
        P = transform_point(T_bc, pc)
        s(δ) = (u = transform_point(inv_se3(T_bc * exp_se3(δ)), P); SVector(u[1] / u[3], u[2] / u[3]))
        J = ForwardDiff.jacobian(s, zeros(6))
        x, y = pc[1] / pc[3], pc[2] / pc[3]
        @test J ≈ ibvs_interaction_matrix(x, y, pc[3]) atol = 1e-10
    end
end

@testset "Batch AX = XB" begin
    rng = MersenneTwister(3)
    T_bt = exp_se3(SVector(1.5, 0.2, 0.3, 0.1, 0.2, 0.3))          # fixed calibration target
    T_bh = [exp_se3(SVector{6}(0.5 .* randn(rng, 6))) for _ in 1:8]
    T_ct = [inv_se3(T * X_TRUE) * T_bt for T in T_bh]                  # target seen from camera
    As, Bs = relative_motions(T_bh, T_ct)
    @test all(norm(ax_xb_residual(X_TRUE, A, B)) < 1e-10 for (A, B) in zip(As, Bs))
    X = solve_ax_xb(As, Bs)
    @test rotation_angle_error(X, X_TRUE) < 1e-9 && translation_error(X, X_TRUE) < 1e-9
    # noisy motions: closed form + manifold refinement
    T_ctn = [T * exp_se3(SVector{6}([1e-3 .* randn(rng, 3); 1e-3 .* randn(rng, 3)])) for T in T_ct]
    Asn, Bsn = relative_motions(T_bh, T_ctn)
    X0 = solve_ax_xb(Asn, Bsn)
    X1 = refine_ax_xb(X0, Asn, Bsn)
    @test is_se3(X1)
    @test rotation_angle_error(X1, X_TRUE) < 5e-3 && translation_error(X1, X_TRUE) < 1e-2
    cost(X) = sum(norm(ax_xb_residual(X, A, B))^2 for (A, B) in zip(Asn, Bsn))
    @test cost(X1) <= cost(X0) + 1e-12
    @test_throws ArgumentError solve_ax_xb(As[1:1], Bs[1:1])
end

@testset "Reprojection loss and online calibration" begin
    rng = MersenneTwister(4)
    head = pan_tilt_head()
    P = random_landmarks(30; rng)
    q = [0.1, -0.05]
    T_bh = forward_kinematics(head, q)
    u, vis = simulate_observations(T_bh, X_TRUE, K, P; σ_px=0.0, rng)
    ξt = log_se3(X_TRUE)
    w = Float64.(vis)
    uz = [all(isfinite, x) ? x : SVector(0.0, 0.0) for x in u]
    @test reprojection_loss(ξt, T_bh, K, P, uz; weights=w) < 1e-18
    @test huber(1.0, 2.0) == 0.5 && huber(16.0, 2.0) == 2 * (4 - 1)
    ξp = ξt + SVector(0.01, -0.02, 0.01, 0.02, 0.01, -0.03)
    L(ξ) = reprojection_loss(ξ, T_bh, K, P, uz; weights=w)
    gz = Zygote.gradient(L, ξp)[1]
    @test gz ≈ ForwardDiff.gradient(L, Vector(ξp)) rtol = 1e-8
    @test all(isfinite, Zygote.gradient(L, ξt)[1])

    # online Gauss–Newton from a 5 cm / ~11° wrong initial guess
    ξ0 = log_se3(X_TRUE * exp_se3(SVector(0.05, -0.04, 0.03, 0.1, -0.1, 0.15)))
    for marginalize in (true, false)
        cal = OnlineHandEyeCalibrator(K, P; ξ0, marginalize)
        for k in 1:40
            qk = [0.5sin(0.2k), 0.3cos(0.15k)]
            uk, _ = simulate_observations(forward_kinematics(head, qk), X_TRUE, K, P; σ_px=0.0, rng)
            update!(cal, head, qk, uk)
        end
        X = handeye_transform(cal)
        @test rotation_angle_error(X, X_TRUE) < 1e-8 && translation_error(X, X_TRUE) < 1e-8
        @test length(cal.frames) == cal.window
    end
    # corrupt frames are ignored, not fatal
    cal = OnlineHandEyeCalibrator(K, P; ξ0=ξt)
    update!(cal, fill(NaN, 4, 4), u)
    update!(cal, T_bh, fill(SVector(NaN, NaN), length(P)))
    @test cal.nupdates == 0 && isempty(cal.frames)
    @test_throws DimensionMismatch update!(cal, T_bh, u[1:5])

    # gross outliers are gated
    cal = OnlineHandEyeCalibrator(K, P; ξ0=ξt)
    for k in 1:15
        qk = [0.4sin(0.3k), 0.2cos(0.2k)]
        uk, _ = simulate_observations(forward_kinematics(head, qk), X_TRUE, K, P; σ_px=0.3,
                                      outlier_frac=0.2, outlier_px=80.0, rng)
        update!(cal, head, qk, uk)
    end
    X = handeye_transform(cal)
    @test rotation_angle_error(X, X_TRUE) < deg2rad(0.1) && translation_error(X, X_TRUE) < 2e-3
    C = calibration_covariance(cal; σ_px=0.3)
    @test all(isfinite, C) && isposdef(Symmetric(Matrix(C)))

    # Adam: Zygote gradient steps reduce the error
    cal = OnlineHandEyeCalibrator(K, P; ξ0=log_se3(X_TRUE * exp_se3(SVector(0.01, 0.01, -0.01, 0.02, -0.02, 0.02))),
                                  method=:adam, lr=2e-3, steps=3, marginalize=false)
    e0 = rotation_angle_error(handeye_transform(cal), X_TRUE)
    for k in 1:150
        qk = [0.5sin(0.1k), 0.3cos(0.07k)]
        uk, _ = simulate_observations(forward_kinematics(head, qk), X_TRUE, K, P; σ_px=0.0, rng)
        update!(cal, head, qk, uk)
    end
    @test rotation_angle_error(handeye_transform(cal), X_TRUE) < e0 / 5
end

@testset "Preprocessing" begin
    # smooth fast motion passes through untouched; spikes and NaNs are removed
    ef = EncoderFilter(2)
    rng = MersenneTwister(5)
    errs = Float64[]
    spikes = 0
    for k in 1:600
        t = k / 300
        q = [0.5sin(2π * 0.4t), 0.3sin(2π * 0.9t + 1)]
        m = copy(q)
        if k > 10 && rand(rng) < 0.03
            m[rand(rng, 1:2)] += 0.3 * (2rand(rng) - 1) + 0.05; spikes += 1
        end
        k == 300 && (m[1] = NaN)
        push!(errs, maximum(abs, filter_encoders!(ef, m) - q))
    end
    @test spikes > 5
    @test maximum(errs) < 1e-3
    # a real level shift is accepted after a few samples
    h = HampelFilter(1; window=7, k=3.0, floor=1e-3)
    for _ in 1:10
        hampel!(h, [0.0])
    end
    outs = [hampel!(h, [1.0])[1][1] for _ in 1:6]
    @test outs[1] == 0.0 && outs[end] == 1.0
    reset!(h)
    @test hampel!(h, [5.0])[1][1] == 5.0
    @test_throws ArgumentError HampelFilter(1; window=2)

    kf = KeypointFilter(2; floor_px=3.0)
    for k in 1:6
        filter_keypoints!(kf, [SVector(100.0 + k, 50.0), SVector(200.0, 80.0 - k)])
    end
    out = filter_keypoints!(kf, [SVector(107.0, 50.0), SVector(260.0, 74.0)])   # second one jumps 60 px
    @test out[1] == SVector(107.0, 50.0) && all(isnan, out[2])
    @test all(isnan, filter_keypoints!(kf, [SVector(NaN, NaN), SVector(200.0, 73.0)])[1])

    r = [1.0, 1.2, 0.9, 1.1, 50.0, 0.8, 30.0]
    inl = residual_inliers(r, trues(7); k=4.0, floor=5.0)
    @test inl == BitVector([1, 1, 1, 1, 0, 1, 0])
    @test residual_inliers(r, falses(7)) == falses(7)
end

@testset "Gaze control" begin
    head = pan_tilt_head()
    ctrl = GazeController(head, X_TRUE, K; dt=1 / 60)
    target = SVector(2.0, 0.8, 0.9)                     # up and to the left
    q = [0.0, 0.0]
    for _ in 1:400
        q = gaze_step(ctrl, q, target)
    end
    e = gaze_error(q, ctrl, target, image_center(K))
    @test norm(e[1:2]) * K.fx < 1.0                      # centred to within a pixel
    @test within_limits(ctrl.limits, q)

    # gradient method decreases the loss
    ctrl_g = GazeController(head, X_TRUE, K; method=:gradient, gain=0.5)
    q0 = [0.0, 0.0]
    l0 = gaze_loss(q0, ctrl_g, target, image_center(K), q0)
    q1 = gaze_step(ctrl_g, q0, target)
    @test gaze_loss(q1, ctrl_g, target, image_center(K), q1) < l0
    # Zygote gradient of the gaze loss matches finite differences
    gl(q) = gaze_loss(q, ctrl, target, image_center(K), [0.05, -0.02])
    @test Zygote.gradient(gl, [0.1, 0.05])[1] ≈ fd_grad(gl, [0.1, 0.05]) atol = 1e-6

    # target behind the head: the bearing fallback turns the head round
    behind = SVector(-2.0, 0.3, 0.5)
    q = [0.0, 0.0]
    for _ in 1:600
        q = gaze_step(ctrl, q, behind)
    end
    pc = transform_point(inv_se3(forward_kinematics(head, q) * X_TRUE), behind)
    @test pc[3] > 0                                      # now in front of the camera
    @test abs(q[1]) > 1.5

    # unreachable target: the head stops at the limit rather than passing it
    q = [0.0, 0.0]
    for _ in 1:600
        q = gaze_step(ctrl, q, SVector(0.3, 0.0, 5.0))  # straight up, beyond tilt range
    end
    @test within_limits(ctrl.limits, q) && q[2] < -0.7

    # non-finite inputs hold position
    @test gaze_step(ctrl, [0.1, 0.1], SVector(NaN, 0.0, 1.0)) == [0.1, 0.1]
    @test_throws ArgumentError GazeController(head, 2X_TRUE, K)
end

@testset "Simulation plant" begin
    p = BacklashPlant([0.0]; backlash=0.01, τ=0.0)
    @test step!(p, [0.004], 0.01) == [0.0]               # inside the dead band
    @test step!(p, [0.02], 0.01) ≈ [0.015]               # dragged by the far side
    @test step!(p, [0.012], 0.01) ≈ [0.015]              # reversal: dead band again
    wp = WalkingPerturbation(2; amplitude=0.01, rng=MersenneTwister(6))
    @test maximum(maximum(abs, wp(t)) for t in 0:0.01:3) <= 0.015 + 1e-12
    enc = EncoderModel(; σ=0.0, spike_prob=1.0, spike_mag=0.1, rng=MersenneTwister(7))
    @test all(abs.(measure(enc, zeros(100))) .<= 0.1)
end

@testset "Closed-loop online calibration" begin
    rng = MersenneTwister(8)
    head = pan_tilt_head()
    P = random_landmarks(30; rng)
    ξ0 = log_se3(X_TRUE * exp_se3(SVector(0.05, -0.04, 0.03, 0.1, -0.1, 0.15)))
    res = simulate_calibration(head, X_TRUE, K, P; ξ0, nframes=400, rng)
    # walking perturbations, backlash, encoder noise + spikes, 0.5 px pixel noise,
    # 2 % keypoint outliers: sub-millimetre and sub-degree
    @test res.trans_err[end] < 1e-3
    @test rad2deg(res.rot_err[end]) < 0.1
    @test maximum(res.trans_err[300:end]) < 1.5e-3
end

include("test_extended.jl")
include("test_extensions.jl")
include("verification.jl")

@testset "Aqua" begin
    Aqua.test_all(ActiveVision; ambiguities=false, persistent_tasks=false)
end

end
