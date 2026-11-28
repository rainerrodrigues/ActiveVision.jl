# Property-based safety and bound verification.
#
# Each property is checked on many randomised cases (reproducible: set
# VERIJUL_SEED to replay a failure). VeriJul's functional coverage records which
# interesting regions of the input space the random cases actually reached, and
# the tests require every bin to be hit, so a property cannot pass vacuously.

using VeriJul: CoverGroup, sample!, coverage, uncovered, test_seed
using IntervalArithmetic: interval, issubset_interval, isguaranteed

@testset "Verification" begin
    seed = test_seed()
    rng = Xoshiro(seed)
    head = pan_tilt_head()
    lim = JointLimits(head)
    ctrl = GazeController(head, X_TRUE, K; dt=1 / 60)
    vstep = lim.vmax .* ctrl.dt
    tol = 1e-12

    # Region of a joint value relative to its limits.
    region(q, i) = q <= lim.lower[i] + 0.05 ? :near_lower : q >= lim.upper[i] - 0.05 ? :near_upper : :interior

    @testset "safe_command: hard stops and velocity limits" begin
        cg = CoverGroup("safe_command inputs",
                        :command => ["finite" => :finite, "nan" => :nan, "inf" => :inf],
                        :step => ["within vmax·dt" => :small, "exceeds vmax·dt" => :large],
                        :region => [:near_lower, :interior, :near_upper];
                        cross=[(:command, :region)])
        for _ in 1:5000
            q_now = lim.lower .+ rand(rng, 2) .* (lim.upper .- lim.lower)
            rand(rng) < 0.3 && (q_now[rand(rng, 1:2)] = rand(rng, Bool) ? lim.lower[1] : lim.upper[1])
            q_now = clamp.(q_now, lim.lower, lim.upper)
            scale = rand(rng, (0.5, 5.0, 500.0))
            q_cmd = q_now .+ scale .* vstep .* randn(rng, 2)
            kind = rand(rng, (:finite, :finite, :nan, :inf))
            kind === :nan && (q_cmd[rand(rng, 1:2)] = NaN)
            kind === :inf && (q_cmd[rand(rng, 1:2)] = rand(rng, (Inf, -Inf)))
            out = safe_command(q_cmd, q_now, lim, ctrl.dt)
            @test all(isfinite, out)
            @test all(lim.lower .- tol .<= out .<= lim.upper .+ tol)
            @test all(abs.(out .- q_now) .<= vstep .+ tol)
            fin = isfinite.(q_cmd)
            big = any(abs.(q_cmd[fin] .- q_now[fin]) .> vstep[fin])
            sample!(cg; command=kind, step=big ? :large : :small, region=region(q_now[1], 1))
        end
        @test coverage(cg) == 1.0 || (@info uncovered(cg); false)
    end

    @testset "safe_command: interval proof over the whole input domain" begin
        # Interval evaluation of the actual safety functions over *all* real
        # commands and *all* current positions inside the limits. The enclosures
        # are rigorous (outward rounding), so these are proofs, not samples.
        # Non-finite commands never reach these functions: safe_command replaces
        # them by q_now, which lies in the same box.
        for i in eachindex(lim.lower)
            lo, hi, s = lim.lower[i], lim.upper[i], lim.vmax[i] * ctrl.dt
            qc = interval(-Inf, Inf)
            qn = interval(lo, hi)
            pos = safe_position(qc, qn, interval(lo), interval(hi), interval(s))
            stp = safe_step(qc, qn, interval(lo), interval(hi), interval(s))
            @test isguaranteed(pos) && isguaranteed(stp)
            @test issubset_interval(pos, interval(lo, hi))          # never past a hard stop
            @test issubset_interval(stp, interval(-s, s))           # never faster than vmax
        end
        # The two forms are the same function (translation invariance of clamp);
        # check the identity in floating point, where it holds to rounding.
        for _ in 1:10_000
            lo, hi = -2rand(rng), 2rand(rng); s = 0.1rand(rng)
            qn = lo + rand(rng) * (hi - lo); qc = 10randn(rng)
            @test abs(safe_position(qc, qn, lo, hi, s) - (qn + safe_step(qc, qn, lo, hi, s))) <= 4eps(max(abs(qn), 1.0))
        end
    end

    @testset "closed-loop gaze: limits hold under noisy keypoints/targets" begin
        cg = CoverGroup("gaze rollouts",
                        :noise => ["clean" => x -> x == 0, "moderate" => x -> 0 < x <= 0.05, "heavy" => x -> x > 0.05],
                        :corrupted => [true, false],
                        :reached => [:near_lower, :interior, :near_upper],
                        :target => ["front" => :front, "behind" => :behind, "unreachable" => :unreachable])
        for trial in 1:60
            q = clamp.(lim.lower .+ rand(rng, 2) .* (lim.upper .- lim.lower), lim.lower, lim.upper)
            kind = rand(rng, (:front, :behind, :unreachable))
            target = kind === :front ? SVector(2.0, 2randn(rng), 0.5 + randn(rng)) :
                     kind === :behind ? SVector(-2.0, 2randn(rng), 0.5 + randn(rng)) :
                     SVector(0.2randn(rng), 0.2randn(rng), rand(rng, (-1, 1)) * 6.0)
            σ = rand(rng, (0.0, 0.02, 0.2))                # metres of target-position noise
            corrupt = rand(rng, Bool)
            q_prev = copy(q)
            regions = Set{Symbol}()
            for k in 1:200
                tk = target + σ * randn(rng, SVector{3, Float64})
                corrupt && rand(rng) < 0.05 && (tk = SVector(NaN, tk[2], tk[3]))
                qm = q .+ 1e-4 .* randn(rng, 2)            # noisy encoders
                corrupt && rand(rng) < 0.02 && (qm[1] += 0.3)  # encoder spike
                qm = clamp.(qm, lim.lower, lim.upper)
                q_new = gaze_step(ctrl, qm, tk; q_prev)
                @test all(isfinite, q_new)
                @test all(lim.lower .- tol .<= q_new .<= lim.upper .+ tol)
                @test all(abs.(q_new .- qm) .<= vstep .+ tol)
                q_prev = qm
                q = q_new
                push!(regions, region(q[2], 2))
            end
            for r in regions
                sample!(cg; noise=σ, corrupted=corrupt, reached=r, target=kind)
            end
        end
        @test coverage(cg) == 1.0 || (@info uncovered(cg); false)
    end

    @testset "exp_se3 always lands on SE(3)" begin
        cg = CoverGroup("twist magnitudes",
                        :angle => ["zero" => x -> x == 0, "tiny" => x -> 0 < x < 1e-4, "moderate" => x -> 1e-4 <= x < 3,
                                   "near π" => x -> 3 <= x <= π + 0.2, "wrapped" => x -> x > π + 0.2])
        for _ in 1:3000
            θ = rand(rng, (0.0, 1e-7 * rand(rng), 3rand(rng), π + 0.1 * (2rand(rng) - 1), 10rand(rng) + 4))
            ξ = SVector{6}([10 .* randn(rng, 3); θ .* normalize(randn(rng, 3))])
            T = exp_se3(ξ)
            @test is_se3(T; atol=1e-9)
            sample!(cg; angle=θ)
        end
        @test coverage(cg) == 1.0 || (@info uncovered(cg); false)
    end

    @testset "online calibration error bounds" begin
        cg = CoverGroup("calibration scenarios",
                        :pixel_noise => ["low" => x -> x <= 0.3, "high" => x -> x > 0.3],
                        :outliers => ["none" => x -> x == 0, "some" => x -> x > 0],
                        :init_error => ["small" => x -> x < 0.1, "large" => x -> x >= 0.1])
        for trial in 1:8
            σ_px = (0.2, 0.6)[mod1(trial, 2)]
            out = (0.0, 0.05)[mod1(cld(trial, 2), 2)]
            mag = (0.03, 0.15)[mod1(cld(trial, 4), 2)]
            δ0 = SVector{6}(mag .* normalize(randn(rng, 6)))
            P = random_landmarks(30; rng)
            res = simulate_calibration(head, X_TRUE, K, P; ξ0=log_se3(X_TRUE * exp_se3(δ0)), nframes=250,
                                       σ_px, outlier_frac=out, rng)
            # accuracy bounds: sub-millimetre-ish translation, well below a tenth of a degree
            @test res.trans_err[end] < 2e-3
            @test rad2deg(res.rot_err[end]) < 0.1
            # consistency: the actual error is inside 5σ of the reported covariance
            C = calibration_covariance(res.calibrator; σ_px)
            e = se3_minus(res.X, X_TRUE)
            @test sqrt(e' * (Matrix(C) \ e)) < 5 * sqrt(6)
            sample!(cg; pixel_noise=σ_px, outliers=out, init_error=norm(δ0))
        end
        @test coverage(cg) == 1.0 || (@info uncovered(cg); false)
    end
end
