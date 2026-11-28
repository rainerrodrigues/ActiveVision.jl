# Package extensions: KaosCleaner (offline log cleaning) and SpatialRender
# (camera conventions, ROS 2 bags, rendered-image closed loop).

import KaosCleaner
import SpatialRender

@testset "Extensions" begin
    @test Base.get_extension(ActiveVision, :ActiveVisionKaosCleanerExt) !== nothing
    @test Base.get_extension(ActiveVision, :ActiveVisionSpatialRenderExt) !== nothing

    @testset "KaosCleaner: clean_sensor_log" begin
        path = tempname() * ".csv"
        open(path, "w") do io
            println(io, "t,pan,tilt")
            for k in 1:200
                println(io, 0.01k, ",", 0.5sin(0.05k) + (k in (50, 120) ? 0.8 : 0.0), ",", 0.2cos(0.03k))
            end
        end
        df = clean_sensor_log(path; columns=["pan", "tilt"])
        @test maximum(abs.(df.pan .- [0.5sin(0.05k) for k in 1:200])) < 1e-3
        @test maximum(abs.(df.tilt .- [0.2cos(0.03k) for k in 1:200])) < 1e-12
    end

    @testset "SpatialRender: camera conventions" begin
        T = forward_kinematics(PT_HEAD, [0.3, -0.2]) * X_TRUE
        cam = spatialrender_camera(T, K)
        for P in (SVector(2.0, 0.3, 0.7), SVector(2.5, 0.9, 0.2), SVector(1.5, -0.4, 1.1))
            clip = Matrix{Float64}(SpatialRender.projection_matrix(cam)) * Matrix{Float64}(SpatialRender.view_matrix(cam)) * [P; 1.0]
            ndc = clip[1:3] ./ clip[4]
            u_gl = SVector((ndc[1] + 1) / 2 * K.width, (1 - ndc[2]) / 2 * K.height)
            @test u_gl ≈ project(K, transform_point(inv_se3(T), P)) atol = 1e-3
        end
    end

    @testset "SpatialRender: ROS 2 bag record and replay" begin
        rng = MersenneTwister(51)
        Pt = board(rng)
        cam = CameraModel(K)
        td = 0.015
        qf(t) = [0.6sin(0.9t), 0.35sin(1.3t + 1)]
        jst = [round(Int64, k * 2e6) for k in 0:2500]                 # 500 Hz encoders
        cst = [round(Int64, k * 1e9 / 30) for k in 3:145]              # 30 Hz camera
        px = map(cst) do t
            Tcb = inv_se3(forward_kinematics(PT_HEAD, qf(t * 1e-9 + td)) * X_TRUE)
            [(p = transform_point(Tcb, transform_point(T_BT, P)); is_visible(cam, p) ? project(cam, p) : SVector(NaN, NaN))
             for P in Pt]
        end
        path = tempname() * ".mcap"
        write_calibration_bag(path; joint_names=["pan", "tilt"], joint_stamps=jst, joint_positions=[qf(t * 1e-9) for t in jst],
                              cameras=[(topic="/camera/keypoints", stamps=cst, pixels=px)])
        s = read_bag_streams(path)
        @test s.joint_names == ["pan", "tilt"] && length(s.joint_stamps) == length(jst)
        @test length(s.keypoints[1]) == length(cst)
        k = findfirst(i -> all(isfinite, px[5][i]), eachindex(Pt))
        @test s.keypoints[1][5][2][k] ≈ px[5][k] atol = 1e-3                     # Float32 on the wire
        cal = OnlineCalibrator(PT_HEAD, cam, Pt; X0=X_TRUE * exp_se3(SVector(0.02, 0.01, -0.01, 0.03, -0.02, 0.04)),
                               T_bt0=T_BT * exp_se3(SVector(0.05, 0, 0, 0, 0.03, 0)), estimate_target=true,
                               estimate_time_offset=true)
        @test replay_bag(path, cal) == length(cst)
        @test abs(time_offset(cal) - td) < 5e-4
        @test rotation_angle_error(handeye_transform(cal), X_TRUE) < deg2rad(0.05)
        hec = OnlineHandEyeCalibrator(K, [transform_point(T_BT, P) for P in Pt]; ξ0=log_se3(X_TRUE))
        @test replay_bag(path, hec, PT_HEAD) == length(cst)
        @test_throws ArgumentError replay_bag(path, hec, PT_HEAD; joint_names=["yaw", "pitch"])
    end

    @testset "SpatialRender: closed loop through rendered images" begin
        gl_ok = try
            SpatialRender.render_offscreen(SpatialRender.Scene(); width=8, height=8); true
        catch
            false
        end
        if gl_ok
            rng = MersenneTwister(52)
            P = random_landmarks(30; rng)
            ξ0 = log_se3(X_TRUE * exp_se3(SVector(0.03, -0.02, 0.02, 0.05, -0.05, 0.08)))
            res = simulate_image_calibration(PT_HEAD, X_TRUE, K, P; ξ0, nframes=30, rng)
            @test res.rot_err[end] < deg2rad(0.02) && res.trans_err[end] < 1e-3
            @test minimum(res.detected) >= 10
            @test_throws ArgumentError render_landmarks_image(P, X_TRUE, CameraIntrinsics(500, 500, 300, 240))
        else
            @info "No OpenGL context available; skipping the rendered-image loop"
            @test_skip false
        end
    end
end
