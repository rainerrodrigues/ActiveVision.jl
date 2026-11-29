# Benchmarks of the real-time paths. Run with
#   julia --project=benchmark benchmark/benchmarks.jl
using ActiveVision, BenchmarkTools, StaticArrays, Random, Printf

const head = pan_tilt_head()
const K = CameraIntrinsics(500.0, 500.0, 320.0, 240.0)
const X = optical_mount(; offset=(0.05, 0.01, 0.03), rpy=(0.02, -0.01, 0.03))
const T_BT = homogeneous(exp_so3(SVector(0.0, 0.0, 0.3)), SVector(2.0, 0.1, 0.5))
const rng = MersenneTwister(1)
const P = random_landmarks(30; rng)
const board = [SVector(0.0, 0.25(i - 4), 0.2(j - 3)) for i in 0:8 for j in 0:6]

const SUITE = BenchmarkGroup()

SUITE["kinematics"] = BenchmarkGroup()
SUITE["kinematics"]["forward_kinematics"] = @benchmarkable forward_kinematics($head, q) setup = (q = [0.3, -0.2])
SUITE["kinematics"]["exp_se3"] = @benchmarkable exp_se3(ξ) setup = (ξ = SVector(0.1, -0.2, 0.3, 0.4, -0.5, 0.6))

# hand-eye calibrator with a full window
function handeye_setup()
    cal = OnlineHandEyeCalibrator(K, P; ξ0=log_se3(X))
    frames = map(1:30) do k
        q = [0.4sin(0.2k), 0.2cos(0.15k)]
        (q, simulate_observations(forward_kinematics(head, q), X, K, P; σ_px=0.5, rng)[1])
    end
    for (q, u) in frames[1:20]
        update!(cal, head, q, u)
    end
    return cal, frames[21:30]
end
SUITE["calibration"] = BenchmarkGroup()
SUITE["calibration"]["handeye update!"] = @benchmarkable (for (q, u) in fr; update!(cal, $head, q, u); end) setup = ((cal, fr) = handeye_setup()) evals = 1

# full rig calibrator with 40 keyframes (21 parameters)
function rig_setup()
    cam = CameraModel(K)
    cal = OnlineCalibrator(head, cam, board; X0=X, T_bt0=T_BT, estimate_target=true, estimate_time_offset=true,
                           estimate_intrinsics=true, estimate_distortion=true)
    truth = RigTruth(X=[X], cameras=[cam], T_bt=T_BT, td=0.01)
    simulate_rig_calibration(head, truth, board, cal; nframes=60, rng=MersenneTwister(2))
    obs = [predict_observations(cal, [0.3sin(0.1k), 0.2cos(0.1k)])[1] for k in 1:10]
    return cal, obs
end
SUITE["calibration"]["rig update!"] = @benchmarkable (for k in 1:10; update!(cal, [0.3sin(0.1k), 0.2cos(0.1k)], [0.0, 0.0], obs[k]); end) setup = ((cal, obs) = rig_setup()) evals = 1
SUITE["calibration"]["next_best_view"] = @benchmarkable next_best_view(cal, cands) setup = (cal = rig_setup()[1]; cands = candidate_views(JointLimits($head), 40; rng=MersenneTwister(3))) evals = 1

SUITE["gaze"] = BenchmarkGroup()
const ctrl = GazeController(head, X, K)
const tgt = SVector(2.0, 0.5, 0.8)
SUITE["gaze"]["gaze_step"] = @benchmarkable gaze_step($ctrl, q, $tgt) setup = (q = [0.1, 0.0])
SUITE["gaze"]["mpc_step! (H=8)"] = @benchmarkable mpc_step!(mpc, q, $tgt) setup = (mpc = GazeMPC($ctrl; horizon=8); q = [0.1, 0.0])

if abspath(PROGRAM_FILE) == @__FILE__
    tune!(SUITE)
    results = run(SUITE; verbose=false, seconds=3)
    for (g, grp) in sort(collect(results); by=first), (name, t) in sort(collect(grp); by=first)
        m = median(t)
        @printf("%-12s %-22s %10.3f µs  %8d allocs  %10.1f KiB\n", g, name, m.time / 1e3, m.allocs, m.memory / 1024)
    end
end
