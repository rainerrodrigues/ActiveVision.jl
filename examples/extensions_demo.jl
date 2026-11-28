# Package-extension demo: offline log cleaning (KaosCleaner.jl) and synthetic
# camera rendering (SpatialRender.jl):
#
#   pkg> add KaosCleaner SpatialRender

using ActiveVision, KaosCleaner, SpatialRender, StaticArrays, Random

# 1. Clean a recorded encoder log (centred Hampel + interpolation)
path = tempname() * ".csv"
open(path, "w") do io
    println(io, "t,pan,tilt")
    for k in 1:200
        println(io, 0.01k, ",", 0.5sin(0.05k) + (k in (50, 120) ? 0.8 : 0.0), ",", 0.2cos(0.03k))
    end
end
df = clean_sensor_log(path; columns=["pan", "tilt"])
println("max |pan - truth| after cleaning: ", maximum(abs.(df.pan .- [0.5sin(0.05k) for k in 1:200])))

# 2. Render what the head camera sees (needs an OpenGL 4.1 context)
K   = CameraIntrinsics(500.0, 500.0, 320.0, 240.0)
T   = forward_kinematics(pan_tilt_head(), [0.2, -0.1]) * optical_mount()
img = render_camera_view(random_landmarks(50; rng=MersenneTwister(1)), T, K)
SpatialRender.write_png("head_camera.png", img)
println("wrote head_camera.png ", size(img))
