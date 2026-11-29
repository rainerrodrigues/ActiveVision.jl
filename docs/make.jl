using Documenter
using ActiveVision

# AV_LOCAL_DOCS=1 builds without source links or deployment (e.g. before the first commit)
const LOCAL = get(ENV, "AV_LOCAL_DOCS", "0") == "1"

DocMeta.setdocmeta!(ActiveVision, :DocTestSetup, :(using ActiveVision); recursive=true)

makedocs(;
    modules=[ActiveVision],
    sitename="ActiveVision.jl",
    repo=Remotes.GitHub("rainerrodrigues", "ActiveVision.jl"),
    remotes=LOCAL ? nothing : Dict(),
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true", edit_link="main"),
    pages=[
        "Home" => "index.md",
        "Calibration" => "calibration.md",
        "Gaze control" => "gaze.md",
        "Perception and data" => "perception.md",
        "Verification" => "verification.md",
        "API" => [
            "api/geometry.md", "api/calibration.md", "api/control.md", "api/perception.md", "api/simulation.md",
        ],
    ],
    checkdocs=:exports,
)

LOCAL || deploydocs(; repo="github.com/rainerrodrigues/ActiveVision.jl", devbranch="main")
