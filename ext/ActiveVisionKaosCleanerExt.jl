module ActiveVisionKaosCleanerExt

using ActiveVision
import KaosCleaner
using KaosCleaner: CleanOptions, load_dataset, clean_dataset!

"""
    clean_sensor_log(path; columns=nothing, time_column=nothing, epoch_unit=nothing,
                     outliers="hampel", outlier_window=7, outlier_threshold=nothing,
                     impute="interpolate", resample=nothing, resample_method="linear") -> DataFrame

Clean a recorded encoder / keypoint log (CSV, TSV, Parquet, JSON, Excel) with
KaosCleaner.jl before offline calibration or replay:

* `columns` — signal columns to screen for outliers (default: every numeric
  column except `time_column`);
* `outliers` — `"hampel"` (rolling, `outlier_window` rows), `"mad"`, `"iqr"` or
  `"zscore"`; flagged samples become `missing` and are then filled by `impute`
  (`nothing` keeps them `missing`);
* `time_column` / `epoch_unit` (`"s"`, `"ms"`, `"us"`, `"ns"`) — timestamps;
  with `resample` (e.g. `"10ms"`) the log is put on a uniform grid.

KaosCleaner's Hampel filter is centred (non-causal), so it is the better choice
for logs; the streaming [`ActiveVision.EncoderFilter`](@ref) is for live data.
"""
function ActiveVision.clean_sensor_log(path::AbstractString; columns=nothing, time_column=nothing,
                                       epoch_unit=nothing, outliers::Union{Nothing, String}="hampel",
                                       outlier_window::Integer=7, outlier_threshold=nothing,
                                       impute::Union{Nothing, String}="interpolate",
                                       resample::Union{Nothing, String}=nothing,
                                       resample_method::String="linear")
    tc = time_column === nothing ? nothing : String(time_column)
    epoch = (tc === nothing || epoch_unit === nothing) ? Dict{String, String}() : Dict(tc => String(epoch_unit))
    cols = columns === nothing ? nothing : [String(c) for c in columns]
    plan = outliers === nothing ? nothing : cols === nothing ? outliers : Dict(c => outliers for c in cols)
    fill = impute === nothing ? nothing : cols === nothing ? impute : Dict(c => impute for c in cols)
    opts = CleanOptions(; time_column=tc, epoch, outliers=plan, outlier_window=Int(outlier_window),
                        outlier_threshold=outlier_threshold === nothing ? nothing : Float64(outlier_threshold),
                        impute=fill, resample, resample_method,
                        rename=false, dedupe=false, drop_empty_rows=false)
    return clean_dataset!(load_dataset(path, opts), opts)
end

end
