"""
    LingXiaoBenchmarks

Workspace orchestration, isolated subprocess runner, reporting, and optional
`CairoMakie` visualization package for cross-model physics validation across
all `LingXiaoPlasma` plasma solvers.
"""
module LingXiaoBenchmarks

using Dates: Dates
using LingXiaoBase
using LingXiaoTest
using Printf: @printf, @sprintf
using TOML: TOML

include("registry.jl")
include("runner.jl")
include("reports.jl")

"""
    plot_case_comparison(case_id::Symbol, results::Vector{BenchmarkResult}, out_dir::AbstractString)

Generate multi-panel cross-model comparison plots for `case_id` using `CairoMakie`
(available when `using CairoMakie` is loaded via `LingXiaoBenchmarksMakieExt`).
"""
function plot_case_comparison(
        case_id::Symbol,
        results::Vector{BenchmarkResult},
        out_dir::AbstractString,
    )
    ext = Base.get_extension(@__MODULE__, :LingXiaoBenchmarksMakieExt)
    ext === nothing && error("Load `using CairoMakie` to enable `plot_case_comparison`.")
    return ext._plot_case_comparison(case_id, results, out_dir)
end

export BenchmarkEntry, BENCHMARK_REGISTRY, PARITY_PAIRS, PHASE1_CASES, PHASE2_CASES, COUPLING_CASES, ALL_CASES
export RunRecord, run_benchmark_suite, evaluate_suite, import_legacy_magnetosphere_dir
export generate_report, plot_case_comparison

end # module LingXiaoBenchmarks
