#!/usr/bin/env julia
# CLI entrypoint for the LingXiaoPlasma cross-model validation & benchmark suite.
#
# Examples:
#   julia --project=LingXiaoBenchmarks.jl LingXiaoBenchmarks.jl/bin/run_benchmarks.jl --profile=smoke
#   julia --project=LingXiaoBenchmarks.jl LingXiaoBenchmarks.jl/bin/run_benchmarks.jl \
#       --cases=alfven_mhd_1d,gem_reconnection_2d --solvers=fluid,lbm,pic --profile=physics --plot

using LingXiaoBase
using LingXiaoBenchmarks

function _parse_csv_syms(raw::AbstractString)
    items = filter(!isempty, strip.(split(raw, ',')))
    return Symbol.(items)
end

function _parse_csv_strs(raw::AbstractString)
    return String.(filter(!isempty, strip.(split(raw, ','))))
end

function main()
    profile = :smoke
    cases = :all
    solvers = :all
    models = :all
    backend = :cpu
    threads = 4
    compare_only = false
    do_plot = false
    out_dir = nothing

    for arg in ARGS
        if startswith(arg, "--profile=")
            profile = Symbol(split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--cases=")
            cases = _parse_csv_syms(split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--solvers=")
            solvers = _parse_csv_syms(split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--models=")
            models = _parse_csv_strs(split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--backend=")
            backend = Symbol(split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--threads=")
            threads = parse(Int, split(arg, '='; limit = 2)[2])
        elseif startswith(arg, "--out-dir=")
            out_dir = String(split(arg, '='; limit = 2)[2])
        elseif arg == "--compare-only"
            compare_only = true
        elseif arg == "--plot"
            do_plot = true
        elseif arg in ("-h", "--help")
            println("""
            Usage: run_benchmarks.jl [options]
              --profile=smoke|physics     Run profile (default: smoke)
              --cases=a,b                 Comma-separated case_ids (default: all)
              --solvers=fluid,lbm,...     Comma-separated solvers (default: all)
              --models=m1,m2              Comma-separated model names (default: all)
              --threads=N                 Julia threads per solver subprocess (default: 4)
              --backend=cpu|cuda          Execution backend hint (default: cpu)
              --out-dir=PATH              Output directory (default: results/<profile>)
              --compare-only              Re-evaluate existing outputs without running solvers
              --plot                      Generate CairoMakie plots (if CairoMakie is installed)
            """)
            return 0
        else
            error("Unknown argument: $arg")
        end
    end

    root = out_dir === nothing ? joinpath(@__DIR__, "..", "results", string(profile)) : out_dir
    suite = if compare_only
        evaluate_suite(root; profile = profile, cases = cases, solvers = solvers, models = models)
    else
        run_benchmark_suite(;
            cases = cases, solvers = solvers, models = models,
            profile = profile, backend = backend, threads = threads, out_root = root,
        )
    end

    rep = generate_report(suite, root)
    println("\nReports generated:")
    println("  Markdown: ", rep.markdown)
    println("  CSV:      ", rep.csv)
    println("  JSON:     ", rep.json)

    if do_plot
        try
            @eval using CairoMakie
            by_case = Dict{Symbol, Vector{BenchmarkResult}}()
            for r in suite.records
                r.result === nothing && continue
                push!(get!(by_case, r.entry.case_id, BenchmarkResult[]), r.result)
            end
            for (cid, resv) in by_case
                plots = Base.invokelatest(plot_case_comparison, cid, resv, joinpath(root, "plots"))
                for p in plots
                    println("  Plot:     ", p)
                end
            end
        catch ex
            @warn "Plotting skipped (--plot requested, CairoMakie unavailable or failed)" exception = (ex, catch_backtrace())
        end
    end

    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
