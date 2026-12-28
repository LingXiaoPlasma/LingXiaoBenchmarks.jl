# ==============================================================================
# Isolated Subprocess Multi-Solver Orchestrator & Evaluator
# ==============================================================================

"""
    RunRecord

Execution and contract-evaluation record for a single `(case_id, solver, model)` run.
"""
struct RunRecord
    entry::BenchmarkEntry
    status::Symbol                # :ok | :error | :missing
    wall_s::Float64
    out_dir::String
    log_path::String
    result::Union{Nothing, BenchmarkResult}
    checks::Vector{CheckResult}
    error_msg::String
end

const WORKSPACE_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const ADAPTERS_DIR = normpath(joinpath(@__DIR__, "..", "adapters"))

# An adapter needing packages outside its solver's own `[deps]` ships a dedicated
# environment in `adapters/<solver_short>/`; all others run in the solver repo's project.
function _adapter_project(solver_short::Symbol)::String
    dedicated = joinpath(ADAPTERS_DIR, String(solver_short))
    isfile(joinpath(dedicated, "Project.toml")) && return dedicated
    return joinpath(WORKSPACE_ROOT, SOLVER_DIRS[solver_short])
end

function _filter_entries(;
        cases::Union{Symbol, AbstractVector{Symbol}} = :all,
        solvers::Union{Symbol, AbstractVector{Symbol}} = :all,
        models::Union{Symbol, AbstractVector{String}} = :all,
    )::Vector{BenchmarkEntry}
    return filter(BENCHMARK_REGISTRY) do e
        c_ok = cases === :all || e.case_id in cases
        s_ok = solvers === :all || e.solver_short in solvers
        m_ok = models === :all || e.model in models
        return c_ok && s_ok && m_ok
    end
end

function _run_single_entry(
        entry::BenchmarkEntry,
        spec::AbstractBenchmarkSpec,
        out_root::AbstractString;
        backend::Symbol = :cpu,
        threads::Integer = 4,
    )::RunRecord
    run_tag = "$(entry.solver_short)_$(entry.model)"
    run_dir = joinpath(out_root, string(entry.case_id), run_tag)
    mkpath(run_dir)
    cfg_path = joinpath(run_dir, "run_config.toml")
    log_path = joinpath(run_dir, "run.log")

    cfg = Dict{String, Any}(
        "case_id" => String(entry.case_id),
        "profile" => String(spec.profile),
        "solver" => entry.solver,
        "solver_short" => String(entry.solver_short),
        "model" => entry.model,
        "tier" => String(entry.tier),
        "backend" => String(backend),
        "out_dir" => run_dir,
        "spec" => spec_to_dict(spec),
    )
    open(cfg_path, "w") do io
        TOML.print(io, cfg)
    end

    project_dir = _adapter_project(entry.solver_short)
    adapter_path = joinpath(ADAPTERS_DIR, entry.adapter)
    cmd = addenv(
        `$(Base.julia_cmd()) --threads=$(Int(threads)) --project=$project_dir $adapter_path $cfg_path`,
        "OMP_NUM_THREADS" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
    )

    t0 = time()
    ok = true
    err_msg = ""
    open(log_path, "w") do io
        println(io, "# Command: ", cmd)
        println(io, "# Started: ", Dates.now())
        flush(io)
        try
            run(pipeline(cmd; stdout = io, stderr = io))
        catch ex
            ok = false
            err_msg = sprint(showerror, ex)
            println(io, "\n# ERROR: ", err_msg)
        end
    end
    wall_s = time() - t0

    meta_path = joinpath(run_dir, "meta.toml")
    if ok && isfile(meta_path)
        res = read_benchmark_result(run_dir)
        checks = evaluate_contract(spec, res)
        return RunRecord(entry, :ok, wall_s, run_dir, log_path, res, checks, "")
    else
        if isempty(err_msg)
            err_msg = "Adapter exited without producing meta.toml (see $(log_path))"
        end
        fail_chk = CheckResult("adapter_execution", :invariant, :fail, 0.0, "clean exit", err_msg)
        return RunRecord(entry, :error, wall_s, run_dir, log_path, nothing, [fail_chk], err_msg)
    end
end

"""
    evaluate_suite(out_root::AbstractString; profile::Symbol = :smoke, cases=:all, solvers=:all, models=:all)

Discover existing `meta.toml` outputs under `out_root`, evaluate tier contracts and
same-equation parity pairs, and return `(; records, parity_checks)`.
"""
function evaluate_suite(
        out_root::AbstractString;
        profile::Symbol = :smoke,
        cases::Union{Symbol, AbstractVector{Symbol}} = :all,
        solvers::Union{Symbol, AbstractVector{Symbol}} = :all,
        models::Union{Symbol, AbstractVector{String}} = :all,
    )
    entries = _filter_entries(; cases = cases, solvers = solvers, models = models)
    records = RunRecord[]
    by_case = Dict{Symbol, Dict{Tuple{Symbol, String}, BenchmarkResult}}()

    for entry in entries
        run_dir = joinpath(out_root, string(entry.case_id), "$(entry.solver_short)_$(entry.model)")
        log_path = joinpath(run_dir, "run.log")
        meta_path = joinpath(run_dir, "meta.toml")
        if isfile(meta_path)
            res = read_benchmark_result(run_dir)
            spec = benchmark_spec(entry.case_id; profile = res.profile)
            checks = evaluate_contract(spec, res)
            wall_s = get(res.metrics, "wall_s", NaN)
            push!(records, RunRecord(entry, :ok, wall_s, run_dir, log_path, res, checks, ""))
            d = get!(by_case, entry.case_id, Dict{Tuple{Symbol, String}, BenchmarkResult}())
            d[(entry.solver_short, entry.model)] = res
        else
            push!(
                records,
                RunRecord(
                    entry, :missing, NaN, run_dir, log_path, nothing,
                    CheckResult[], "No output found in $(run_dir)",
                ),
            )
        end
    end

    parity_checks = Dict{Symbol, Vector{CheckResult}}()
    for (cid, res_map) in by_case
        spec = benchmark_spec(cid; profile = profile)
        pvec = CheckResult[]
        for (ka, kb) in PARITY_PAIRS
            if haskey(res_map, ka) && haskey(res_map, kb)
                append!(pvec, evaluate_parity(spec, res_map[ka], res_map[kb]))
            end
        end
        parity_checks[cid] = pvec
    end
    return (; records, parity_checks)
end

function _run_solver_batch(
        solver_short::Symbol,
        batch_entries::Vector{Tuple{BenchmarkEntry, AbstractBenchmarkSpec}},
        out_root::AbstractString;
        backend::Symbol = :cpu,
        threads::Integer = 4,
    )::Vector{RunRecord}
    adapter_file = ADAPTER_FILES[solver_short]
    batch_dir = joinpath(out_root, "_logs")
    mkpath(batch_dir)
    cfg_path = joinpath(batch_dir, "$(solver_short)_batch.toml")
    log_path = joinpath(batch_dir, "$(solver_short)_batch.log")

    runs_cfg = Vector{Dict{String, Any}}()
    run_dirs = String[]
    for (entry, spec) in batch_entries
        run_tag = "$(entry.solver_short)_$(entry.model)"
        run_dir = joinpath(out_root, string(entry.case_id), run_tag)
        mkpath(run_dir)
        # Clear stale meta.toml so failed batch items do not reuse old outputs
        meta_old = joinpath(run_dir, "meta.toml")
        isfile(meta_old) && rm(meta_old)
        push!(run_dirs, run_dir)
        push!(
            runs_cfg,
            Dict{String, Any}(
                "case_id" => String(entry.case_id),
                "profile" => String(spec.profile),
                "solver" => entry.solver,
                "solver_short" => String(entry.solver_short),
                "model" => entry.model,
                "tier" => String(entry.tier),
                "backend" => String(backend),
                "out_dir" => run_dir,
                "spec" => spec_to_dict(spec),
            ),
        )
    end
    open(cfg_path, "w") do io
        TOML.print(io, Dict{String, Any}("runs" => runs_cfg))
    end

    project_dir = _adapter_project(solver_short)
    adapter_path = joinpath(ADAPTERS_DIR, adapter_file)
    cmd = addenv(
        `$(Base.julia_cmd()) --threads=$(Int(threads)) --project=$project_dir $adapter_path $cfg_path`,
        "OMP_NUM_THREADS" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
    )

    t0 = time()
    ok = true
    err_msg = ""
    open(log_path, "w") do io
        println(io, "# Command: ", cmd)
        println(io, "# Started: ", Dates.now())
        flush(io)
        try
            run(pipeline(cmd; stdout = io, stderr = io))
        catch ex
            ok = false
            err_msg = sprint(showerror, ex)
            println(io, "\n# ERROR: ", err_msg)
        end
    end
    batch_wall_s = time() - t0

    records = RunRecord[]
    for ((entry, spec), run_dir) in zip(batch_entries, run_dirs)
        meta_path = joinpath(run_dir, "meta.toml")
        if isfile(meta_path)
            res = read_benchmark_result(run_dir)
            checks = evaluate_contract(spec, res)
            w_s = get(res.metrics, "wall_s", batch_wall_s)
            push!(records, RunRecord(entry, :ok, w_s, run_dir, log_path, res, checks, ""))
        else
            msg = isempty(err_msg) ? "Adapter batch item did not produce meta.toml (see $(log_path))" : err_msg
            fail_chk = CheckResult("adapter_execution", :invariant, :fail, 0.0, "clean exit", msg)
            push!(records, RunRecord(entry, :error, batch_wall_s, run_dir, log_path, nothing, [fail_chk], msg))
        end
    end
    return records
end

"""
    run_benchmark_suite(; cases=:all, solvers=:all, models=:all, profile=:smoke, backend=:cpu,
                          threads=4, out_root=..., fail_fast=false, batch_by_solver=true)

Execute selected cross-model benchmark adapters in isolated `julia` subprocesses
(project: `adapters/<solver_short>/` if present, else the solver repo; each must be
instantiated beforehand), evaluate contracts and parity pairs, and return `(; records, parity_checks, out_root)`.
"""
function run_benchmark_suite(;
        cases::Union{Symbol, AbstractVector{Symbol}} = :all,
        solvers::Union{Symbol, AbstractVector{Symbol}} = :all,
        models::Union{Symbol, AbstractVector{String}} = :all,
        profile::Symbol = :smoke,
        backend::Symbol = :cpu,
        threads::Integer = 4,
        out_root::AbstractString = joinpath(WORKSPACE_ROOT, "LingXiaoBenchmarks.jl", "results", string(profile)),
        fail_fast::Bool = false,
        batch_by_solver::Bool = true,
    )
    backend in (:cpu, :gpu) || throw(ArgumentError("backend must be :cpu or :gpu, got :$backend"))
    mkpath(out_root)
    entries = _filter_entries(; cases = cases, solvers = solvers, models = models)
    records = RunRecord[]
    by_case = Dict{Symbol, Dict{Tuple{Symbol, String}, BenchmarkResult}}()

    if batch_by_solver
        solver_order = Symbol[]
        grouped = Dict{Symbol, Vector{Tuple{BenchmarkEntry, AbstractBenchmarkSpec}}}()
        for entry in entries
            if !haskey(grouped, entry.solver_short)
                push!(solver_order, entry.solver_short)
                grouped[entry.solver_short] = Tuple{BenchmarkEntry, AbstractBenchmarkSpec}[]
            end
            push!(grouped[entry.solver_short], (entry, benchmark_spec(entry.case_id; profile = profile)))
        end
        for s_short in solver_order
            batch = grouped[s_short]
            @printf("[batch] %-18s (%d runs, %s)...\n", SOLVER_DIRS[s_short], length(batch), profile)
            flush(stdout)
            recs = _run_solver_batch(s_short, batch, out_root; backend = backend, threads = threads)
            for rec in recs
                push!(records, rec)
                n_fail = count(c -> c.status === :fail, rec.checks)
                n_pass = count(c -> c.status === :pass, rec.checks)
                @printf(
                    "  %-24s | %-20s -> %-5s in %6.2fs (pass=%d, fail=%d)\n",
                    rec.entry.case_id, rec.entry.model, rec.status, rec.wall_s, n_pass, n_fail,
                )
                if rec.result !== nothing
                    d = get!(by_case, rec.entry.case_id, Dict{Tuple{Symbol, String}, BenchmarkResult}())
                    d[(rec.entry.solver_short, rec.entry.model)] = rec.result
                end
            end
            flush(stdout)
        end
    else
        for (idx, entry) in enumerate(entries)
            spec = benchmark_spec(entry.case_id; profile = profile)
            @printf(
                "[%2d/%2d] %-24s | %-18s | %-20s (%s)...\n",
                idx, length(entries), entry.case_id, entry.solver, entry.model, profile,
            )
            flush(stdout)
            rec = _run_single_entry(entry, spec, out_root; backend = backend, threads = threads)
            push!(records, rec)
            n_fail = count(c -> c.status === :fail, rec.checks)
            n_pass = count(c -> c.status === :pass, rec.checks)
            @printf(
                "        -> %-5s in %6.2fs (pass=%d, fail=%d)\n",
                rec.status, rec.wall_s, n_pass, n_fail,
            )
            flush(stdout)
            if rec.result !== nothing
                d = get!(by_case, entry.case_id, Dict{Tuple{Symbol, String}, BenchmarkResult}())
                d[(entry.solver_short, entry.model)] = rec.result
            elseif fail_fast
                break
            end
        end
    end

    parity_checks = Dict{Symbol, Vector{CheckResult}}()
    for (cid, res_map) in by_case
        spec = benchmark_spec(cid; profile = profile)
        pvec = CheckResult[]
        for (ka, kb) in PARITY_PAIRS
            if haskey(res_map, ka) && haskey(res_map, kb)
                append!(pvec, evaluate_parity(spec, res_map[ka], res_map[kb]))
            end
        end
        parity_checks[cid] = pvec
    end

    return (; records, parity_checks, out_root = String(out_root))
end

"""
    import_legacy_magnetosphere_dir(dir_map::AbstractDict{Tuple{Symbol, String}, String}, out_root::AbstractString)

Import legacy `snapshot_*.bin` directories from `cross_comparison/` into the unified
`out_root/magnetosphere_2d/<solver>_<model>/` layout for regression evaluation.
"""
function import_legacy_magnetosphere_dir(
        snapshot_entries::AbstractVector{<:NamedTuple},
        out_root::AbstractString,
    )
    imported = String[]
    for item in snapshot_entries
        res = import_legacy_magnetosphere_snapshot(
            item.bin_path;
            solver = SOLVER_DIRS[item.solver_short],
            model = item.model,
            tier = item.tier,
            profile = get(item, :profile, :physics),
        )
        dest = joinpath(out_root, "magnetosphere_2d", "$(item.solver_short)_$(item.model)")
        write_benchmark_result(dest, res)
        push!(imported, dest)
    end
    return imported
end
