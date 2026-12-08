# ==============================================================================
# Pure-Julia Report Generators (Markdown Scorecard, CSV Summary, JSON)
# ==============================================================================

function _record_grade(rec::RunRecord)::String
    rec.status === :missing && return "NA"
    rec.status === :error && return "ERR"
    isempty(rec.checks) && return "OK"
    n_fail = count(c -> c.status === :fail, rec.checks)
    n_warn = count(c -> c.status === :warn, rec.checks)
    n_fail > 0 && return "FAIL($n_fail)"
    n_warn > 0 && return "WARN($n_warn)"
    return "PASS"
end

function _json_escape(s::AbstractString)::String
    buf = IOBuffer()
    print(buf, '"')
    for c in s
        if c == '"'
            print(buf, "\\\"")
        elseif c == '\\'
            print(buf, "\\\\")
        elseif c == '\n'
            print(buf, "\\n")
        elseif c == '\r'
            print(buf, "\\r")
        elseif c == '\t'
            print(buf, "\\t")
        else
            print(buf, c)
        end
    end
    print(buf, '"')
    return String(take!(buf))
end

function _write_json_value(io::IO, v, indent::Int = 0)
    if v === nothing
        print(io, "null")
    elseif v isa Bool
        print(io, v ? "true" : "false")
    elseif v isa Integer
        print(io, v)
    elseif v isa AbstractFloat
        if isfinite(v)
            print(io, Float64(v))
        else
            print(io, "null")
        end
    elseif v isa Symbol || v isa AbstractString
        print(io, _json_escape(string(v)))
    elseif v isa AbstractVector
        print(io, "[")
        for (i, item) in enumerate(v)
            i > 1 && print(io, ", ")
            _write_json_value(io, item, indent)
        end
        print(io, "]")
    elseif v isa AbstractDict
        pad = "  " ^ indent
        pad_in = "  " ^ (indent + 1)
        println(io, "{")
        ks = sort!(collect(keys(v)); by = string)
        for (i, k) in enumerate(ks)
            print(io, pad_in, _json_escape(string(k)), ": ")
            _write_json_value(io, v[k], indent + 1)
            println(io, i < length(ks) ? "," : "")
        end
        print(io, pad, "}")
    else
        print(io, _json_escape(string(v)))
    end
end

"""
    generate_report(suite, out_dir::AbstractString = suite.out_root;
                    formats = (:markdown, :csv, :json)) -> NamedTuple

Generate `report.md`, `summary.csv`, and `scorecard.json` from a `run_benchmark_suite`
or `evaluate_suite` result.
"""
function generate_report(
        suite,
        out_dir::AbstractString = hasproperty(suite, :out_root) ? suite.out_root : ".";
        formats::Tuple = (:markdown, :csv, :json),
    )
    mkpath(out_dir)
    records = suite.records
    parity_checks = suite.parity_checks

    md_path = joinpath(out_dir, "report.md")
    csv_path = joinpath(out_dir, "summary.csv")
    json_path = joinpath(out_dir, "scorecard.json")

    if :markdown in formats
        open(md_path, "w") do io
            println(io, "# LingXiaoPlasma Cross-Model Benchmark Scorecard\n")
            println(io, "- Generated: ", Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))
            n_tot = length(records)
            n_pass = count(r -> _record_grade(r) == "PASS", records)
            n_fail = count(r -> startswith(_record_grade(r), "FAIL") || _record_grade(r) == "ERR", records)
            n_miss = count(r -> r.status === :missing, records)
            @printf(io, "- Runs: %d total | %d PASS | %d FAIL/ERR | %d missing\n\n", n_tot, n_pass, n_fail, n_miss)

            # Executive Case x Model Matrix
            models = unique([(r.entry.solver_short, r.entry.model) for r in records])
            cases = unique([r.entry.case_id for r in records])
            println(io, "## Executive Matrix (`Case × Model`)\n")
            print(io, "| Case |")
            for (s, m) in models
                print(io, " `", s, ":", m, "` |")
            end
            println(io)
            print(io, "|:---|")
            for _ in models
                print(io, ":---:|")
            end
            println(io)

            rec_map = Dict((r.entry.case_id, r.entry.solver_short, r.entry.model) => r for r in records)
            for cid in cases
                print(io, "| `", cid, "` |")
                for (s, m) in models
                    r = get(rec_map, (cid, s, m), nothing)
                    cell = r === nothing ? "—" : _record_grade(r)
                    print(io, " ", cell, " |")
                end
                println(io)
            end
            println(io)

            # Per-Case Detail Tables
            for cid in cases
                println(io, "## Case: `", cid, "`\n")
                case_recs = filter(r -> r.entry.case_id === cid, records)
                println(io, "| Solver | Model | Tier | Status | Wall (s) | Key Checks |")
                println(io, "|:---|:---|:---|:---:|---:|:---|")
                for r in case_recs
                    chk_summary = if r.status === :error
                        r.error_msg
                    elseif r.status === :missing
                        "not run"
                    else
                        join(["$(c.name)=$(uppercase(String(c.status)))($(c.message))" for c in r.checks], "; ")
                    end
                    w_str = isfinite(r.wall_s) ? @sprintf("%.2f", r.wall_s) : "—"
                    println(
                        io, "| ", r.entry.solver, " | `", r.entry.model, "` | `", r.entry.tier,
                        "` | ", _record_grade(r), " | ", w_str, " | ", chk_summary, " |",
                    )
                end
                println(io)

                pchecks = get(parity_checks, cid, CheckResult[])
                if !isempty(pchecks)
                    println(io, "### Same-Equation Parity (`", cid, "`)\n")
                    println(io, "| Check | Status | Details |")
                    println(io, "|:---|:---:|:---|")
                    for c in pchecks
                        println(io, "| ", c.name, " | ", uppercase(String(c.status)), " | ", c.message, " |")
                    end
                    println(io)
                end
            end
        end
    end

    if :csv in formats
        open(csv_path, "w") do io
            println(io, "case_id,solver,model,tier,status,grade,wall_s,n_pass,n_warn,n_fail,metrics")
            for r in records
                n_p = count(c -> c.status === :pass, r.checks)
                n_w = count(c -> c.status === :warn, r.checks)
                n_f = count(c -> c.status === :fail, r.checks)
                m_str = r.result === nothing ? "" : join(["$(k)=$(v)" for (k, v) in sort!(collect(r.result.metrics); by = first)], ";")
                w_str = isfinite(r.wall_s) ? @sprintf("%.4f", r.wall_s) : ""
                println(
                    io,
                    join(
                        [
                            string(r.entry.case_id),
                            r.entry.solver,
                            r.entry.model,
                            string(r.entry.tier),
                            string(r.status),
                            _record_grade(r),
                            w_str,
                            string(n_p),
                            string(n_w),
                            string(n_f),
                            "\"$(replace(m_str, '"' => '\''))\"",
                        ],
                        ",",
                    ),
                )
            end
        end
    end

    if :json in formats
        payload = Dict{String, Any}(
            "generated_at" => Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS"),
            "runs" => [
                Dict{String, Any}(
                    "case_id" => r.entry.case_id,
                    "solver" => r.entry.solver,
                    "model" => r.entry.model,
                    "tier" => r.entry.tier,
                    "status" => r.status,
                    "grade" => _record_grade(r),
                    "wall_s" => r.wall_s,
                    "metrics" => r.result === nothing ? Dict{String, Any}() : r.result.metrics,
                    "checks" => [
                        Dict{String, Any}(
                            "name" => c.name,
                            "category" => c.category,
                            "status" => c.status,
                            "measured" => c.measured,
                            "expected" => c.expected,
                            "message" => c.message,
                        ) for c in r.checks
                    ],
                ) for r in records
            ],
            "parity" => Dict{String, Any}(
                string(cid) => [
                    Dict{String, Any}(
                        "name" => c.name,
                        "status" => c.status,
                        "measured" => c.measured,
                        "expected" => c.expected,
                        "message" => c.message,
                    ) for c in pvec
                ] for (cid, pvec) in parity_checks
            ),
        )
        open(json_path, "w") do io
            _write_json_value(io, payload)
            println(io)
        end
    end

    return (
        markdown = :markdown in formats ? md_path : nothing,
        csv = :csv in formats ? csv_path : nothing,
        json = :json in formats ? json_path : nothing,
    )
end
