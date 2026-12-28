using Test
using LingXiaoBase
using LingXiaoTest
using LingXiaoBenchmarks
using TOML

# Root package names of the top-level `using`/`import` statements in `file`.
function toplevel_imports(file)
    pkgs = Set{String}()
    for ex in Meta.parseall(read(file, String)).args
        Meta.isexpr(ex, (:using, :import)) || continue
        for arg in ex.args
            path = Meta.isexpr(arg, (:(:), :as)) ? arg.args[1] : arg
            push!(pkgs, String(path.args[1]))
        end
    end
    return pkgs
end

@testset "LingXiaoBenchmarks.jl" begin
    @testset "Registry & Parity Pairs Integrity" begin
        @test !isempty(BENCHMARK_REGISTRY)
        for cid in ALL_CASES
            @test any(e -> e.case_id === cid, BENCHMARK_REGISTRY)
        end
        for cid in COUPLING_CASES
            @test any(e -> e.case_id === cid && e.solver_short === :coupling, BENCHMARK_REGISTRY)
        end
        for e in BENCHMARK_REGISTRY
            @test isdir(joinpath(LingXiaoBenchmarks.WORKSPACE_ROOT, e.solver))
            @test isfile(joinpath(LingXiaoBenchmarks.ADAPTERS_DIR, e.adapter))
            @test e.tier in (
                :IdealMHDTier, :HallMHDTier, :AnisoMHDTier,
                :MultiFluid5MTier, :MultiFluid6MTier, :MultiFluid10MTier,
                :HybridKineticTier, :FullKineticTier, :CoupledTier,
            )
        end
        for (ka, kb) in PARITY_PAIRS
            @test haskey(LingXiaoBenchmarks.SOLVER_DIRS, ka[1])
            @test haskey(LingXiaoBenchmarks.SOLVER_DIRS, kb[1])
        end
    end

    @testset "Adapter imports resolve in their project: $solver" for (solver, file) in LingXiaoBenchmarks.ADAPTER_FILES
        project = TOML.parsefile(joinpath(LingXiaoBenchmarks._adapter_project(solver), "Project.toml"))
        available = union(keys(project["deps"]), (get(project, "name", ""),), readdir(Sys.STDLIB))
        imports = toplevel_imports(joinpath(LingXiaoBenchmarks.ADAPTERS_DIR, file))
        @test !isempty(imports)
        @test isempty(setdiff(imports, available))
    end

    @testset "Unknown backend is rejected" begin
        mktempdir() do tmp
            @test_throws ArgumentError run_benchmark_suite(; cases = Symbol[], backend = :cuda, out_root = tmp)
        end
    end

    @testset "Evaluate Suite, Report Generation & Legacy Import" begin
        mktempdir() do tmp
            # Write two synthetic runs for alfven_mhd_1d (Fluid Ideal + LBM Vectorial MHD)
            t = collect(range(0.0, 20.0; length = 101))
            spec = benchmark_spec(:alfven_mhd_1d; profile = :smoke)
            r_fluid = BenchmarkResult(;
                case_id = :alfven_mhd_1d,
                profile = :smoke,
                solver = "LingXiaoFluid.jl",
                model = "mhd_ideal",
                tier = :IdealMHDTier,
                timeseries = Dict(
                    "t" => t,
                    "B_k1_re" => 0.05 .* cos.(0.1 .* t),
                    "B_k1_im" => 0.05 .* sin.(0.1 .* t),
                    "total_energy" => fill(1.0, length(t)),
                ),
                metrics = Dict("wall_s" => 0.12),
            )
            r_lbm = BenchmarkResult(;
                case_id = :alfven_mhd_1d,
                profile = :smoke,
                solver = "LingXiaoLBM.jl",
                model = "vectorial_mhd",
                tier = :IdealMHDTier,
                timeseries = Dict(
                    "t" => t,
                    "B_k1_re" => 0.05 .* cos.(0.1005 .* t),
                    "B_k1_im" => 0.05 .* sin.(0.1005 .* t),
                    "total_energy" => fill(1.0, length(t)),
                ),
                metrics = Dict("wall_s" => 0.08),
            )
            write_benchmark_result(joinpath(tmp, "alfven_mhd_1d", "fluid_mhd_ideal"), r_fluid)
            write_benchmark_result(joinpath(tmp, "alfven_mhd_1d", "lbm_vectorial_mhd"), r_lbm)

            suite = evaluate_suite(
                tmp;
                profile = :smoke,
                cases = [:alfven_mhd_1d],
                solvers = [:fluid, :lbm],
                models = ["mhd_ideal", "vectorial_mhd"],
            )
            @test length(suite.records) == 2
            @test all(r -> r.status === :ok, suite.records)
            @test !isempty(suite.parity_checks[:alfven_mhd_1d])
            @test all(c -> c.status === :pass, suite.parity_checks[:alfven_mhd_1d])

            rep = generate_report(suite, tmp)
            @test isfile(rep.markdown)
            @test isfile(rep.csv)
            @test isfile(rep.json)
            @test occursin("PASS", read(rep.markdown, String))

            # Synthetic legacy snapshot import into unified layout
            snap = joinpath(tmp, "snapshot_mhd_ideal.bin")
            nx, ny = 10, 8
            open(snap, "w") do io
                write(io, Float64(nx), Float64(ny), -35.6, 43.6, -31.6, 31.6, 3.2, 5.6)
                write(io, fill(1.5, nx, ny)) # ni
                write(io, fill(1.5, nx, ny)) # ne
                write(io, zeros(nx, ny))     # rhoq
                write(io, zeros(nx, ny))     # epar
                write(io, zeros(nx, ny))     # bx
                write(io, fill(-1.0, nx, ny))# by
                write(io, zeros(nx, ny))     # bz
                write(io, zeros(nx, ny))     # ex
                write(io, zeros(nx, ny))     # ey
                write(io, fill(3.5, nx, ny)) # ez
            end
            imported = import_legacy_magnetosphere_dir(
                [(solver_short = :fluid, model = "mhd_ideal", tier = :IdealMHDTier, bin_path = snap)],
                tmp,
            )
            @test length(imported) == 1
            @test isfile(joinpath(imported[1], "meta.toml"))
        end

        # Coupled parity test on alfven_mhd_1d
        mktempdir() do tmp2
            t = collect(range(0.0, 20.0; length = 101))
            r_fl = BenchmarkResult(;
                case_id = :alfven_mhd_1d, profile = :smoke,
                solver = "LingXiaoFluid.jl", model = "mhd_ideal", tier = :IdealMHDTier,
                timeseries = Dict("t" => t, "B_k1_re" => 0.05 .* cos.(0.1 .* t), "B_k1_im" => 0.05 .* sin.(0.1 .* t), "total_energy" => fill(1.0, length(t))),
            )
            r_cp = BenchmarkResult(;
                case_id = :alfven_mhd_1d, profile = :smoke,
                solver = "LingXiaoCoupling.jl", model = "mhd_hybrid_pic", tier = :CoupledTier,
                timeseries = Dict("t" => t, "B_k1_re" => 0.05 .* cos.(0.102 .* t), "B_k1_im" => 0.05 .* sin.(0.102 .* t), "total_energy" => fill(1.0, length(t))),
            )
            write_benchmark_result(joinpath(tmp2, "alfven_mhd_1d", "fluid_mhd_ideal"), r_fl)
            write_benchmark_result(joinpath(tmp2, "alfven_mhd_1d", "coupling_mhd_hybrid_pic"), r_cp)
            s2 = evaluate_suite(tmp2; profile = :smoke, cases = [:alfven_mhd_1d], solvers = [:fluid, :coupling], models = ["mhd_ideal", "mhd_hybrid_pic"])
            @test length(s2.records) == 2
            @test !isempty(s2.parity_checks[:alfven_mhd_1d])
            @test all(c -> c.status === :pass, s2.parity_checks[:alfven_mhd_1d])
        end
    end
end
