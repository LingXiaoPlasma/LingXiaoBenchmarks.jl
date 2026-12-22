# ==============================================================================
# LingXiaoFluid.jl Adapter for LingXiaoBenchmarks.jl
# Supports: mhd_ideal, mhd_hall_pe, multiion_pe, five_moment, six_moment, ten_moment
# ==============================================================================

using AMReX
using LingXiaoBase
using LingXiaoFluid
using MagnetostaticsCore: LineDipole2D
using StaticArrays
using TOML

function _extract_1d(solver::FluidSolver, comp::Int)
    grid = solver.grid
    dlo = grid.domain_lo[1]
    dhi = grid.domain_hi[1]
    nx = dhi[1] - dlo[1] + 1
    j0 = dlo[2]
    k0 = dlo[3]
    plo = AMReX.prob_lo(grid, 0)
    dx = AMReX.cell_size(grid, 0)
    xr = [plo[1] + (dlo[1] + i - 0.5) * dx[1] for i in 1:nx]
    vec = zeros(Float64, nx)
    AMReX.each_fab(solver.state_new[1]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        (j0 in ry && k0 in rz) || return
        @inbounds for i in rx
            vec[i - dlo[1] + 1] = Float64(arr[i, j0, k0, comp])
        end
    end
    return xr, vec
end

function _extract_2d(solver::FluidSolver, comp::Int)
    grid = solver.grid
    dlo = grid.domain_lo[1]
    dhi = grid.domain_hi[1]
    nx = dhi[1] - dlo[1] + 1
    ny = dhi[2] - dlo[2] + 1
    k0 = dlo[3]
    plo = AMReX.prob_lo(grid, 0)
    dx = AMReX.cell_size(grid, 0)
    xr = [plo[1] + (dlo[1] + i - 0.5) * dx[1] for i in 1:nx]
    yr = [plo[2] + (dlo[2] + j - 0.5) * dx[2] for j in 1:ny]
    mat = zeros(Float64, nx, ny)
    AMReX.each_fab(solver.state_new[1]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k0 in rz || return
        @inbounds for j in ry, i in rx
            mat[i - dlo[1] + 1, j - dlo[2] + 1] = Float64(arr[i, j, k0, comp])
        end
    end
    return xr, yr, mat
end

function _fourier_k1(xr::Vector{Float64}, vals::Vector{Float64}, k::Float64)
    n = length(xr)
    re = 0.0
    imv = 0.0
    @inbounds for i in 1:n
        re += vals[i] * cos(k * xr[i])
        imv += vals[i] * sin(k * xr[i])
    end
    return (2.0 / n) * re, (2.0 / n) * imv
end

function _eq_from_model(model::String, spec::AbstractBenchmarkSpec)
    if model == "mhd_ideal"
        return MhdHypEq, false
    elseif model == "mhd_hall_pe"
        return MhdHypPeEq, true
    elseif model == "multiion_pe"
        return MultiIonPeEq, true
    elseif model == "five_moment"
        return FiveMomentEq{2}, true
    elseif model == "six_moment"
        return SixMomentEq{2}, true
    elseif model == "ten_moment"
        return TenMomentEq{2}, true
    else
        throw(ArgumentError("Unsupported Fluid model: $model"))
    end
end

function _make_1d_wave_solver(spec, model::String, nx::Int, Lx::Float64)
    dx = Lx / nx
    gcfg = GridConfig(
        n_cells = (nx, 1, 1),
        prob_lo = (0.0, -0.5 * dx, -0.5 * dx),
        prob_hi = (Lx, 0.5 * dx, 0.5 * dx),
        is_periodic = (true, true, true),
        n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig()
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, use_hall = _eq_from_model(model, spec)
    cfl = Eq <: AbstractMomentMaxwellEq ? 0.35 : (use_hall ? 0.25 : 0.4)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true, cfl = cfl, use_fofc = true,
    )

    if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = false)
        return FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg), Eq, sc
    elseif Eq === MhdHypPeEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0)
        return FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg), Eq, sc
    elseif Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(
            Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2,
        )
        return FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg), Eq, sc
    elseif Eq === TenMomentEq{2}
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, k0 = (1.0, 5.0),
        )
        return FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg), Eq, sc
    else
        throw(ArgumentError("Model $model not supported for 1D wave"))
    end
end

function _run_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 48 : 96
    Lx = 2π / spec.k_di
    k = spec.k_di
    s = Float64(spec.handedness)
    solver, Eq, sc = _make_1d_wave_solver(spec, model, nx, Lx)

    # Exact linear wave eigenmode frequency for initial velocity polarization
    w_pol = (Eq === MhdHypEq) ? k : 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s)
    u_fac = -k / w_pol
    pi0 = 0.5 * spec.beta_i
    pe0 = 0.5 * spec.beta_e
    ptot0 = pi0 + pe0
    rho_e = sc.m_e

    init_state!(
        solver, (x, y, z) -> begin
            by = spec.amp * cos(k * x)
            bz = -s * spec.amp * sin(k * x)
            uy = u_fac * by
            uz = u_fac * bz
            if Eq === MhdHypEq
                return SVector{9, Float64}(1.0, 0.0, uy, uz, 1.0, by, bz, 0.0, ptot0)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(1.0, 0.0, uy, uz, 1.0, by, bz, 0.0, pe0, pi0)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    1.0, 0.0, uy, uz, pi0,
                    rho_e, 0.0, uy, uz, pe0,
                    1.0, by, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else # TenMomentEq{2}
                return SVector{28, Float64}(
                    1.0, 0.0, uy, uz, pi0, 0.0, 0.0, pi0, 0.0, pi0,
                    rho_e, 0.0, uy, uz, pe0, 0.0, 0.0, pe0, 0.0, pe0,
                    1.0, by, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )
    if Eq <: AbstractMomentMaxwellEq
        correct_electron_fluid!(solver; correct_efield = true)
    end

    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]

    function _rec!()
        xr, byv = _extract_1d(solver, iBy(Eq))
        re, imv = _fourier_k1(xr, byv, k)
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, tots.total_energy)
    end

    _rec!()
    diag_dt = spec.t_end_wci / 60.0
    next_t = diag_dt
    max_steps = 40000
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < max_steps
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    xr, ni_v = _extract_1d(solver, Eq <: AbstractSingleFluidMhd ? iRho(Eq) : iFluidRho(Eq, 1))
    _, by_v = _extract_1d(solver, iBy(Eq))
    _, bz_v = _extract_1d(solver, iBz(Eq))
    wall_s = time() - t_wall0

    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx, "dx_di" => Lx / nx, "n_steps" => solver.step,
            "t_final_wci" => solver.time, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni_v, "by" => by_v, "bz" => bz_v),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_iaw_1d(spec::IawLandauSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 48 : 96
    Lx = 2π / spec.k_di
    k = spec.k_di
    dx = Lx / nx
    gcfg = GridConfig(
        n_cells = (nx, 1, 1), prob_lo = (0.0, -0.5 * dx, -0.5 * dx), prob_hi = (Lx, 0.5 * dx, 0.5 * dx),
        is_periodic = (true, true, true), n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, _ = _eq_from_model(model, spec)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true, cfl = Eq <: AbstractMomentMaxwellEq ? 0.35 : 0.4, use_fofc = true,
    )
    Ti0 = 0.5 * spec.beta_i
    Te0 = spec.Te_over_Ti * Ti0
    rho_e = sc.m_e

    solver = if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = 5.0 / 3.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    elseif Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(
            Eq; gamma = 5.0 / 3.0, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2,
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    else # TenMomentEq{2}
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, k0 = (k, k),
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    end

    init_state!(
        solver, (x, y, z) -> begin
            n_loc = 1.0 + spec.amp * cos(k * x)
            p_scale = n_loc^(5.0 / 3.0)
            pi_loc = p_scale * Ti0
            pe_loc = p_scale * Te0
            if Eq === MhdHypEq
                return SVector{9, Float64}(n_loc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pi_loc + pe_loc)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    n_loc, 0.0, 0.0, 0.0, pi_loc,
                    n_loc * rho_e, 0.0, 0.0, 0.0, pe_loc,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    n_loc, 0.0, 0.0, 0.0, pi_loc, 0.0, 0.0, pi_loc, 0.0, pi_loc,
                    n_loc * rho_e, 0.0, 0.0, 0.0, pe_loc, 0.0, 0.0, pe_loc, 0.0, pe_loc,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )

    t_arr = Float64[]
    step_arr = Float64[]
    nre_arr = Float64[]
    etot_arr = Float64[]

    function _rec!()
        xr, nv = _extract_1d(solver, Eq === MhdHypEq ? iRho(Eq) : iFluidRho(Eq, 1))
        re, _ = _fourier_k1(xr, nv .- 1.0, k)
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(nre_arr, re)
        push!(etot_arr, tots.total_energy)
    end

    _rec!()
    diag_dt = spec.t_end_wci / 80.0
    next_t = diag_dt
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 40000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    xr, nv = _extract_1d(solver, Eq === MhdHypEq ? iRho(Eq) : iFluidRho(Eq, 1))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :iaw_landau_1d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx, "dx_di" => Lx / nx, "n_steps" => solver.step,
            "t_final_wci" => solver.time, "wall_s" => wall_s, "electron_gamma" => 5.0 / 3.0,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => nv),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "n_k1_re" => nre_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_pcai_1d(spec::PcaiSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 32 : 64
    Lx = 2π / spec.k_di
    k = spec.k_di
    dx = Lx / nx
    gcfg = GridConfig(
        n_cells = (nx, 1, 1), prob_lo = (0.0, -0.5 * dx, -0.5 * dx), prob_hi = (Lx, 0.5 * dx, 0.5 * dx),
        is_periodic = (true, true, true), n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, _ = _eq_from_model(model, spec)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true, cfl = Eq <: AbstractMomentMaxwellEq ? 0.35 : 0.4, use_fofc = true,
    )
    ppar_i = 0.5 * spec.beta_par_i
    pperp_i = spec.anisotropy * ppar_i
    piso_i = (ppar_i + 2.0 * pperp_i) / 3.0
    pe0 = 0.5 * spec.beta_e
    rho_e = sc.m_e

    solver = if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = 5.0 / 3.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    elseif Eq === SixMomentEq{2}
        phys = SixMomentPhysics(
            Eq; gamma = 5.0 / 3.0, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2,
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    else
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, k0 = (1.0, 5.0),
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = BCConfig())
    end

    init_state!(
        solver, (x, y, z) -> begin
            by = spec.amp * cos(k * x)
            bz = -spec.amp * sin(k * x)
            if Eq === MhdHypEq
                return SVector{9, Float64}(1.0, 0.0, 0.0, 0.0, 1.0, by, bz, 0.0, piso_i + pe0)
            elseif Eq === SixMomentEq{2}
                return SVector{20, Float64}(
                    1.0, 0.0, 0.0, 0.0, ppar_i, piso_i,
                    rho_e, 0.0, 0.0, 0.0, pe0, pe0,
                    1.0, by, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    1.0, 0.0, 0.0, 0.0, ppar_i, 0.0, 0.0, pperp_i, 0.0, pperp_i,
                    rho_e, 0.0, 0.0, 0.0, pe0, 0.0, 0.0, pe0, 0.0, pe0,
                    1.0, by, bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )
    if Eq <: AbstractMomentMaxwellEq
        correct_electron_fluid!(solver; correct_efield = true)
    end

    t_arr = Float64[]
    step_arr = Float64[]
    wb_arr = Float64[]
    anis_arr = Float64[]
    etot_arr = Float64[]

    function _rec!()
        _, byv = _extract_1d(solver, iBy(Eq))
        _, bzv = _extract_1d(solver, iBz(Eq))
        wb = 0.5 * sum(byv .^ 2 .+ bzv .^ 2) / length(byv)
        anis = if Eq === SixMomentEq{2}
            _, ppv = _extract_1d(solver, iFluidPpar(Eq, 1))
            _, piv = _extract_1d(solver, iFluidP(Eq, 1))
            mean_pp = sum(ppv) / length(ppv)
            mean_pperp = sum(0.5 .* (3.0 .* piv .- ppv)) / length(ppv)
            mean_pperp / max(mean_pp, 1.0e-12)
        elseif Eq === TenMomentEq{2}
            _, pxx = _extract_1d(solver, iFluidPxx(Eq, 1))
            _, pyy = _extract_1d(solver, iFluidPyy(Eq, 1))
            _, pzz = _extract_1d(solver, iFluidPzz(Eq, 1))
            (0.5 * sum(pyy .+ pzz) / length(pxx)) / max(sum(pxx) / length(pxx), 1.0e-12)
        else
            1.0
        end
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(wb_arr, wb)
        push!(anis_arr, anis)
        push!(etot_arr, tots.total_energy)
    end

    _rec!()
    diag_dt = spec.t_end_wci / 60.0
    next_t = diag_dt
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 40000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    xr, ni_v = _extract_1d(solver, Eq === MhdHypEq ? iRho(Eq) : iFluidRho(Eq, 1))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :pcai_1d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni_v),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "W_Bperp" => wb_arr, "Tperp_Tpar" => anis_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_brio_wu_1d(spec::BrioWuShockSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 160 : 400
    L = spec.L_di
    dx = L / nx
    gcfg = GridConfig(
        n_cells = (nx, 1, 1), prob_lo = (0.0, -0.5 * dx, -0.5 * dx), prob_hi = (L, 0.5 * dx, 0.5 * dx),
        is_periodic = (false, true, true), n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig(xlo = BC_FLOAT, xhi = BC_FLOAT)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, _ = _eq_from_model(model, spec)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true, cfl = Eq <: AbstractMomentMaxwellEq ? 0.30 : 0.4, use_fofc = true,
    )

    solver = if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === MhdHypPeEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(
            Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2,
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    else
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, k0 = (1.0, 5.0),
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    end

    x0 = spec.x0_frac * L
    rho_e_fac = sc.m_e
    init_state!(
        solver, (x, y, z) -> begin
            left = x < x0
            rho = left ? spec.rho_L : spec.rho_R
            p = left ? spec.p_L : spec.p_R
            by = left ? spec.By_L : spec.By_R
            pe = spec.Te_frac * p
            pi = p - pe
            if Eq === MhdHypEq
                return SVector{9, Float64}(rho, 0.0, 0.0, 0.0, spec.Bx, by, 0.0, 0.0, p)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(rho, 0.0, 0.0, 0.0, spec.Bx, by, 0.0, 0.0, pe, pi)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    rho, 0.0, 0.0, 0.0, pi,
                    rho * rho_e_fac, 0.0, 0.0, 0.0, pe,
                    spec.Bx, by, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    rho, 0.0, 0.0, 0.0, pi, 0.0, 0.0, pi, 0.0, pi,
                    rho * rho_e_fac, 0.0, 0.0, 0.0, pe, 0.0, 0.0, pe, 0.0, pe,
                    spec.Bx, by, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )
    t_end = spec.t_end_frac * L
    while solver.time < t_end - 1.0e-12 && solver.step < 40000
        dt = min(solver.dt, t_end - solver.time)
        step!(solver; dt = dt)
    end

    xr, ni = _extract_1d(solver, Eq <: AbstractSingleFluidMhd ? iRho(Eq) : iFluidRho(Eq, 1))
    _, mx = _extract_1d(solver, Eq <: AbstractSingleFluidMhd ? iRhoUx(Eq) : iFluidMx(Eq, 1))
    _, by = _extract_1d(solver, iBy(Eq))
    p = if Eq === MhdHypEq
        _extract_1d(solver, iP(Eq))[2]
    elseif Eq === MhdHypPeEq
        _extract_1d(solver, iP(Eq))[2] .+ _extract_1d(solver, iPe(Eq))[2]
    elseif Eq === FiveMomentEq{2}
        _extract_1d(solver, iFluidP(Eq, 1))[2] .+ _extract_1d(solver, iFluidP(Eq, 2))[2]
    else
        pxxi = _extract_1d(solver, iFluidPxx(Eq, 1))[2]
        pyyi = _extract_1d(solver, iFluidPyy(Eq, 1))[2]
        pzzi = _extract_1d(solver, iFluidPzz(Eq, 1))[2]
        pxxe = _extract_1d(solver, iFluidPxx(Eq, 2))[2]
        pyye = _extract_1d(solver, iFluidPyy(Eq, 2))[2]
        pzze = _extract_1d(solver, iFluidPzz(Eq, 2))[2]
        (pxxi .+ pyyi .+ pzzi .+ pxxe .+ pyye .+ pzze) ./ 3.0
    end
    ux = mx ./ max.(ni, 1.0e-12)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :brio_wu_1d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_di" => dx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "ux" => ux, "by" => by, "p" => p),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _gem_reconnected_flux(bx::Matrix{Float64}, xr::Vector{Float64}, yr::Vector{Float64})
    # Central line integral of Bx along y=0..Ly/2 at x=0 and x=Lx/2 (or max-min of psi at y=0)
    dx = xr[2] - xr[1]
    dy = yr[2] - yr[1]
    j_mid = argmin(abs.(yr))
    # Integrate Bx from bottom wall to y=0 at every x: psi(x, 0) = sum_{j<=j_mid} Bx(x, j)*dy
    nx = length(xr)
    psi_mid = zeros(Float64, nx)
    @inbounds for i in 1:nx
        s = 0.0
        for j in 1:j_mid
            s += bx[i, j] * dy
        end
        psi_mid[i] = s
    end
    return maximum(psi_mid) - minimum(psi_mid)
end

function _run_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 64 : 128
    ny = spec.profile === :smoke ? 32 : 64
    dx = spec.Lx_di / nx
    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (-0.5 * spec.Lx_di, -0.5 * spec.Ly_di, -0.5 * dx),
        prob_hi = (0.5 * spec.Lx_di, 0.5 * spec.Ly_di, 0.5 * dx),
        is_periodic = (true, false, true),
        n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig(ylo = BC_REFLECT, yhi = BC_REFLECT)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, _ = _eq_from_model(model, spec)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true, cfl = Eq <: AbstractMomentMaxwellEq ? 0.30 : 0.35, use_fofc = true,
    )

    solver = if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === MhdHypPeEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(
            Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2,
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    else
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, k0 = (1.0, 5.0),
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    end

    rho_e_fac = sc.m_e
    init_state!(
        solver, (x, y, z) -> begin
            eq = harris_sheet_equilibrium(x, y, spec)
            uzi = (spec.Ti_over_Te / (1.0 + spec.Ti_over_Te)) * eq.Jz / eq.n
            uze = -(1.0 / (1.0 + spec.Ti_over_Te)) * eq.Jz / eq.n
            if Eq === MhdHypEq
                return SVector{9, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, 0.0, 0.0, eq.pi + eq.pe)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, 0.0, 0.0, eq.pe, eq.pi)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    eq.n, 0.0, 0.0, uzi, eq.pi,
                    eq.n * rho_e_fac, 0.0, 0.0, uze, eq.pe,
                    eq.Bx, eq.By, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    eq.n, 0.0, 0.0, uzi, eq.pi, 0.0, 0.0, eq.pi, 0.0, eq.pi,
                    eq.n * rho_e_fac, 0.0, 0.0, uze, eq.pe, 0.0, 0.0, eq.pe, 0.0, eq.pe,
                    eq.Bx, eq.By, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )

    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!()
        xr, yr, bx = _extract_2d(solver, iBx(Eq))
        psi = _gem_reconnected_flux(bx, xr, yr)
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, tots.total_energy)
    end

    _rec!()
    diag_dt = spec.t_end_wci / 25.0
    next_t = diag_dt
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 30000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    xr, yr, ni = _extract_2d(solver, Eq <: AbstractSingleFluidMhd ? iRho(Eq) : iFluidRho(Eq, 1))
    _, _, bx = _extract_2d(solver, iBx(Eq))
    _, _, by = _extract_2d(solver, iBy(Eq))
    _, _, bz = _extract_2d(solver, iBz(Eq))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 64 : 128
    ny = spec.profile === :smoke ? 32 : 64
    dx = spec.Lx_di / nx
    Eq, _ = _eq_from_model(model, spec)
    is_moment = Eq <: AbstractMomentMaxwellEq
    is_hall = (Eq === MhdHypPeEq)
    use_wenoz5 = is_moment || is_hall
    limiter = use_wenoz5 ? LIMITER_WENOZ5 : LIMITER_MC3
    flux = is_hall ? FLUX_HLLD : FLUX_LINDE
    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (-0.5 * spec.Lx_di, -0.5 * spec.Ly_di, -0.5 * dx),
        prob_hi = (0.5 * spec.Lx_di, 0.5 * spec.Ly_di, 0.5 * dx),
        is_periodic = (true, false, true),
        n_ghost = use_wenoz5 ? 3 : 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig(ylo = BC_REFLECT, yhi = BC_REFLECT)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    he_dec = is_moment ? glm_hyp_e_decay((1.0, -spec.mi_me), (1.0, sc.m_e)) : 0.0
    scfg = SolverConfig(
        n_order = 2, flux = flux, limiter = limiter,
        n_stage = 2, is_half_step = true, cfl = is_moment ? 0.30 : 0.35, use_fofc = true,
    )

    solver = if Eq === MhdHypEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === MhdHypPeEq
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(
            Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, hyp_e_decay = he_dec, beta_point_impl = 0.5,
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    else
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, hyp_e_decay = he_dec, beta_point_impl = 0.5,
            k0 = (1.0, 5.0),
        )
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    end

    rho_e_fac = sc.m_e
    init_state!(
        solver, (x, y, z) -> begin
            eq = force_free_equilibrium(x, y, spec)
            uxe = -eq.Jx / eq.n
            uze = -eq.Jz / eq.n
            if Eq === MhdHypEq
                return SVector{9, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, eq.Bz, 0.0, eq.pi + eq.pe)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, eq.Bz, 0.0, eq.pe, eq.pi)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    eq.n, 0.0, 0.0, 0.0, eq.pi,
                    eq.n * rho_e_fac, uxe, 0.0, uze, eq.pe,
                    eq.Bx, eq.By, eq.Bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    eq.n, 0.0, 0.0, 0.0, eq.pi, 0.0, 0.0, eq.pi, 0.0, eq.pi,
                    eq.n * rho_e_fac, uxe, 0.0, uze, eq.pe, 0.0, 0.0, eq.pe, 0.0, eq.pe,
                    eq.Bx, eq.By, eq.Bz, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )

    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!()
        xr, yr, bx = _extract_2d(solver, iBx(Eq))
        psi = _gem_reconnected_flux(bx, xr, yr)
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, tots.total_energy)
    end

    _rec!()
    n_samples = spec.profile === :smoke ? 25.0 : 60.0
    diag_dt = spec.t_end_wci / n_samples
    next_t = diag_dt
    max_steps = spec.profile === :smoke ? 30000 : 200000
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < max_steps
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            while next_t <= solver.time + 1.0e-12
                next_t += diag_dt
            end
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    xr, yr, ni = _extract_2d(solver, Eq <: AbstractSingleFluidMhd ? iRho(Eq) : iFluidRho(Eq, 1))
    _, _, bx = _extract_2d(solver, iBx(Eq))
    _, _, by = _extract_2d(solver, iBy(Eq))
    _, _, bz = _extract_2d(solver, iBz(Eq))
    fields_out = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz)
    if Eq <: AbstractMomentMaxwellEq
        _, _, ez = _extract_2d(solver, iEz(Eq))
        fields_out["ez"] = ez
    end
    wall_s = time() - t_wall0
    params_out = Dict{String, Any}(
        "nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => solver.step,
        "t_final_wci" => solver.time, "wall_s" => wall_s,
        "flux" => string(scfg.flux), "limiter" => string(scfg.limiter),
    )
    if is_moment
        params_out["hyp_e_decay"] = he_dec
        params_out["beta_point_impl"] = 0.5
    end
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = params_out,
        coords = Dict("x" => xr, "y" => yr),
        fields = fields_out,
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

struct _FluidShieldedBC{NV, BF}
    u_base::SVector{NV, Float64}
    ibx::Int
    b0_field::BF
end
@inline function (bc::_FluidShieldedBC{NV, BF})(x::Float64, y::Float64, z::Float64, ::Float64)::SVector{NV, Float64} where {NV, BF}
    b0 = bc.b0_field(x, y, z)
    u = MVector{NV, Float64}(bc.u_base)
    @inbounds begin
        u[bc.ibx] -= Float64(b0[1])
        u[bc.ibx + 1] -= Float64(b0[2])
        u[bc.ibx + 2] -= Float64(b0[3])
    end
    return SVector{NV, Float64}(u)
end

function _run_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    dx = spec.profile === :smoke ? 2.0 : 0.8
    nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx)
    ny = round(Int, (2.0 * spec.y_half_di) / dx)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, use_hall = _eq_from_model(model, spec)
    b0_model = LineDipole2D(SVector(0.0, -spec.m_dip); r_min = 0.5 * spec.R_body_di, k = 1.0)
    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (spec.x_lo_di, -spec.y_half_di, -0.5 * dx),
        prob_hi = (spec.x_hi_di, spec.y_half_di, 0.5 * dx),
        is_periodic = (false, false, true),
        n_ghost = 2,
        use_body = true,
        body_center = (0.0, 0.0, 0.0),
        body_radius = spec.R_body_di,
        body_fix_b = !(Eq <: AbstractMomentMaxwellEq),
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig(xlo = BC_VARY, xhi = BC_FLOAT, ylo = BC_FLOAT, yhi = BC_FLOAT)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE,
        limiter = Eq <: AbstractMomentMaxwellEq ? LIMITER_MC : LIMITER_MC3,
        n_stage = 2, is_half_step = true,
        cfl = Eq <: AbstractMomentMaxwellEq ? 0.35 : (use_hall ? 0.3 : 0.4),
        use_fofc = true,
    )

    p_i_sw = 0.5 * spec.beta_i
    p_e_sw = 0.5 * spec.beta_e
    p_tot_sw = p_i_sw + p_e_sw
    B_imf = (0.0, spec.imf_sign, 0.0)
    E_sw = (0.0, 0.0, -spec.imf_sign * spec.u_sw)
    rho_b = spec.rho_body_frac
    pi_b = rho_b * spec.t_body_frac * p_i_sw
    pe_b = rho_b * spec.t_body_frac * p_e_sw
    ptot_b = pi_b + pe_b
    rho_e_sw = sc.m_e
    rho_e_b = rho_b * rho_e_sw

    solver = if Eq === MhdHypEq
        sw_p = SVector{9, Float64}(1.0, spec.u_sw, 0.0, 0.0, B_imf..., 0.0, p_tot_sw)
        bd_p = SVector{9, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ptot_b)
        phys = MhdPhysics(
            Eq; gamma = 5.0 / 3.0, speed_hyp = 6.0, hyp_decay = 0.2,
            use_boris_simple = true, c_light = sc.c_code, use_hall = false,
            rho_min = 1.0e-5, p_min = 1.0e-6, use_b0 = true, b0_field = b0_model,
            body_state = bd_p, solar_wind = sw_p,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    elseif Eq === MhdHypPeEq
        sw_p = SVector{10, Float64}(1.0, spec.u_sw, 0.0, 0.0, B_imf..., 0.0, p_e_sw, p_i_sw)
        bd_p = SVector{10, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pe_b, pi_b)
        phys = MhdPhysics(
            Eq; gamma = 5.0 / 3.0, speed_hyp = 6.0, hyp_decay = 0.2,
            use_boris_simple = true, c_light = sc.c_code, use_hall = true, hall_factor = 1.0,
            rho_min = 1.0e-5, p_min = 1.0e-6, pe_min = 1.0e-6, use_b0 = true, b0_field = b0_model,
            body_state = bd_p, solar_wind = sw_p,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    elseif Eq === MultiIonPeEq
        sw_p = SVector{14, Float64}(
            1.0, spec.u_sw, 0.0, 0.0, p_i_sw * 0.999,
            1.0e-3, spec.u_sw, 0.0, 0.0, p_i_sw * 1.0e-3,
            B_imf..., p_e_sw,
        )
        bd_p = SVector{14, Float64}(
            rho_b, 0.0, 0.0, 0.0, max(1.0e-5, pi_b),
            0.8, 0.0, 0.0, 0.0, max(1.0e-5, (0.8 / 16.0) * spec.t_body_frac * p_i_sw),
            0.0, 0.0, 0.0, max(1.0e-5, (rho_b + 0.8 / 16.0) * spec.t_body_frac * p_e_sw),
        )
        phys = MultiIonPhysics(
            Eq; mass_ion = (1.0, 16.0), charge_ion = (1.0, 1.0),
            rho_min = 1.0e-5, p_min = 1.0e-6, pe_min = 1.0e-6,
            use_b0 = true, b0_field = b0_model, body_state = bd_p, solar_wind = sw_p,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    elseif Eq === FiveMomentEq{2}
        sw_p = SVector{18, Float64}(
            1.0, spec.u_sw, 0.0, 0.0, p_i_sw,
            rho_e_sw, spec.u_sw, 0.0, 0.0, p_e_sw,
            B_imf..., E_sw..., 0.0, 0.0,
        )
        bd_p = SVector{18, Float64}(
            rho_b, 0.0, 0.0, 0.0, pi_b, rho_e_b, 0.0, 0.0, 0.0, pe_b,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        phys = FiveMomentPhysics(
            Eq; gamma = 5.0 / 3.0, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, beta_point_impl = 0.5,
            rho_min = 1.0e-5, p_min = 1.0e-6, fixed_state = sw_p, body_state = bd_p, b0_field = b0_model,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    elseif Eq === SixMomentEq{2}
        sw_p = SVector{20, Float64}(
            1.0, spec.u_sw, 0.0, 0.0, p_i_sw, p_i_sw,
            rho_e_sw, spec.u_sw, 0.0, 0.0, p_e_sw, p_e_sw,
            B_imf..., E_sw..., 0.0, 0.0,
        )
        bd_p = SVector{20, Float64}(
            rho_b, 0.0, 0.0, 0.0, pi_b, pi_b, rho_e_b, 0.0, 0.0, 0.0, pe_b, pe_b,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        phys = SixMomentPhysics(
            Eq; gamma = 5.0 / 3.0, q_over_m = (1.0, -spec.mi_me),
            c_light = sc.c_code, hyp_decay = 0.2, beta_point_impl = 0.5,
            rho_min = 1.0e-5, p_min = 1.0e-6, fixed_state = sw_p, body_state = bd_p, b0_field = b0_model,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    else # TenMomentEq{2}
        sw_p = SVector{28, Float64}(
            1.0, spec.u_sw, 0.0, 0.0, p_i_sw, 0.0, 0.0, p_i_sw, 0.0, p_i_sw,
            rho_e_sw, spec.u_sw, 0.0, 0.0, p_e_sw, 0.0, 0.0, p_e_sw, 0.0, p_e_sw,
            B_imf..., E_sw..., 0.0, 0.0,
        )
        bd_p = SVector{28, Float64}(
            rho_b, 0.0, 0.0, 0.0, pi_b, 0.0, 0.0, pi_b, 0.0, pi_b,
            rho_e_b, 0.0, 0.0, 0.0, pe_b, 0.0, 0.0, pe_b, 0.0, pe_b,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        phys = TenMomentPhysics(
            Eq; q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code,
            hyp_decay = 0.2, beta_point_impl = 0.5, k0 = (1.0, 5.0),
            rho_min = 1.0e-4, p_min = 1.0e-5, fixed_state = sw_p, body_state = bd_p, b0_field = b0_model,
        )
        vary_bc = _FluidShieldedBC(prim_to_cons_state(phys, sw_p), iBx(Eq), b0_model)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
    end

    init_state!(
        solver, (x, y, z) -> begin
            f = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
            rho = rho_b + (1.0 - rho_b) * f
            ux = spec.u_sw * f
            dbx, dby, dbz = shielded_line_dipole_delta_B(x, y, spec.m_dip, B_imf, spec.r_shield_1, spec.r_shield_2)
            scale_p = rho_b * spec.t_body_frac + (1.0 - rho_b * spec.t_body_frac) * f
            pi_loc = p_i_sw * scale_p
            pe_loc = p_e_sw * scale_p
            if Eq === MhdHypEq
                return SVector{9, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, 0.0, pi_loc + pe_loc)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, 0.0, pe_loc, pi_loc)
            elseif Eq === MultiIonPeEq
                rho_o = 1.0e-3 * f + 0.8 * (1.0 - f)
                return SVector{14, Float64}(
                    rho, ux, 0.0, 0.0, max(1.0e-5, pi_loc * 0.999),
                    rho_o, ux, 0.0, 0.0, max(1.0e-5, (rho_o / 16.0) * p_i_sw * 0.5),
                    dbx, dby, dbz, max(1.0e-5, pe_loc),
                )
            elseif Eq === FiveMomentEq{2}
                b0 = b0_model(x, y, 0.0)
                ey_loc = 0.0
                ez_loc = -ux * (Float64(b0[2]) + dby)
                return SVector{18, Float64}(
                    rho, ux, 0.0, 0.0, pi_loc,
                    rho * rho_e_sw, ux, 0.0, 0.0, pe_loc,
                    dbx, dby, dbz, 0.0, ey_loc, ez_loc, 0.0, 0.0,
                )
            elseif Eq === SixMomentEq{2}
                b0 = b0_model(x, y, 0.0)
                ez_loc = -ux * (Float64(b0[2]) + dby)
                return SVector{20, Float64}(
                    rho, ux, 0.0, 0.0, pi_loc, pi_loc,
                    rho * rho_e_sw, ux, 0.0, 0.0, pe_loc, pe_loc,
                    dbx, dby, dbz, 0.0, 0.0, ez_loc, 0.0, 0.0,
                )
            else
                b0 = b0_model(x, y, 0.0)
                ez_loc = -ux * (Float64(b0[2]) + dby)
                return SVector{28, Float64}(
                    rho, ux, 0.0, 0.0, pi_loc, 0.0, 0.0, pi_loc, 0.0, pi_loc,
                    rho * rho_e_sw, ux, 0.0, 0.0, pe_loc, 0.0, 0.0, pe_loc, 0.0, pe_loc,
                    dbx, dby, dbz, 0.0, 0.0, ez_loc, 0.0, 0.0,
                )
            end
        end,
    )
    if Eq <: AbstractMomentMaxwellEq
        correct_electron_fluid!(solver; correct_efield = true)
    end

    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 60000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
    end

    xr, yr, bx1 = _extract_2d(solver, iBx(Eq))
    (_, _, by1) = _extract_2d(solver, iBy(Eq))
    (_, _, bz1) = _extract_2d(solver, iBz(Eq))
    b0x = zeros(Float64, nx, ny)
    b0y = zeros(Float64, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        b = b0_model(xr[i], yr[j], 0.0)
        b0x[i, j] = Float64(b[1])
        b0y[i, j] = Float64(b[2])
    end
    bx = bx1 .+ b0x
    by = by1 .+ b0y
    bz = bz1

    ni, ne, ex, ey, ez = if Eq <: AbstractSingleFluidMhd
        rho = _extract_2d(solver, iRho(Eq))[3]
        mx = _extract_2d(solver, iRhoUx(Eq))[3]
        my = _extract_2d(solver, iRhoUy(Eq))[3]
        mz = _extract_2d(solver, iRhoUz(Eq))[3]
        inv_r = 1.0 ./ max.(rho, 1.0e-12)
        ux = mx .* inv_r; uy = my .* inv_r; uz = mz .* inv_r
        ex0 = -(uy .* bz .- uz .* by)
        ey0 = -(uz .* bx .- ux .* bz)
        ez0 = -(ux .* by .- uy .* bx)
        rho, copy(rho), ex0, ey0, ez0
    elseif Eq === MultiIonPeEq
        rh = _extract_2d(solver, iFluidRho(Eq, 1))[3]
        ro = _extract_2d(solver, iFluidRho(Eq, 2))[3]
        mxh = _extract_2d(solver, iFluidMx(Eq, 1))[3]
        myh = _extract_2d(solver, iFluidMy(Eq, 1))[3]
        mzh = _extract_2d(solver, iFluidMz(Eq, 1))[3]
        mxo = _extract_2d(solver, iFluidMx(Eq, 2))[3]
        myo = _extract_2d(solver, iFluidMy(Eq, 2))[3]
        mzo = _extract_2d(solver, iFluidMz(Eq, 2))[3]
        ntot = rh .+ ro ./ 16.0
        inv_n = 1.0 ./ max.(ntot, 1.0e-12)
        ux = (mxh .+ mxo ./ 16.0) .* inv_n
        uy = (myh .+ myo ./ 16.0) .* inv_n
        uz = (mzh .+ mzo ./ 16.0) .* inv_n
        ntot, copy(ntot), -(uy .* bz .- uz .* by), -(uz .* bx .- ux .* bz), -(ux .* by .- uy .* bx)
    else
        ri = _extract_2d(solver, iFluidRho(Eq, 1))[3]
        re = _extract_2d(solver, iFluidRho(Eq, 2))[3] .* spec.mi_me
        ex0 = _extract_2d(solver, iEx(Eq))[3]
        ey0 = _extract_2d(solver, iEy(Eq))[3]
        ez0 = _extract_2d(solver, iEz(Eq))[3]
        ri, re, ex0, ey0, ez0
    end

    rhoq = ni .- ne
    epar = zeros(Float64, nx, ny)
    inv_Esw = 1.0 / abs(E_sw[3])
    @inbounds for j in 1:ny, i in 1:nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end

    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(solver.step)], "t" => [solver.time]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 32 : 64
    ny = nx
    dx = spec.L_di / nx
    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (0.0, 0.0, -0.5 * dx),
        prob_hi = (spec.L_di, spec.L_di, 0.5 * dx),
        is_periodic = (true, true, true),
        n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig()
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, _ = _eq_from_model(model, spec)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3,
        n_stage = 2, is_half_step = true,
        cfl = Eq <: AbstractMomentMaxwellEq ? 0.30 : 0.35, use_fofc = true,
    )
    solver = if Eq === MhdHypEq
        FluidSolver(grid, MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0); solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === MhdHypPeEq
        FluidSolver(grid, MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 4.0, use_hall = true, hall_factor = 1.0); solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === FiveMomentEq{2}
        FluidSolver(
            grid,
            FiveMomentPhysics(Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2);
            solver_cfg = scfg, bc_cfg = bc_cfg,
        )
    else
        FluidSolver(
            grid,
            TenMomentPhysics(Eq; q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2, k0 = (1.0, 5.0));
            solver_cfg = scfg, bc_cfg = bc_cfg,
        )
    end

    rho_e_fac = sc.m_e
    init_state!(
        solver, (x, y, z) -> begin
            ic = orszag_tang_ic(x, y, spec)
            uze = -ic.Jz / ic.n
            ex0 = -(ic.uy * ic.Bz - uze * ic.By)
            ey0 = -(uze * ic.Bx - ic.ux * ic.Bz)
            ez0 = -(ic.ux * ic.By - ic.uy * ic.Bx)
            if Eq === MhdHypEq
                return SVector{9, Float64}(ic.n, ic.ux, ic.uy, ic.uz, ic.Bx, ic.By, ic.Bz, 0.0, ic.p)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(ic.n, ic.ux, ic.uy, ic.uz, ic.Bx, ic.By, ic.Bz, 0.0, ic.pe, ic.pi)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    ic.n, ic.ux, ic.uy, 0.0, ic.pi,
                    ic.n * rho_e_fac, ic.ux, ic.uy, uze, ic.pe,
                    ic.Bx, ic.By, ic.Bz, ex0, ey0, ez0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    ic.n, ic.ux, ic.uy, 0.0, ic.pi, 0.0, 0.0, ic.pi, 0.0, ic.pi,
                    ic.n * rho_e_fac, ic.ux, ic.uy, uze, ic.pe, 0.0, 0.0, ic.pe, 0.0, ic.pe,
                    ic.Bx, ic.By, ic.Bz, ex0, ey0, ez0, 0.0, 0.0,
                )
            end
        end,
    )
    if Eq <: AbstractMomentMaxwellEq
        correct_electron_fluid!(solver; correct_efield = true)
    end

    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!()
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(etot_arr, tots.total_energy)
    end
    _rec!()
    diag_dt = spec.t_end_wci / 25.0
    next_t = diag_dt
    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 40000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wci - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    tots_end = compute_totals(solver)
    xr, yr, ni = _extract_2d(solver, Eq <: AbstractSingleFluidMhd ? iRho(Eq) : iFluidRho(Eq, 1))
    _, _, bx = _extract_2d(solver, iBx(Eq))
    _, _, by = _extract_2d(solver, iBy(Eq))
    _, _, bz = _extract_2d(solver, iBz(Eq))
    epar = if Eq <: AbstractSingleFluidMhd
        zeros(Float64, nx, ny)
    else
        _, _, ex = _extract_2d(solver, iEx(Eq))
        _, _, ey = _extract_2d(solver, iEy(Eq))
        _, _, ez = _extract_2d(solver, iEz(Eq))
        ep = zeros(Float64, nx, ny)
        @inbounds for j in 1:ny, i in 1:nx
            bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
            ep[i, j] = bm > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm : 0.0
        end
        ep
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time, "max_divB" => Float64(tots_end.max_div_b)),
    )
end

function _run_landau_1d(spec::LandauDamping1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 32 : 64
    k = spec.k_ld
    Lx = 2π / k
    dx = Lx / nx
    gcfg = GridConfig(
        n_cells = (nx, 1, 1),
        prob_lo = (0.0, -0.5 * dx, -0.5 * dx),
        prob_hi = (Lx, 0.5 * dx, 0.5 * dx),
        is_periodic = (true, true, true),
        n_ghost = 2,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig()
    scfg = SolverConfig(n_order = 2, flux = FLUX_LINDE, limiter = LIMITER_MC3, n_stage = 2, is_half_step = true, cfl = 0.35, use_fofc = true)
    Eq, _ = _eq_from_model(model, spec)
    c_light = 1.0 / spec.vth_over_c
    gamma_e = 5.0 / 3.0
    solver = if Eq === FiveMomentEq{2}
        phys = FiveMomentPhysics(Eq; gamma = gamma_e, q_over_m = (1.0 / (spec.mi_me * c_light), -1.0 / c_light), c_light = c_light, hyp_decay = 0.2)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    else
        phys = TenMomentPhysics(Eq; q_over_m = (1.0 / (spec.mi_me * c_light), -1.0 / c_light), c_light = c_light, hyp_decay = 0.2, k0 = (0.0, 2.0))
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    end

    init_state!(
        solver, (x, y, z) -> begin
            ne = 1.0 + spec.amp * cos(k * x)
            pe = ne^gamma_e
            ex0 = -c_light * (spec.amp / k) * sin(k * x)
            if Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    spec.mi_me, 0.0, 0.0, 0.0, 1.0e-3,
                    ne, 0.0, 0.0, 0.0, pe,
                    0.0, 0.0, 0.0, ex0, 0.0, 0.0, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    spec.mi_me, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 1.0e-3, 0.0, 1.0e-3,
                    ne, 0.0, 0.0, 0.0, pe, 0.0, 0.0, pe, 0.0, pe,
                    0.0, 0.0, 0.0, ex0, 0.0, 0.0, 0.0, 0.0,
                )
            end
        end,
    )

    t_arr = Float64[]
    step_arr = Float64[]
    ex_k1_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    function _rec!()
        xr, ex_vec = _extract_1d(solver, iEx(Eq))
        ex_norm = ex_vec ./ c_light
        _, im_sin = _fourier_k1(xr, ex_norm, k)
        we = 0.5 * sum(abs2, ex_norm) * dx
        tots = compute_totals(solver)
        push!(t_arr, solver.time)
        push!(step_arr, Float64(solver.step))
        push!(ex_k1_arr, im_sin)
        push!(we_arr, we)
        push!(etot_arr, tots.total_energy)
    end
    _rec!()
    diag_dt = spec.t_end_wpe / 80.0
    next_t = diag_dt
    while solver.time < spec.t_end_wpe - 1.0e-12 && solver.step < 60000
        dt = min(solver.dt, spec.t_end_wpe - solver.time)
        step!(solver; dt = dt)
        if solver.time >= next_t - 1.0e-12 || solver.time >= spec.t_end_wpe - 1.0e-12
            _rec!()
            next_t += diag_dt
        end
    end

    xr, ni = _extract_1d(solver, iFluidRho(Eq, 1))
    _, ne = _extract_1d(solver, iFluidRho(Eq, 2))
    _, ex_f = _extract_1d(solver, iEx(Eq))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :landau_damping_1d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx, "dx_ld" => dx, "gamma_e" => gamma_e,
            "n_steps" => solver.step, "t_final_wpe" => solver.time, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni ./ spec.mi_me, "ne" => ne, "ex" => ex_f),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "Ex_k1_re" => ex_k1_arr, "W_E" => we_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => solver.time),
    )
end

function _run_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 32 : 60
    ny = spec.profile === :smoke ? 20 : 40
    dx = (spec.x_hi_di - spec.x_lo_di) / nx
    dy = (2.0 * spec.y_half_di) / ny
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Eq, use_hall = _eq_from_model(model, spec)
    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (spec.x_lo_di, -spec.y_half_di, -0.5 * dy),
        prob_hi = (spec.x_hi_di, spec.y_half_di, 0.5 * dy),
        is_periodic = (false, false, true),
        n_ghost = 2,
        use_body = true,
        body_center = (spec.x_body_di, spec.y_body_di, 0.0),
        body_radius = spec.R_body_di,
        body_fix_b = false,
    )
    grid = FluidGrid(gcfg)
    bc_cfg = BCConfig(xlo = BC_INFLOW, xhi = BC_FLOAT, ylo = BC_FLOAT, yhi = BC_FLOAT)
    scfg = SolverConfig(
        n_order = 2, flux = FLUX_LINDE,
        limiter = Eq <: AbstractMomentMaxwellEq ? LIMITER_MC : LIMITER_MC3,
        n_stage = 2, is_half_step = true,
        cfl = Eq <: AbstractMomentMaxwellEq ? 0.30 : (use_hall ? 0.20 : 0.40),
        use_fofc = true,
    )

    sw_ic = lunar_wake_ic(spec.x_lo_di, 0.0, spec)
    bd_ic = lunar_wake_ic(spec.x_body_di, spec.y_body_di, spec)
    E_sw = (
        -(sw_ic.uy * sw_ic.Bz - sw_ic.uz * sw_ic.By),
        -(sw_ic.uz * sw_ic.Bx - sw_ic.ux * sw_ic.Bz),
        -(sw_ic.ux * sw_ic.By - sw_ic.uy * sw_ic.Bx),
    )
    rho_e_fac = sc.m_e

    solver = if Eq === MhdHypEq
        sw_p = SVector{9, Float64}(sw_ic.n, sw_ic.ux, sw_ic.uy, sw_ic.uz, sw_ic.Bx, sw_ic.By, sw_ic.Bz, 0.0, sw_ic.p)
        bd_p = SVector{9, Float64}(bd_ic.n, 0.0, 0.0, 0.0, bd_ic.Bx, bd_ic.By, bd_ic.Bz, 0.0, bd_ic.p)
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 6.0, hyp_decay = 0.2, use_boris_simple = true, c_light = sc.c_code, rho_min = 1.0e-5, p_min = 1.0e-6, body_state = bd_p, solar_wind = sw_p)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === MhdHypPeEq
        sw_p = SVector{10, Float64}(sw_ic.n, sw_ic.ux, sw_ic.uy, sw_ic.uz, sw_ic.Bx, sw_ic.By, sw_ic.Bz, 0.0, sw_ic.pe, sw_ic.pi)
        bd_p = SVector{10, Float64}(bd_ic.n, 0.0, 0.0, 0.0, bd_ic.Bx, bd_ic.By, bd_ic.Bz, 0.0, bd_ic.pe, bd_ic.pi)
        phys = MhdPhysics(Eq; gamma = spec.gamma, speed_hyp = 6.0, hyp_decay = 0.2, use_boris_simple = true, c_light = sc.c_code, use_hall = true, hall_factor = 1.0, rho_min = 1.0e-5, p_min = 1.0e-6, pe_min = 1.0e-6, body_state = bd_p, solar_wind = sw_p)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    elseif Eq === FiveMomentEq{2}
        sw_p = SVector{18, Float64}(
            sw_ic.n, sw_ic.ux, 0.0, 0.0, sw_ic.pi,
            sw_ic.n * rho_e_fac, sw_ic.ux, 0.0, 0.0, sw_ic.pe,
            sw_ic.Bx, sw_ic.By, sw_ic.Bz, E_sw..., 0.0, 0.0,
        )
        bd_p = SVector{18, Float64}(
            bd_ic.n, 0.0, 0.0, 0.0, bd_ic.pi,
            bd_ic.n * rho_e_fac, 0.0, 0.0, 0.0, bd_ic.pe,
            bd_ic.Bx, bd_ic.By, bd_ic.Bz, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        phys = FiveMomentPhysics(Eq; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2, beta_point_impl = 0.5, rho_min = 1.0e-5, p_min = 1.0e-6, fixed_state = sw_p, body_state = bd_p)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    else
        sw_p = SVector{28, Float64}(
            sw_ic.n, sw_ic.ux, 0.0, 0.0, sw_ic.pi, 0.0, 0.0, sw_ic.pi, 0.0, sw_ic.pi,
            sw_ic.n * rho_e_fac, sw_ic.ux, 0.0, 0.0, sw_ic.pe, 0.0, 0.0, sw_ic.pe, 0.0, sw_ic.pe,
            sw_ic.Bx, sw_ic.By, sw_ic.Bz, E_sw..., 0.0, 0.0,
        )
        bd_p = SVector{28, Float64}(
            bd_ic.n, 0.0, 0.0, 0.0, bd_ic.pi, 0.0, 0.0, bd_ic.pi, 0.0, bd_ic.pi,
            bd_ic.n * rho_e_fac, 0.0, 0.0, 0.0, bd_ic.pe, 0.0, 0.0, bd_ic.pe, 0.0, bd_ic.pe,
            bd_ic.Bx, bd_ic.By, bd_ic.Bz, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        phys = TenMomentPhysics(Eq; q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2, beta_point_impl = 0.5, k0 = (1.0, 5.0), rho_min = 1.0e-4, p_min = 1.0e-5, fixed_state = sw_p, body_state = bd_p)
        FluidSolver(grid, phys; solver_cfg = scfg, bc_cfg = bc_cfg)
    end

    init_state!(
        solver, (x, y, z) -> begin
            ic = lunar_wake_ic(x, y, spec)
            ez_loc = -ic.ux * ic.By
            if Eq === MhdHypEq
                return SVector{9, Float64}(ic.n, ic.ux, 0.0, 0.0, ic.Bx, ic.By, ic.Bz, 0.0, ic.p)
            elseif Eq === MhdHypPeEq
                return SVector{10, Float64}(ic.n, ic.ux, 0.0, 0.0, ic.Bx, ic.By, ic.Bz, 0.0, ic.pe, ic.pi)
            elseif Eq === FiveMomentEq{2}
                return SVector{18, Float64}(
                    ic.n, ic.ux, 0.0, 0.0, ic.pi,
                    ic.n * rho_e_fac, ic.ux, 0.0, 0.0, ic.pe,
                    ic.Bx, ic.By, ic.Bz, 0.0, 0.0, ez_loc, 0.0, 0.0,
                )
            else
                return SVector{28, Float64}(
                    ic.n, ic.ux, 0.0, 0.0, ic.pi, 0.0, 0.0, ic.pi, 0.0, ic.pi,
                    ic.n * rho_e_fac, ic.ux, 0.0, 0.0, ic.pe, 0.0, 0.0, ic.pe, 0.0, ic.pe,
                    ic.Bx, ic.By, ic.Bz, 0.0, 0.0, ez_loc, 0.0, 0.0,
                )
            end
        end,
    )

    while solver.time < spec.t_end_wci - 1.0e-12 && solver.step < 60000
        dt = min(solver.dt, spec.t_end_wci - solver.time)
        step!(solver; dt = dt)
    end

    xr, yr, bx = _extract_2d(solver, iBx(Eq))
    _, _, by = _extract_2d(solver, iBy(Eq))
    _, _, bz = _extract_2d(solver, iBz(Eq))
    ni, ne, ex, ey, ez = if Eq <: AbstractSingleFluidMhd
        rho = _extract_2d(solver, iRho(Eq))[3]
        mx = _extract_2d(solver, iRhoUx(Eq))[3]
        my = _extract_2d(solver, iRhoUy(Eq))[3]
        mz = _extract_2d(solver, iRhoUz(Eq))[3]
        inv_r = 1.0 ./ max.(rho, 1.0e-12)
        ux = mx .* inv_r; uy = my .* inv_r; uz = mz .* inv_r
        rho, copy(rho), -(uy .* bz .- uz .* by), -(uz .* bx .- ux .* bz), -(ux .* by .- uy .* bx)
    else
        ri = _extract_2d(solver, iFluidRho(Eq, 1))[3]
        re = _extract_2d(solver, iFluidRho(Eq, 2))[3] .* spec.mi_me
        ri, re, _extract_2d(solver, iEx(Eq))[3], _extract_2d(solver, iEy(Eq))[3], _extract_2d(solver, iEz(Eq))[3]
    end
    epar = zeros(Float64, nx, ny)
    inv_Esw = 1.0 / max(abs(E_sw[3]), 1.0e-12)
    @inbounds for j in 1:ny, i in 1:nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoFluid.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => solver.step, "t_final_wci" => solver.time, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(solver.step)], "t" => [solver.time]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => solver.time),
    )
end

function _run_one_fluid(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])
    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_wave_1d(spec, model, tier)
    elseif spec isa IawLandauSpec
        _run_iaw_1d(spec, model, tier)
    elseif spec isa PcaiSpec
        _run_pcai_1d(spec, model, tier)
    elseif spec isa BrioWuShockSpec
        _run_brio_wu_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        _run_forcefree_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_orszag_tang_2d(spec, model, tier)
    elseif spec isa LandauDamping1DSpec
        _run_landau_1d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec))"))
    end
    write_benchmark_result(out_dir, res)
    return nothing
end

function main()
    cfg = TOML.parsefile(ARGS[1])
    AMReX.ensure_amrex_init()
    try
        if haskey(cfg, "runs")
            for item in cfg["runs"]
                try
                    _run_one_fluid(item)
                catch ex
                    @error "Fluid benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
                end
            end
        else
            _run_one_fluid(cfg)
        end
    finally
        GC.gc()
        AMReX.amrex_initialized() && AMReX.amrex_finalize()
    end
end

main()
