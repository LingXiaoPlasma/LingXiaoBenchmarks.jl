# ==============================================================================
# LingXiaoCoupling.jl Adapter for LingXiaoBenchmarks.jl
# Supports: mhd_hybrid_pic, five_moment_implicit_pic, mhd_explicit_pic,
#           mhd_boltzx, mhd_hermite
# ==============================================================================

const _WS_ROOT_COUP = normpath(joinpath(@__DIR__, "..", ".."))
for _pkg_dir in ("LingXiaoBoltzX.jl", "LingXiaoHermite.jl")
    _p = joinpath(_WS_ROOT_COUP, _pkg_dir)
    _p in LOAD_PATH || push!(LOAD_PATH, _p)
end

using AMReX
using LingXiaoBase
using LingXiaoBoltzX
using LingXiaoCoupling
using LingXiaoFluid
using LingXiaoHermite
using LingXiaoPIC: LineDipoleB0, IntrinsicBField, BODY_LINETIED, BC_INFLOW as PIC_BC_INFLOW, BC_OUTFLOW as PIC_BC_OUTFLOW,
    BC_PERIODIC as PIC_BC_PERIODIC, PBC_OPEN, PBC_OUTFLOW, PBC_PERIODIC,
    FieldBCConfig, ParticleBCConfig, SpeciesConfig, HybridSolverConfig,
    ImplicitSolverConfig, ExplicitSolverConfig
using MagnetostaticsCore: LineDipole2D
using StaticArrays
using TOML

function _fluid_extract_1d_avg(solver::FluidSolver, comp::Int)
    grid = solver.grid
    dlo = grid.domain_lo[1]
    dhi = grid.domain_hi[1]
    nx = dhi[1] - dlo[1] + 1
    ny = dhi[2] - dlo[2] + 1
    k0 = dlo[3]
    plo = AMReX.prob_lo(grid, 0)
    dx = AMReX.cell_size(grid, 0)
    xr = Float64[plo[1] + (dlo[1] + i - 0.5) * dx[1] for i in 1:nx]
    acc = zeros(Float64, nx)
    AMReX.each_fab(solver.state_new[1]; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k0 in rz || return
        @inbounds for j in ry, i in rx
            acc[i - dlo[1] + 1] += Float64(arr[i, j, k0, comp])
        end
    end
    acc ./= ny
    return xr, acc
end

function _fluid_extract_2d(solver::FluidSolver, comp::Int)
    grid = solver.grid
    dlo = grid.domain_lo[1]
    dhi = grid.domain_hi[1]
    nx = dhi[1] - dlo[1] + 1
    ny = dhi[2] - dlo[2] + 1
    k0 = dlo[3]
    plo = AMReX.prob_lo(grid, 0)
    dx = AMReX.cell_size(grid, 0)
    xr = Float64[plo[1] + (dlo[1] + i - 0.5) * dx[1] for i in 1:nx]
    yr = Float64[plo[2] + (dlo[2] + j - 0.5) * dx[2] for j in 1:ny]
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

function _coup_fourier_k1(xr::Vector{Float64}, vals::Vector{Float64}, k::Float64)
    n = length(xr)
    re = 0.0
    imv = 0.0
    @inbounds for i in 1:n
        re += vals[i] * cos(k * xr[i])
        imv += vals[i] * sin(k * xr[i])
    end
    return (2.0 / n) * re, (2.0 / n) * imv
end

function _coup_gem_flux(bx::Matrix{Float64}, xr::Vector{Float64}, yr::Vector{Float64})
    dy = yr[2] - yr[1]
    j_mid = argmin(abs.(yr))
    nx = size(bx, 1)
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

function _run_coupling_alfven_1d(spec::CircularAlfvenSpec, model::String, tier::Symbol)
    t_wall0 = time()
    is_1d_pure = (model == "mhd_boltzx" || model == "mhd_hermite")
    nx = spec.profile === :smoke ? 16 : 32
    ny = is_1d_pure ? 1 : 4
    Lx = 2π / spec.k_di
    dx = Lx / nx
    Ly = is_1d_pure ? 1.0 : ny * dx
    k = spec.k_di
    s = Float64(spec.handedness)
    w_pol = 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s)
    u_fac = -k / w_pol
    p0_i = 0.5 * spec.beta_i
    p0_e = 0.5 * spec.beta_e
    vthi = sqrt(p0_i)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)

    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (0.0, 0.0, is_1d_pure ? 0.0 : -0.5 * dx),
        prob_hi = (Lx, Ly, is_1d_pure ? 1.0 : 0.5 * dx),
        is_periodic = (true, true, true),
        max_level = 0,
        max_grid_size = is_1d_pure ? max(4, nx ÷ 2) : max(8, nx),
        blocking_factor = is_1d_pure ? 1 : 4,
        n_ghost = 2,
    )
    fgrid = LingXiaoFluid.FluidGrid(gcfg)
    bc_per = LingXiaoFluid.BCConfig(
        xlo = LingXiaoFluid.BC_PERIODIC, xhi = LingXiaoFluid.BC_PERIODIC,
        ylo = LingXiaoFluid.BC_PERIODIC, yhi = LingXiaoFluid.BC_PERIODIC,
        zlo = LingXiaoFluid.BC_PERIODIC, zhi = LingXiaoFluid.BC_PERIODIC,
    )
    scfg = LingXiaoFluid.SolverConfig(
        n_order = 2, flux = LingXiaoFluid.FLUX_RUSANOV,
        limiter = LingXiaoFluid.LIMITER_MINMOD, cfl = 0.35,
    )

    shapes = (BoxShape((0.25 * Lx, -1.0, -1.0), (0.75 * Lx, Ly + 1.0, 2.0)),)
    buf_w = 0.10 * Lx
    blend_w = 0.05 * Lx

    fluid = if model == "mhd_hybrid_pic"
        fl = LingXiaoFluid.FluidSolver(fgrid, LingXiaoFluid.MhdPhysics(LingXiaoFluid.MhdPeEq; gamma = spec.gamma); solver_cfg = scfg, bc_cfg = bc_per)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                by = spec.amp * cos(k * x); bz = -s * spec.amp * sin(k * x)
                SVector{9, Float64}(1.0, 0.0, u_fac * by, u_fac * bz, 1.0, by, bz, p0_i, p0_e)
            end; is_primitive = true,
        )
        fl
    elseif model == "five_moment_implicit_pic"
        fl = LingXiaoFluid.FluidSolver(
            fgrid,
            LingXiaoFluid.FiveMomentPhysics(LingXiaoFluid.FiveMomentEq{2}; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2);
            solver_cfg = scfg, bc_cfg = bc_per,
        )
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                by = spec.amp * cos(k * x); bz = -s * spec.amp * sin(k * x)
                uy = u_fac * by; uz = u_fac * bz
                ey = -uz * 1.0; ez = uy * 1.0
                SVector{18, Float64}(
                    1.0, 0.0, uy, uz, p0_i,
                    sc.m_e, 0.0, uy, uz, p0_e,
                    1.0, by, bz, 0.0, ey, ez, 0.0, 0.0,
                )
            end; is_primitive = true,
        )
        fl
    else
        fl = LingXiaoFluid.FluidSolver(fgrid, LingXiaoFluid.MhdPhysics(LingXiaoFluid.MhdEq; gamma = spec.gamma); solver_cfg = scfg, bc_cfg = bc_per)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                by = spec.amp * cos(k * x); bz = -s * spec.amp * sin(k * x)
                SVector{8, Float64}(1.0, 0.0, u_fac * by, u_fac * bz, 1.0, by, bz, p0_i + p0_e)
            end; is_primitive = true,
        )
        fl
    end

    Eq = typeof(fluid).parameters[1]
    csim = if model == "mhd_hybrid_pic"
        sp = [
            SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_th = (vthi, vthi, vthi), quiet_start = true),
        ]
        CoupledMhdPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, init_region_only = true, buffer_refresh_interval = 2),
            pic_solver_cfg = HybridSolverConfig(use_electron_pressure_eq = true, use_hall = true, electron_temperature = p0_e),
        )
    elseif model == "five_moment_implicit_pic"
        inv_c = 1.0 / sc.c_code
        vthe = sqrt(p0_e * spec.mi_me)
        sp = [
            SpeciesConfig(name = "ion", charge = 1.0 / sqrt(4π), mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_th = (vthi * inv_c, vthi * inv_c, vthi * inv_c), quiet_start = true),
            SpeciesConfig(name = "electron", charge = -1.0 / sqrt(4π), mass = sc.m_e, ppc = (4, 2, 1), density = sc.m_e, u_th = (vthe * inv_c, vthe * inv_c, vthe * inv_c), quiet_start = true),
        ]
        CoupledMhdImplicitPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
            pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-6, max_iter = 60, charge_conserving = false),
        )
    elseif model == "mhd_explicit_pic"
        vthe = sqrt(p0_e * spec.mi_me)
        sp = [
            SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_th = (vthi, vthi, vthi), quiet_start = true),
            SpeciesConfig(name = "electron", charge = -1.0, mass = sc.m_e, ppc = (4, 2, 1), density = sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true),
        ]
        CoupledMhdExplicitPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 1, init_region_only = true, prune_exterior_particles = true, buffer_refresh_interval = 2, sponge_rate = 0.1),
            pic_solver_cfg = ExplicitSolverConfig(n_subcycle = 2, use_predictor_corrector = false),
        )
    elseif model == "mhd_boltzx"
        vmax = max(2.5, 4.5 * vthi)
        CoupledMhdBoltzXSimulation(
            fluid;
            Nv = (6, 6, 6), v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
            P = 2, Pv = 3, Bx0 = 1.0, Te = p0_e,
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, buffer_refresh_interval = 2),
            sparse = true, adapt_sparse = false,
        )
    elseif model == "mhd_hermite"
        CoupledMhdHermiteSimulation(
            fluid;
            Nv = (3, 3, 3), P = 2, mass_ratio = spec.mi_me, wpe_wce = sc.wpe_wce,
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto),
        )
    else
        throw(ArgumentError("Unsupported coupling model $model"))
    end

    t_end = spec.profile === :smoke ? min(spec.t_end_wci, 16.0) : spec.t_end_wci
    dt_macro = if model == "mhd_hermite"
        min(0.05, 0.35 * dx)
    elseif model == "mhd_explicit_pic"
        min(0.05, 0.3 * dx)
    else
        min(0.20, 0.35 * dx)
    end
    nsteps = max(4, ceil(Int, t_end / dt_macro))
    diag_every = max(1, fld(nsteps, 40))

    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        xr, byv = _fluid_extract_1d_avg(fluid, LingXiaoFluid.iBy(Eq))
        re, imv = _coup_fourier_k1(xr, byv, k)
        tots = LingXiaoFluid.compute_totals(fluid)
        push!(t_arr, simulation_time(csim))
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, tots.total_energy)
    end
    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_macro, t_end - simulation_time(csim))
        dt_step > 0.0 || break
        step!(csim, dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr, ni_v = _fluid_extract_1d_avg(fluid, Eq <: LingXiaoFluid.AbstractSingleFluidMhd ? LingXiaoFluid.iRho(Eq) : LingXiaoFluid.iFluidRho(Eq, 1))
    _, by_v = _fluid_extract_1d_avg(fluid, LingXiaoFluid.iBy(Eq))
    _, bz_v = _fluid_extract_1d_avg(fluid, LingXiaoFluid.iBz(Eq))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :alfven_mhd_1d,
        profile = spec.profile,
        solver = "LingXiaoCoupling.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => simulation_time(csim), "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni_v, "by" => by_v, "bz" => bz_v),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => simulation_time(csim)),
    )
end

function _run_coupling_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 24 : 48
    ny = spec.profile === :smoke ? 12 : 24
    dx = spec.Lx_di / nx
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)

    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (-0.5 * spec.Lx_di, -0.5 * spec.Ly_di, -0.5 * dx),
        prob_hi = (0.5 * spec.Lx_di, 0.5 * spec.Ly_di, 0.5 * dx),
        is_periodic = (true, false, true),
        max_level = 0,
        max_grid_size = max(8, nx ÷ 2),
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = LingXiaoFluid.FluidGrid(gcfg)
    bc_cfg = LingXiaoFluid.BCConfig(ylo = LingXiaoFluid.BC_REFLECT, yhi = LingXiaoFluid.BC_REFLECT)
    scfg = LingXiaoFluid.SolverConfig(
        n_order = 2, flux = LingXiaoFluid.FLUX_RUSANOV,
        limiter = LingXiaoFluid.LIMITER_MINMOD, cfl = 0.30,
    )

    shapes = (BoxShape((-0.25 * spec.Lx_di, -0.25 * spec.Ly_di, -1.0), (0.25 * spec.Lx_di, 0.25 * spec.Ly_di, 2.0)),)
    buf_w = 0.08 * spec.Ly_di
    blend_w = 0.05 * spec.Ly_di

    fluid = if model == "mhd_hybrid_pic"
        fl = LingXiaoFluid.FluidSolver(fgrid, LingXiaoFluid.MhdPhysics(LingXiaoFluid.MhdPeEq; gamma = spec.gamma); solver_cfg = scfg, bc_cfg = bc_cfg)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                SVector{9, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, 0.0, eq.pi, eq.pe)
            end; is_primitive = true,
        )
        fl
    elseif model == "five_moment_implicit_pic"
        fl = LingXiaoFluid.FluidSolver(
            fgrid,
            LingXiaoFluid.FiveMomentPhysics(LingXiaoFluid.FiveMomentEq{2}; gamma = spec.gamma, q_over_m = (1.0, -spec.mi_me), c_light = sc.c_code, hyp_decay = 0.2);
            solver_cfg = scfg, bc_cfg = bc_cfg,
        )
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                uzi = (spec.Ti_over_Te / (1.0 + spec.Ti_over_Te)) * eq.Jz / eq.n
                uze = -(1.0 / (1.0 + spec.Ti_over_Te)) * eq.Jz / eq.n
                SVector{18, Float64}(
                    eq.n, 0.0, 0.0, uzi, eq.pi,
                    eq.n * sc.m_e, 0.0, 0.0, uze, eq.pe,
                    eq.Bx, eq.By, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            end; is_primitive = true,
        )
        fl
    else
        fl = LingXiaoFluid.FluidSolver(fgrid, LingXiaoFluid.MhdPhysics(LingXiaoFluid.MhdEq; gamma = spec.gamma); solver_cfg = scfg, bc_cfg = bc_cfg)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                SVector{8, Float64}(eq.n, 0.0, 0.0, 0.0, eq.Bx, eq.By, 0.0, eq.pi + eq.pe)
            end; is_primitive = true,
        )
        fl
    end

    eq_c = harris_sheet_equilibrium(0.0, 0.0, spec)
    Eq = typeof(fluid).parameters[1]
    csim = if model == "mhd_hybrid_pic"
        vthi = sqrt(eq_c.Ti)
        sp = [
            SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (vthi, vthi, vthi), quiet_start = true),
        ]
        CoupledMhdPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.7, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, init_region_only = true, buffer_refresh_interval = 2),
            pic_solver_cfg = HybridSolverConfig(use_electron_pressure_eq = true, use_hall = true, electron_temperature = eq_c.Te, use_upwind = true),
        )
    elseif model == "five_moment_implicit_pic"
        inv_c = 1.0 / sc.c_code
        vthi = sqrt(eq_c.Ti) * inv_c
        vthe = sqrt(eq_c.Te * spec.mi_me) * inv_c
        sp = [
            SpeciesConfig(name = "ion", charge = 1.0 / sqrt(4π), mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (vthi, vthi, vthi), quiet_start = true),
            SpeciesConfig(name = "electron", charge = -1.0 / sqrt(4π), mass = sc.m_e, ppc = (4, 4, 1), density = sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true),
        ]
        CoupledMhdImplicitPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.7, blend_width = blend_w, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
            pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-6, max_iter = 60, charge_conserving = false),
        )
    elseif model == "mhd_boltzx"
        vmax = 3.5
        CoupledMhdBoltzXSimulation(
            fluid;
            Nv = (4, 4, 4), v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
            P = 2, Pv = 2, Bx0 = 0.0, Te = eq_c.Te,
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.6, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, buffer_refresh_interval = 2),
            sparse = true, adapt_sparse = false,
        )
    elseif model == "mhd_hermite"
        CoupledMhdHermiteSimulation(
            fluid;
            Nv = (3, 3, 3), P = 2, mass_ratio = spec.mi_me, wpe_wce = sc.wpe_wce,
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.6, blend_width = blend_w, subcycle_mode = :auto),
        )
    else
        throw(ArgumentError("Unsupported GEM coupling model $model"))
    end

    t_end = spec.t_end_wci
    dt_macro = model == "mhd_hermite" ? 0.04 : 0.08
    nsteps = max(4, ceil(Int, t_end / dt_macro))
    diag_every = max(1, fld(nsteps, 20))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        xr, yr, bx = _fluid_extract_2d(fluid, LingXiaoFluid.iBx(Eq))
        psi = _coup_gem_flux(bx, xr, yr)
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        tots = LingXiaoFluid.compute_totals(fluid)
        push!(t_arr, simulation_time(csim))
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, tots.total_energy)
    end
    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_macro, t_end - simulation_time(csim))
        dt_step > 0.0 || break
        step!(csim, dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    xr, yr, ni = _fluid_extract_2d(fluid, Eq <: LingXiaoFluid.AbstractSingleFluidMhd ? LingXiaoFluid.iRho(Eq) : LingXiaoFluid.iFluidRho(Eq, 1))
    _, _, bx = _fluid_extract_2d(fluid, LingXiaoFluid.iBx(Eq))
    _, _, by = _fluid_extract_2d(fluid, LingXiaoFluid.iBy(Eq))
    _, _, bz = _fluid_extract_2d(fluid, LingXiaoFluid.iBz(Eq))
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoCoupling.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => simulation_time(csim), "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => simulation_time(csim)),
    )
end

struct _CoupledShieldedBC{NV, BF}
    u_base::SVector{NV, Float64}
    ibx::Int
    b0_field::BF
end
@inline function (bc::_CoupledShieldedBC{NV, BF})(x::Float64, y::Float64, z::Float64, ::Float64)::SVector{NV, Float64} where {NV, BF}
    b0 = bc.b0_field(x, y, z)
    u = MVector{NV, Float64}(bc.u_base)
    @inbounds begin
        u[bc.ibx] -= Float64(b0[1])
        u[bc.ibx + 1] -= Float64(b0[2])
        u[bc.ibx + 2] -= Float64(b0[3])
    end
    return SVector{NV, Float64}(u)
end

function _run_coupling_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    dx = spec.profile === :smoke ? 2.0 : 1.0
    nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx)
    ny = round(Int, (2.0 * spec.y_half_di) / dx)
    sc = solver_scales(:fluid_twofluid; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    b0_model = LineDipole2D(SVector(0.0, -spec.m_dip); r_min = 0.5 * spec.R_body_di, k = 1.0)

    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (spec.x_lo_di, -spec.y_half_di, -0.5 * dx),
        prob_hi = (spec.x_hi_di, spec.y_half_di, 0.5 * dx),
        is_periodic = (false, false, true),
        max_level = 0, max_grid_size = max(16, max(nx, ny)), blocking_factor = 4, n_ghost = 2,
        use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = spec.R_body_di, body_fix_b = true,
    )
    fgrid = LingXiaoFluid.FluidGrid(gcfg)
    bc_cfg = LingXiaoFluid.BCConfig(
        xlo = LingXiaoFluid.BC_VARY, xhi = LingXiaoFluid.BC_FLOAT,
        ylo = LingXiaoFluid.BC_FLOAT, yhi = LingXiaoFluid.BC_FLOAT,
    )
    scfg = LingXiaoFluid.SolverConfig(
        n_order = 2, flux = LingXiaoFluid.FLUX_LINDE, limiter = LingXiaoFluid.LIMITER_MC3,
        cfl = 0.35, use_fofc = true,
    )

    p_i_sw = 0.5 * spec.beta_i
    p_e_sw = 0.5 * spec.beta_e
    p_tot_sw = p_i_sw + p_e_sw
    B_imf = (0.0, spec.imf_sign, 0.0)
    rho_b = spec.rho_body_frac
    pi_b = rho_b * spec.t_body_frac * p_i_sw
    pe_b = rho_b * spec.t_body_frac * p_e_sw
    ptot_b = pi_b + pe_b

    fluid = if model == "mhd_hybrid_pic"
        sw_p = SVector{9, Float64}(1.0, spec.u_sw, 0.0, 0.0, B_imf..., p_i_sw, p_e_sw)
        bd_p = SVector{9, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pi_b, pe_b)
        phys = LingXiaoFluid.MhdPhysics(
            LingXiaoFluid.MhdPeEq;
            gamma = 5.0 / 3.0, use_boris_simple = true, c_light = sc.c_code,
            rho_min = 1.0e-5, p_min = 1.0e-6, pe_min = 1.0e-6,
            use_b0 = true, b0_field = b0_model, body_state = bd_p, solar_wind = sw_p,
        )
        vary_bc = _CoupledShieldedBC(LingXiaoFluid.prim_to_cons_state(phys, sw_p), LingXiaoFluid.iBx(LingXiaoFluid.MhdPeEq), b0_model)
        fl = LingXiaoFluid.FluidSolver(fgrid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                f = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
                rho = rho_b + (1.0 - rho_b) * f
                ux = spec.u_sw * f
                dbx, dby, dbz = shielded_line_dipole_delta_B(x, y, spec.m_dip, B_imf, spec.r_shield_1, spec.r_shield_2)
                sc_p = rho_b * spec.t_body_frac + (1.0 - rho_b * spec.t_body_frac) * f
                SVector{9, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, p_i_sw * sc_p, p_e_sw * sc_p)
            end; is_primitive = true,
        )
        fl
    else
        sw_p = SVector{8, Float64}(1.0, spec.u_sw, 0.0, 0.0, B_imf..., p_tot_sw)
        bd_p = SVector{8, Float64}(rho_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ptot_b)
        phys = LingXiaoFluid.MhdPhysics(
            LingXiaoFluid.MhdEq;
            gamma = 5.0 / 3.0, use_boris_simple = true, c_light = sc.c_code,
            rho_min = 1.0e-5, p_min = 1.0e-6,
            use_b0 = true, b0_field = b0_model, body_state = bd_p, solar_wind = sw_p,
        )
        vary_bc = _CoupledShieldedBC(LingXiaoFluid.prim_to_cons_state(phys, sw_p), LingXiaoFluid.iBx(LingXiaoFluid.MhdEq), b0_model)
        fl = LingXiaoFluid.FluidSolver(fgrid, phys; solver_cfg = scfg, bc_cfg = bc_cfg, vary_bc_fn = vary_bc)
        LingXiaoFluid.init_state!(
            fl, (x, y, z) -> begin
                f = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
                rho = rho_b + (1.0 - rho_b) * f
                ux = spec.u_sw * f
                dbx, dby, dbz = shielded_line_dipole_delta_B(x, y, spec.m_dip, B_imf, spec.r_shield_1, spec.r_shield_2)
                sc_p = rho_b * spec.t_body_frac + (1.0 - rho_b * spec.t_body_frac) * f
                SVector{8, Float64}(rho, ux, 0.0, 0.0, dbx, dby, dbz, p_tot_sw * sc_p)
            end; is_primitive = true,
        )
        fl
    end

    scale = spec.R_mp_di / 10.0
    shapes = (BoxShape((-16.0 * scale, -10.0 * scale, -1.0), (-6.0 * scale, 10.0 * scale, 2.0)),)
    buf_w = 2.0 * scale
    blend_w = 1.5 * scale

    Eq = typeof(fluid).parameters[1]
    csim = if model == "mhd_hybrid_pic"
        vthi = sqrt(p_i_sw)
        sp = [
            SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (vthi, vthi, vthi), quiet_start = true),
        ]
        b0_pic = IntrinsicBField(
            LineDipoleB0((0.0, 0.0), (0.0, -spec.m_dip * sqrt(4π)); r_min = 0.5 * spec.R_body_di),
            nothing,
        )
        fbc_p = FieldBCConfig(
            lo = (PIC_BC_INFLOW, PIC_BC_OUTFLOW, PIC_BC_PERIODIC),
            hi = (PIC_BC_OUTFLOW, PIC_BC_OUTFLOW, PIC_BC_PERIODIC),
            body_mode = BODY_LINETIED,
        )
        pbc_p = ParticleBCConfig(
            lo = (PBC_OPEN, PBC_OPEN, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_OPEN, PBC_PERIODIC),
            absorb_at_body = true,
        )
        CoupledMhdPicSimulation(
            fluid, sp;
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, init_region_only = true, buffer_refresh_interval = 2),
            pic_solver_cfg = HybridSolverConfig(use_electron_pressure_eq = true, use_hall = true, electron_temperature = p_e_sw, rho_min_ohm = 0.1),
            intrinsic_field = b0_pic, field_bc = fbc_p, part_bc = pbc_p,
        )
    elseif model == "mhd_boltzx"
        vmax = 6.5
        CoupledMhdBoltzXSimulation(
            fluid;
            Nv = (4, 4, 4), v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
            P = 2, Pv = 2, Bx0 = 0.0, Te = p_e_sw,
            pic_shapes = shapes, buffer_width = buf_w,
            config = CouplingConfig(feedback_alpha = 0.5, blend_width = blend_w, subcycle_mode = :auto, n_subcycles = 2, buffer_refresh_interval = 2),
            sparse = false, adapt_sparse = false,
        )
    else
        throw(ArgumentError("Unsupported magnetosphere coupling model $model"))
    end

    dt_macro = 0.08
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt_macro))
    for _ in 1:nsteps
        dt_step = min(dt_macro, spec.t_end_wci - simulation_time(csim))
        dt_step > 0.0 || break
        step!(csim, dt_step)
    end

    xr, yr, ni = _fluid_extract_2d(fluid, LingXiaoFluid.iRho(Eq))
    ne = copy(ni)
    rhoq = zeros(Float64, nx, ny)
    _, _, bx1 = _fluid_extract_2d(fluid, LingXiaoFluid.iBx(Eq))
    _, _, by1 = _fluid_extract_2d(fluid, LingXiaoFluid.iBy(Eq))
    _, _, bz = _fluid_extract_2d(fluid, LingXiaoFluid.iBz(Eq))
    _, _, ux_raw = _fluid_extract_2d(fluid, LingXiaoFluid.iRhoUx(Eq))
    _, _, uy_raw = _fluid_extract_2d(fluid, LingXiaoFluid.iRhoUy(Eq))
    _, _, uz_raw = _fluid_extract_2d(fluid, LingXiaoFluid.iRhoUz(Eq))

    bx = copy(bx1)
    by = copy(by1)
    @inbounds for j in 1:ny, i in 1:nx
        b = b0_model(xr[i], yr[j], 0.0)
        bx[i, j] += Float64(b[1])
        by[i, j] += Float64(b[2])
    end
    inv_r = 1.0 ./ max.(ni, 1.0e-12)
    ux = ux_raw .* inv_r; uy = uy_raw .* inv_r; uz = uz_raw .* inv_r
    ex = -(uy .* bz .- uz .* by)
    ey = -(uz .* bx .- ux .* bz)
    ez = -(ux .* by .- uy .* bx)
    epar = zeros(Float64, nx, ny)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoCoupling.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => simulation_time(csim), "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(nsteps)], "t" => [simulation_time(csim)]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => simulation_time(csim)),
    )
end

function _run_one_coupling(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec
        _run_coupling_alfven_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_coupling_gem_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_coupling_magnetosphere_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoCoupling"))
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
                    _run_one_coupling(item)
                catch ex
                    @error "Coupling benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
                end
            end
        else
            _run_one_coupling(cfg)
        end
    finally
        GC.gc()
        AMReX.amrex_initialized() && AMReX.amrex_finalize()
    end
end

main()
