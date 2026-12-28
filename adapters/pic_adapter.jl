# ==============================================================================
# LingXiaoPIC.jl Adapter for LingXiaoBenchmarks.jl
# Supports: hybrid (HybridSimulation), implicit (ImplicitPICSimulation)
# ==============================================================================

using AMReX
using Krylov: Krylov # activates LingXiaoPICKrylovExt (implicit solver)
using LingXiaoBase
using LingXiaoPIC
using Random
using TOML

const FOUR_PI = 4.0 * π

_refresh_pic_moments!(sim::HybridSimulation) = sum_all_species_moments!(sim)
_refresh_pic_moments!(sim::ImplicitPICSimulation) = sum_implicit_species_moments!(sim)
_refresh_pic_moments!(sim::ExplicitPICSimulation) = sum_explicit_species_moments!(sim)

@inline function _inv_erf_approx(x::Float64)
    a = 0.147
    ln1mx2 = log(max(1.0 - x * x, 1.0e-30))
    t1 = 2.0 / (π * a) + 0.5 * ln1mx2
    return sign(x) * sqrt(max(0.0, sqrt(t1 * t1 - ln1mx2 / a) - t1))
end

@inline function _radical_inverse_base2(n::Int)
    val = 0.0
    inv_base = 0.5
    m = n
    while m > 0
        val += (m & 1) * inv_base
        m >>= 1
        inv_base *= 0.5
    end
    return val
end

function _apply_quiet_1d_maxwellian!(sp::PicParticles, grid::PICGrid, vth::Float64; v_shift::Float64 = 0.0)
    nx_p = sp.config.ppc[1]
    npairs = max(1, nx_p ÷ 2)
    u_pairs = [sqrt(2.0) * vth * _inv_erf_approx(clamp(_radical_inverse_base2(m), 1.0e-6, 1.0 - 1.0e-6)) for m in 1:npairs]
    rms = sqrt(sum(abs2, u_pairs) / length(u_pairs))
    rms > 0.0 && (u_pairs .*= (vth / rms))
    AMReX.each_particle_tile(sp.pc, 0) do pti
        np = Int(AMReX.num_particles(pti))
        upv = AMReX.real_vec(pti, iup_)
        vpv = AMReX.real_vec(pti, ivp_)
        wpv = AMReX.real_vec(pti, iwp_)
        @inbounds for p in 1:np
            idx_in_cell = (p - 1) % nx_p
            pair_idx = min(npairs, (idx_in_cell ÷ 2) + 1)
            sgn = (idx_in_cell % 2 == 0) ? 1.0 : -1.0
            upv[p] = v_shift + sgn * u_pairs[pair_idx]
            vpv[p] = 0.0
            wpv[p] = 0.0
        end
    end
    return nothing
end

function _pic_fourier_k1(xr::Vector{Float64}, vals::Vector{Float64}, k::Float64)
    n = length(xr)
    re = 0.0
    imv = 0.0
    @inbounds for i in 1:n
        re += vals[i] * cos(k * xr[i])
        imv += vals[i] * sin(k * xr[i])
    end
    return (2.0 / n) * re, (2.0 / n) * imv
end

function _pic_1d_avg_x(mat2d::AbstractMatrix{Float64})
    nx, ny = size(mat2d)
    out = Vector{Float64}(undef, nx)
    @inbounds for i in 1:nx
        s = 0.0
        for j in 1:ny
            s += mat2d[i, j]
        end
        out[i] = s / ny
    end
    return out
end

function _pic_node_to_cell_2d(mat::AbstractMatrix{<:Real})
    nx = size(mat, 1) - 1
    ny = size(mat, 2) - 1
    out = Matrix{Float64}(undef, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        out[i, j] = 0.25 * (
            Float64(mat[i, j]) + Float64(mat[i + 1, j]) +
                Float64(mat[i, j + 1]) + Float64(mat[i + 1, j + 1])
        )
    end
    return out
end

function _run_pic_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 32 : 64
    ny = 4
    Lx = 2π / spec.k_di
    dx = Lx / nx
    k = spec.k_di
    s = Float64(spec.handedness)
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vthe = thermal_speed_code(sc, spec.beta_e; species = :electron)

    is_impl = (model == "implicit")
    w_pol = 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s)
    u_fac = -k / w_pol

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (Lx, ny * dx, 0.5 * dx),
            is_periodic = (true, true, true),
        ),
    )

    ppc = spec.profile === :smoke ? (4, 2, 1) : (8, 4, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 80,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.3,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, units = NormalizedUnits())
    else
        Te_code = 0.5 * spec.beta_e * sc.B^2
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 6, auto_subcycle = true,
            use_predictor_corrector = true, use_hall = true,
            electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.gamma, use_upwind = false,
            smooth_moments = true, n_smooth_moments = 1, coef_smooth_moments = 0.3,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, units = NormalizedUnits())
    end

    by_fn(x) = spec.amp * sc.B * cos(k * x)
    bz_fn(x) = -s * spec.amp * sc.B * sin(k * x)
    init_particles_maxwellian!(
        sim.species[1], grid;
        u_bulk_fn = (x, y, z) -> (0.0, sc.U * u_fac * (by_fn(x) / sc.B), sc.U * u_fac * (bz_fn(x) / sc.B)),
        rng = MersenneTwister(101),
    )
    if is_impl
        # Electron Hall + bulk drift from J = (c/4pi) curl(B) => ue = ui - J/(e*n)
        # In Gaussian units with q_i = 1, n = 1/(4pi): J/(n) = c * curl(B)
        init_particles_maxwellian!(
            sim.species[2], grid;
            u_bulk_fn = (x, y, z) -> begin
                by = by_fn(x)
                bz = bz_fn(x)
                # curl(B) = (0, -dBz/dx, dBy/dx); dBz/dx = -s*k*amp*B*cos, dBy/dx = -k*amp*B*sin
                jy_over_n = s * k * spec.amp * sc.B * cos(k * x)
                jz_over_n = -k * spec.amp * sc.B * sin(k * x)
                uy_i = sc.U * u_fac * (by / sc.B)
                uz_i = sc.U * u_fac * (bz / sc.B)
                (0.0, uy_i - jy_over_n, uz_i - jz_over_n)
            end,
            rng = MersenneTwister(102),
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> (sc.B, by_fn(x), bz_fn(x)),
            E_fn = (x, y, z) -> begin
                # E = -u x B0 = (0, -u_z B0, u_y B0) / c (c = 1)
                uy = sc.U * u_fac * (by_fn(x) / sc.B)
                uz = sc.U * u_fac * (bz_fn(x) / sc.B)
                (0.0, -uz * sc.B, uy * sc.B)
            end,
        )
    else
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (sc.B, by_fn(x), bz_fn(x)))
    end

    dt_wci = spec isa CircularAlfvenSpec ? 0.1 : 0.04
    dt_code = dt_wci * sc.T
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 50))

    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        (xr_c, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
        by_norm = _pic_1d_avg_x(Float64.(by_2d)) ./ sc.B
        re, imv = _pic_fourier_k1(collect(xr_c), by_norm, k)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end

    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    (xr_c, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
    (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    ni_v = _pic_1d_avg_x(_pic_node_to_cell_2d(rho_2d)) ./ (sc.n * sc.m_i)
    by_v = _pic_1d_avg_x(Float64.(by_2d)) ./ sc.B
    bz_v = _pic_1d_avg_x(Float64.(bz_2d)) ./ sc.B
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_c)),
        fields = Dict{String, Array{Float64}}("ni" => ni_v, "by" => by_v, "bz" => bz_v),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_iaw_1d(spec::IawLandauSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 32 : 48
    ny = 2
    Lx = 2π / spec.k_di
    dx = Lx / nx
    k = spec.k_di
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    beta_e = spec.Te_over_Ti * spec.beta_i
    vthe = thermal_speed_code(sc, beta_e; species = :electron)
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (Lx, ny * dx, 0.5 * dx),
            is_periodic = (true, true, true),
        ),
    )
    ppc = spec.profile === :smoke ? (128, 1, 1) : (256, 1, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 80,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.5,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, units = NormalizedUnits())
    else
        Te_code = 0.5 * beta_e * sc.B^2
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 2, use_predictor_corrector = true,
            use_hall = false, electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.electron_gamma, rho_min_ohm = 0.0,
            smooth_moments = true, n_smooth_moments = 2, coef_smooth_moments = 0.5,
            smooth_E = true, n_smooth_E = 2,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, units = NormalizedUnits())
    end

    dens_fn(x, y, z) = sc.n * sc.m_i * (1.0 + spec.amp * cos(k * x))
    init_particles_maxwellian!(sim.species[1], grid; density_fn = dens_fn, rng = MersenneTwister(201))
    _apply_quiet_1d_maxwellian!(sim.species[1], grid, vthi)
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> sc.n * sc.m_e * (1.0 + spec.amp * cos(k * x)),
            rng = MersenneTwister(202),
        )
        _apply_quiet_1d_maxwellian!(sim.species[2], grid, vthe)
        # Initial ambipolar E_x = -(grad P_e) / (e * n_e) for isothermal electrons:
        # P_e = n * T_e => dP_e/dx = T_e * dn/dx = -(amp * k * sin(kx)) * n0 * T_e
        # In Gaussian units with q_e = -1, T_e = 0.5 * beta_e * B^2 (since n = 1/(4pi)):
        Te_code = 0.5 * beta_e * sc.B^2
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
            E_fn = (x, y, z) -> ((Te_code * spec.amp * k * sin(k * x)) / (1.0 + spec.amp * cos(k * x)), 0.0, 0.0),
        )
    else
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
        _refresh_pic_moments!(sim)
    end

    dt_wci = 0.08
    dt_code = dt_wci * sc.T
    nsteps = max(4, ceil(Int, (spec.t_end_wci * sc.T) / dt_code))
    diag_every = max(1, fld(nsteps, 60))

    t_arr = Float64[]
    step_arr = Float64[]
    nre_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        _refresh_pic_moments!(sim)
        (xr_n, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
        ni_norm = _pic_1d_avg_x(Float64.(rho_2d))[1:nx] ./ (sc.n * sc.m_i)
        re, _ = _pic_fourier_k1(collect(xr_n[1:nx]), ni_norm .- 1.0, k)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(nre_arr, re)
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end

    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    (xr_n, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    ni_v = _pic_1d_avg_x(_pic_node_to_cell_2d(rho_2d)) ./ (sc.n * sc.m_i)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :iaw_landau_1d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T,
            "wall_s" => wall_s, "electron_gamma" => spec.electron_gamma,
        ),
        coords = Dict("x" => collect(Float64, xr_n[1:nx])),
        fields = Dict{String, Array{Float64}}("ni" => ni_v),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "n_k1_re" => nre_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_pcai_1d(spec::PcaiSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 32 : 64
    ny = 2
    Lx = 2π / spec.k_di
    dx = Lx / nx
    vthi_par = thermal_speed_code(sc, spec.beta_par_i; species = :ion)
    vthi_perp = vthi_par * sqrt(spec.anisotropy)
    vthe = thermal_speed_code(sc, spec.beta_e; species = :electron)
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (Lx, ny * dx, 0.5 * dx),
            is_periodic = (true, true, true),
        ),
    )
    ppc = spec.profile === :smoke ? (64, 1, 1) : (250, 1, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi_par, vthi_perp, vthi_perp), quiet_start = false,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = false,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 80,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.3,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, units = NormalizedUnits())
    else
        Te_code = 0.5 * spec.beta_e * sc.B^2
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 4, use_predictor_corrector = true,
            use_hall = true, electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.electron_gamma, use_upwind = true, upwind_limiter_theta = 1.5,
            smooth_moments = true, n_smooth_moments = 1,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, units = NormalizedUnits())
    end

    init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(301))
    if is_impl
        init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(302))
        init_implicit_fields!(sim; B_fn = (x, y, z) -> (sc.B, 0.0, 0.0))
    else
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (sc.B, 0.0, 0.0))
    end

    dt_wci = 0.04
    dt_code = dt_wci * sc.T
    nsteps = max(4, ceil(Int, (spec.t_end_wci * sc.T) / dt_code))
    diag_every = max(1, fld(nsteps, 60))

    t_arr = Float64[]
    step_arr = Float64[]
    wb_arr = Float64[]
    anis_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        _refresh_pic_moments!(sim)
        (_, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
        (_, _), bz_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
        wb = 0.5 * sum(Float64.(by_2d) .^ 2 .+ Float64.(bz_2d) .^ 2) / (length(by_2d) * sc.B^2)
        (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
        (_, _), mx_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iMx_)
        (_, _), my_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iMy_)
        (_, _), mz_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iMz_)
        (_, _), pxx_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPxx_)
        (_, _), pyy_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPyy_)
        (_, _), pzz_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPzz_)
        inv_r = 1.0 ./ max.(Float64.(rho_2d), 1.0e-30)
        p_par = sum(Float64.(pxx_2d) .- Float64.(mx_2d) .^ 2 .* inv_r)
        p_perp = 0.5 * sum(
            (Float64.(pyy_2d) .- Float64.(my_2d) .^ 2 .* inv_r) .+
                (Float64.(pzz_2d) .- Float64.(mz_2d) .^ 2 .* inv_r),
        )
        anis = p_perp / max(p_par, 1.0e-30)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(wb_arr, wb)
        push!(anis_arr, anis)
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end

    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    (xr_n, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    ni_v = _pic_1d_avg_x(_pic_node_to_cell_2d(rho_2d)) ./ (sc.n * sc.m_i)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :pcai_1d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_n[1:nx])),
        fields = Dict{String, Array{Float64}}("ni" => ni_v),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "W_Bperp" => wb_arr, "Tperp_Tpar" => anis_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_brio_wu_1d(spec::BrioWuShockSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 160 : 320
    ny = 2
    L = spec.L_di
    dx = L / nx
    x0 = spec.x0_frac * L

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (L, ny * dx, 0.5 * dx),
            is_periodic = (false, true, true),
        ),
    )
    fbc = FieldBCConfig(
        lo = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
    )
    pbc = ParticleBCConfig(
        lo = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC),
        hi = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC),
    )
    ppc = spec.profile === :smoke ? (16, 2, 1) : (32, 2, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (0.0, 0.0, 0.0), quiet_start = true,
    )
    # Left p_L = 1, Right p_R = 0.1; use electron pressure Te_L = 0.5*P/n, ion thermal speed from (1-Te_frac)*P/n
    Te_code = spec.Te_frac * spec.p_L * sc.P / sc.n
    hcfg = HybridSolverConfig(
        use_rk4 = true, n_subcycle = 4, auto_subcycle = true,
        use_predictor_corrector = true, use_hall = true,
        electron_temperature = Te_code, electron_density0 = sc.n,
        electron_gamma = spec.gamma, use_upwind = true, upwind_limiter_theta = 1.5,
        smooth_moments = true, n_smooth_moments = 1, coef_smooth_moments = 0.3,
    )
    sim = HybridSimulation(grid, [sp_i]; solver_cfg = hcfg, field_bc = fbc, part_bc = pbc, units = NormalizedUnits())

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> (x < x0 ? spec.rho_L : spec.rho_R) * sc.n * sc.m_i,
        u_th_fn = (x, y, z) -> begin
            rho_loc = x < x0 ? spec.rho_L : spec.rho_R
            p_i_loc = (1.0 - spec.Te_frac) * (x < x0 ? spec.p_L : spec.p_R) * sc.P
            vth = sqrt(p_i_loc / (rho_loc * sc.n * sc.m_i))
            (vth, vth, vth)
        end,
        rng = MersenneTwister(401),
    )
    init_hybrid_fields!(
        sim;
        B_fn = (x, y, z) -> (spec.Bx * sc.B, (x < x0 ? spec.By_L : spec.By_R) * sc.B, 0.0),
    )

    t_end_wci = spec.t_end_frac * L
    dt_wci = 0.04
    dt_code = dt_wci * sc.T
    nsteps = max(4, ceil(Int, (t_end_wci * sc.T) / dt_code))
    for _ in 1:nsteps
        step_hybrid!(sim, dt_code)
    end
    _refresh_pic_moments!(sim)
    (xr_c, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), mx_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iMx_)
    (_, _), pxx_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPxx_)
    (_, _), pyy_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPyy_)
    (_, _), pzz_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iPzz_)

    _node_to_cell_x(v) = Float64[i == 1 ? v[2] : (i == nx ? v[nx] : 0.5 * (v[i] + v[i + 1])) for i in 1:nx]
    ni_n = _node_to_cell_x(_pic_1d_avg_x(Float64.(rho_2d)))
    mx_n = _node_to_cell_x(_pic_1d_avg_x(Float64.(mx_2d)))
    pxx_n = _node_to_cell_x(_pic_1d_avg_x(Float64.(pxx_2d)))
    pyy_n = _node_to_cell_x(_pic_1d_avg_x(Float64.(pyy_2d)))
    pzz_n = _node_to_cell_x(_pic_1d_avg_x(Float64.(pzz_2d)))
    p_i = (pxx_n .+ pyy_n .+ pzz_n .- mx_n .^ 2 ./ max.(ni_n, 1.0e-30)) ./ 3.0
    ni = ni_n ./ (sc.n * sc.m_i)
    ux = (mx_n ./ max.(ni_n, 1.0e-30)) ./ sc.U
    by = _pic_1d_avg_x(Float64.(by_2d)) ./ sc.B
    p = (p_i .+ Te_code .* (ni .* sc.n)) ./ sc.P
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :brio_wu_1d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_c)),
        fields = Dict{String, Array{Float64}}("ni" => ni, "ux" => ux, "by" => by, "p" => p),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _pic_gem_flux(bx::Matrix{Float64}, yr::Vector{Float64})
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

function _run_pic_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 48 : 96
    ny = spec.profile === :smoke ? 24 : 48
    dx = spec.Lx_di / nx
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (-0.5 * spec.Lx_di, -0.5 * spec.Ly_di, -0.5 * dx),
            prob_hi = (0.5 * spec.Lx_di, 0.5 * spec.Ly_di, 0.5 * dx),
            is_periodic = (true, false, true),
        ),
    )
    fbc = FieldBCConfig(
        lo = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
        hi = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
    )
    pbc = ParticleBCConfig(
        lo = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
        hi = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
    )
    eq_c = harris_sheet_equilibrium(0.0, 0.0, spec)
    vthi = sqrt(eq_c.Ti * sc.P / (sc.n * sc.m_i))
    vthe = sqrt(eq_c.Te * sc.P / (sc.n * sc.m_e))
    ppc = spec.profile === :smoke ? (4, 4, 1) : (8, 8, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 80,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.3,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, field_bc = fbc, part_bc = pbc, units = NormalizedUnits())
    else
        Te_code = eq_c.Te * sc.P / sc.n
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 8, auto_subcycle = true,
            use_predictor_corrector = true, use_hall = true,
            electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = 1.0, rho_min_ohm = 0.05 * sc.n,
            smooth_moments = true, n_smooth_moments = 2,
            use_upwind = true, upwind_limiter_theta = 1.5,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, field_bc = fbc, part_bc = pbc, units = NormalizedUnits())
    end

    f_i = spec.Ti_over_Te / (1.0 + spec.Ti_over_Te)
    f_e = -1.0 / (1.0 + spec.Ti_over_Te)
    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> harris_sheet_equilibrium(x, y, spec).n * sc.n * sc.m_i,
        u_bulk_fn = (x, y, z) -> begin
            eq = harris_sheet_equilibrium(x, y, spec)
            (0.0, 0.0, sc.U * f_i * eq.Jz / eq.n)
        end,
        rng = MersenneTwister(501),
    )
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> harris_sheet_equilibrium(x, y, spec).n * sc.n * sc.m_e,
            u_bulk_fn = (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                (0.0, 0.0, sc.U * f_e * eq.Jz / eq.n)
            end,
            rng = MersenneTwister(502),
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                (eq.Bx * sc.B, eq.By * sc.B, 0.0)
            end,
        )
    else
        init_hybrid_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                eq = harris_sheet_equilibrium(x, y, spec)
                (eq.Bx * sc.B, eq.By * sc.B, 0.0)
            end,
        )
    end

    dt_wci = 0.04
    dt_code = dt_wci * sc.T
    nsteps = max(4, ceil(Int, (spec.t_end_wci * sc.T) / dt_code))
    diag_every = max(1, fld(nsteps, 25))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        (xr_c, yr_c), bx_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 1)
        psi = _pic_gem_flux(Float64.(bx_2d) ./ sc.B, collect(yr_c))
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end

    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    _refresh_pic_moments!(sim)
    (xr_c, yr_c), bx_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 1)
    (_, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
    (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    ni = _pic_node_to_cell_2d(rho_2d) ./ (sc.n * sc.m_i)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_c), "y" => collect(Float64, yr_c)),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni,
            "bx" => Float64.(bx_2d) ./ sc.B,
            "by" => Float64.(by_2d) ./ sc.B,
            "bz" => Float64.(bz_2d) ./ sc.B,
        ),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 48 : 96
    ny = spec.profile === :smoke ? 24 : 48
    dx = spec.Lx_di / nx
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (-0.5 * spec.Lx_di, -0.5 * spec.Ly_di, -0.5 * dx),
            prob_hi = (0.5 * spec.Lx_di, 0.5 * spec.Ly_di, 0.5 * dx),
            is_periodic = (true, false, true),
        ),
    )
    fbc = FieldBCConfig(
        lo = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
        hi = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
    )
    pbc = ParticleBCConfig(
        lo = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
        hi = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
    )
    eq_c = force_free_equilibrium(0.0, 0.0, spec)
    vthi = sqrt(eq_c.Ti * sc.P / (sc.n * sc.m_i))
    vthe = sqrt(eq_c.Te * sc.P / (sc.n * sc.m_e))
    ppc = spec.profile === :smoke ? (4, 4, 1) : (10, 10, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi, vthi, vthi), quiet_start = !is_impl,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = false,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 200,
            smooth_E = false,
            correct_divE = true,
            divE_method = :center_mm,
            divE_rho_theta = 0.51,
            n_divE_iter = spec.profile === :smoke ? 3 : 5,
            divE_tol = 1.0e-2,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, field_bc = fbc, part_bc = pbc, units = NormalizedUnits())
    else
        Te_code = eq_c.Te * sc.P / sc.n
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 8, auto_subcycle = true,
            use_predictor_corrector = true, use_hall = true,
            eta_resistivity = 0.0, eta_hyper = 0.0,
            electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.electron_gamma, rho_min_ohm = 0.05 * sc.n,
            smooth_moments = true, n_smooth_moments = 2,
            use_upwind = true, upwind_limiter_theta = 1.5, upwind_whistler_coef = 0.0,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, field_bc = fbc, part_bc = pbc, units = NormalizedUnits())
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> spec.n0 * sc.n * sc.m_i,
        u_bulk_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        rng = MersenneTwister(601),
        random_pos = is_impl,
    )
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> spec.n0 * sc.n * sc.m_e,
            u_bulk_fn = (x, y, z) -> begin
                eq = force_free_equilibrium(x, y, spec)
                (-sc.U * eq.Jx / eq.n, 0.0, -sc.U * eq.Jz / eq.n)
            end,
            rng = MersenneTwister(602),
            random_pos = true,
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                eq = force_free_equilibrium(x, y, spec)
                (eq.Bx * sc.B, eq.By * sc.B, eq.Bz * sc.B)
            end,
        )
    else
        init_hybrid_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                eq = force_free_equilibrium(x, y, spec)
                (eq.Bx * sc.B, eq.By * sc.B, eq.Bz * sc.B)
            end,
        )
    end

    dt_wci = 0.025
    dt_code = dt_wci * sc.T
    nsteps = max(4, ceil(Int, (spec.t_end_wci * sc.T) / dt_code))
    n_samples = spec.profile === :smoke ? 25 : 60
    diag_every = max(1, fld(nsteps, n_samples))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        (xr_c, yr_c), bx_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 1)
        psi = _pic_gem_flux(Float64.(bx_2d) ./ sc.B, collect(yr_c))
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end

    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    _refresh_pic_moments!(sim)
    (xr_c, yr_c), bx_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 1)
    (_, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
    (_, _), ez_n = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)
    ez_c = _pic_node_to_cell_2d(ez_n)
    (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    rho_c = _pic_node_to_cell_2d(rho_2d)
    ni = rho_c ./ (sc.n * sc.m_i)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_c), "y" => collect(Float64, yr_c)),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni,
            "bx" => Float64.(bx_2d) ./ sc.B,
            "by" => Float64.(by_2d) ./ sc.B,
            "bz" => Float64.(bz_2d) ./ sc.B,
            "ez" => Float64.(ez_c) ./ sc.E,
        ),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    dx = spec.profile === :smoke ? 2.0 : 0.8
    nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx)
    ny = round(Int, (2.0 * spec.y_half_di) / dx)
    is_impl = (model == "implicit")
    dt_wci = 0.024
    dt_code = dt_wci * sc.T
    nsteps = max(4, round(Int, spec.t_end_wci / dt_wci))

    B_imf_vec = (0.0, spec.imf_sign * sc.B, 0.0)
    u_sw = spec.u_sw * sc.U
    E_sw_z = -spec.imf_sign * u_sw * sc.B
    E_sw_vec = (0.0, 0.0, E_sw_z)
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vthe = thermal_speed_code(sc, spec.beta_e; species = :electron)
    m_dip = spec.m_dip * sc.B

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (spec.x_lo_di, -spec.y_half_di, -0.5 * dx),
            prob_hi = (spec.x_hi_di, spec.y_half_di, 0.5 * dx),
            is_periodic = (false, false, true),
            max_grid_size = 64,
            n_ghost = 2,
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = spec.R_body_di,
            body_field_bc = BODY_LINETIED,
        ),
    )

    ppc = spec.profile === :smoke ? (2, 2, 1) : (4, 4, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    b0_model = LineDipoleB0((0.0, 0.0), (0.0, -m_dip); r_min = 0.5 * spec.R_body_di)
    fbc = FieldBCConfig(
        lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
        fixed_B_lo = (B_imf_vec, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_E_lo = (E_sw_vec, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        body_mode = BODY_LINETIED, B_body = (0.0, 0.0, 0.0),
    )
    pbc = ParticleBCConfig(
        lo = (PBC_INFLOW, PBC_OPEN, PBC_PERIODIC),
        hi = (PBC_OUTFLOW, PBC_OPEN, PBC_PERIODIC),
        absorb_at_body = !is_impl,
        body_mode = is_impl ? BODY_PBC_LOGICAL_SHEATH : BODY_PBC_ABSORB,
        pair_couple_bc = is_impl,
    )
    inflow_cfg = LingXiaoPIC.inflow_bc_from_species(species, pbc)

    T_i_code = 0.5 * spec.beta_i * sc.B^2
    T_e_code = 0.5 * spec.beta_e * sc.B^2
    body_reservoir = BodyReservoirConfig(
        r_min = spec.R_body_di, r_max = 4.8, taper_width = 0.8,
        n_floor = spec.rho_body_frac * sc.n,
        T_ion = spec.t_body_frac * T_i_code,
        T_elec = spec.t_body_frac * T_e_code,
        ppc_target = 4,
        tau_neutralize = is_impl ? 4.0 * dt_code : 0.0,
        tau_cool = is_impl ? 10.0 * dt_code : 0.0,
        cool_species = :electrons,
        use_ExB_drift = true,
    )

    sim = if is_impl
        sheath_cfg = LogicalSheathConfig(
            n_theta = 1, n_phi = 24, reflected_bc = :specular,
            T_cold_e = spec.t_body_frac * T_e_code, min_electrons_per_patch = 2, deposit_current = true,
        )
        body_collar = BodyCollarConfig(
            r_min = spec.R_body_di, r_max = spec.R_collar_di, taper_width = 1.6,
            sigma_par = 4.0 / (FOUR_PI * dt_code), sigma_perp = 0.0,
            taper_theta = true, theta_inner = 1.0, deadbeat_cap = true, max_damping = 0.95, mask_divE = true,
        )
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-5, max_iter = 80,
            nl_tol = 5.0e-4, nl_max_iter = 6,
            smooth_E = true, n_smooth_E = 2, coef_smooth_E = 0.5,
            ratio_div_c2c = 0.1,
        )
        ImplicitPICSimulation(
            grid, species;
            solver_cfg = icfg, field_bc = fbc, part_bc = pbc,
            units = NormalizedUnits(), intrinsic_field = b0_model,
            inflow_cfg = inflow_cfg, bc_rng = MersenneTwister(202),
            sheath_cfg = sheath_cfg, body_reservoir = body_reservoir, body_collar = body_collar,
        )
    else
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 8, auto_subcycle = true,
            use_predictor_corrector = true, use_hall = true,
            electron_temperature = T_e_code, electron_density0 = sc.n,
            electron_gamma = 5.0 / 3.0, rho_min_ohm = 0.10 * sc.n,
            use_upwind = true, upwind_limiter_theta = 1.5,
            smooth_moments = true, n_smooth_moments = 1, coef_smooth_moments = 0.3,
        )
        HybridSimulation(
            grid, species;
            solver_cfg = hcfg, field_bc = fbc, part_bc = pbc,
            units = NormalizedUnits(), intrinsic_field = b0_model,
            inflow_cfg = inflow_cfg, bc_rng = MersenneTwister(202),
            body_reservoir = body_reservoir,
        )
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> begin
            f = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
            (spec.rho_body_frac + (1.0 - spec.rho_body_frac) * f) * sc.n * sc.m_i
        end,
        u_bulk_fn = (x, y, z) -> (u_sw * magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width), 0.0, 0.0),
        rng = MersenneTwister(101), random_pos = false,
    )
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> begin
                f = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
                (spec.rho_body_frac + (1.0 - spec.rho_body_frac) * f) * sc.n * sc.m_e
            end,
            u_bulk_fn = (x, y, z) -> (u_sw * magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width), 0.0, 0.0),
            rng = MersenneTwister(102), random_pos = false,
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> shielded_line_dipole_delta_B(x, y, m_dip, B_imf_vec, spec.r_shield_1, spec.r_shield_2),
            E_fn = (x, y, z) -> (0.0, 0.0, E_sw_z * magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)),
        )
    else
        init_hybrid_fields!(
            sim;
            B_fn = (x, y, z) -> shielded_line_dipole_delta_B(x, y, m_dip, B_imf_vec, spec.r_shield_1, spec.r_shield_2),
            E_fn = (x, y, z) -> (0.0, 0.0, E_sw_z * magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)),
        )
    end

    for _ in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
    end

    _refresh_pic_moments!(sim)
    (xr_n, yr_n), rho_i = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), ex_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    (_, _), ey_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 2)
    (_, _), ez_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)
    b_tot_mf = lorentz_node_B(sim)[1]
    (_, _), bx_2d = extract_level_grid_data(grid, b_tot_mf; comp = 1)
    (_, _), by_2d = extract_level_grid_data(grid, b_tot_mf; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, b_tot_mf; comp = 3)

    ni = Float64.(rho_i) ./ (sc.n * sc.m_i)
    ne = if is_impl
        (_, _), rho_e = extract_level_grid_data(grid, sim.node_plasma[2][1]; comp = iRho_)
        Float64.(rho_e) ./ (sc.n * sc.m_e)
    else
        copy(ni)
    end
    rhoq = ni .- ne
    bx = Float64.(bx_2d) ./ sc.B
    by = Float64.(by_2d) ./ sc.B
    bz = Float64.(bz_2d) ./ sc.B
    ex = Float64.(ex_2d) ./ sc.E
    ey = Float64.(ey_2d) ./ sc.E
    ez = Float64.(ez_2d) ./ sc.E
    epar = zeros(Float64, size(ni))
    inv_Esw = 1.0 / abs(spec.u_sw)
    @inbounds for j in eachindex(yr_n), i in eachindex(xr_n)
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end

    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => length(xr_n), "ny" => length(yr_n), "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_n), "y" => collect(Float64, yr_n)),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(nsteps)], "t" => [sim.time / sc.T]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 16 : 32
    ny = nx
    dx = spec.L_di / nx
    is_impl = (model == "implicit")
    dt_wci = is_impl ? 0.04 : 0.025
    dt_code = dt_wci * sc.T
    nsteps = max(4, round(Int, spec.t_end_wci / dt_wci))
    diag_every = max(1, fld(nsteps, 25))

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (spec.L_di, spec.L_di, 0.5 * dx),
            is_periodic = (true, true, true),
            max_grid_size = max(8, nx),
            n_ghost = 2,
        ),
    )
    ppc = spec.profile === :smoke ? (3, 3, 1) : (4, 4, 1)
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vthe = thermal_speed_code(sc, spec.beta_e; species = :electron)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 80,
            nl_tol = 5.0e-4, nl_max_iter = 6,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.5,
        )
        ImplicitPICSimulation(grid, species; solver_cfg = icfg, units = NormalizedUnits())
    else
        Te_code = 0.5 * spec.beta_e * sc.B^2
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 4, use_predictor_corrector = true,
            use_hall = true, electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.gamma, eta_resistivity = 0.0,
            smooth_moments = true, n_smooth_moments = 1, coef_smooth_moments = 0.3,
        )
        HybridSimulation(grid, species; solver_cfg = hcfg, units = NormalizedUnits())
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> sc.n * sc.m_i,
        u_bulk_fn = (x, y, z) -> begin
            ic = orszag_tang_ic(x, y, spec)
            (ic.ux * sc.U, ic.uy * sc.U, 0.0)
        end,
        rng = MersenneTwister(501), random_pos = false,
    )
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> sc.n * sc.m_e,
            u_bulk_fn = (x, y, z) -> begin
                ic = orszag_tang_ic(x, y, spec)
                uze = -(ic.Jz / ic.n) * sc.U
                (ic.ux * sc.U, ic.uy * sc.U, uze)
            end,
            rng = MersenneTwister(502), random_pos = false,
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                ic = orszag_tang_ic(x, y, spec)
                (ic.Bx * sc.B, ic.By * sc.B, ic.Bz * sc.B)
            end,
            E_fn = (x, y, z) -> begin
                ic = orszag_tang_ic(x, y, spec)
                uze = -ic.Jz / ic.n
                ex0 = -(ic.uy * ic.Bz - uze * ic.By) * sc.E
                ey0 = -(uze * ic.Bx - ic.ux * ic.Bz) * sc.E
                ez0 = -(ic.ux * ic.By - ic.uy * ic.Bx) * sc.E
                (ex0, ey0, ez0)
            end,
        )
    else
        init_hybrid_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                ic = orszag_tang_ic(x, y, spec)
                (ic.Bx * sc.B, ic.By * sc.B, ic.Bz * sc.B)
            end,
            E_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        )
    end

    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        ee = is_impl ? calc_E_energy(grid, sim.node_E) : 0.0
        push!(t_arr, sim.time / sc.T)
        push!(step_arr, Float64(istep))
        push!(etot_arr, (eb + ep + ee) / sc.P)
    end
    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    _refresh_pic_moments!(sim)
    (xr_c, yr_c), bx_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 1)
    (_, _), by_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
    (_, _), rho_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), ex_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    (_, _), ey_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 2)
    (_, _), ez_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)
    ni = _pic_node_to_cell_2d(rho_2d) ./ (sc.n * sc.m_i)
    ex_c = _pic_node_to_cell_2d(ex_2d) ./ sc.E
    ey_c = _pic_node_to_cell_2d(ey_2d) ./ sc.E
    ez_c = _pic_node_to_cell_2d(ez_2d) ./ sc.E
    bx = Float64.(bx_2d) ./ sc.B
    by = Float64.(by_2d) ./ sc.B
    bz = Float64.(bz_2d) ./ sc.B
    epar = zeros(Float64, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? (ex_c[i, j] * bx[i, j] + ey_c[i, j] * by[i, j] + ez_c[i, j] * bz[i, j]) / bm : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_c), "y" => collect(Float64, yr_c)),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_pic_landau_1d(spec::LandauDamping1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 24 : 48
    ny = 4
    vth = spec.vth_over_c
    k_code = spec.k_ld / vth
    Lx_code = 2π / k_code
    dx = Lx_code / nx
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (Lx_code, ny * dx, 0.5 * dx),
            is_periodic = (true, true, true),
            max_grid_size = max(16, nx),
        ),
    )
    n0_code = 1.0 / FOUR_PI
    ppc_e = spec.profile === :smoke ? (128, 2, 1) : (256, 2, 1)
    ppc_i = (4, 2, 1)
    sp_e = SpeciesConfig(
        name = "e-", charge = -1.0, mass = 1.0, ppc = ppc_e,
        density = n0_code, u_th = (vth, 0.0, 0.0), quiet_start = true,
    )
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = spec.mi_me, ppc = ppc_i,
        density = n0_code * spec.mi_me, u_th = (0.0, 0.0, 0.0), quiet_start = true,
    )

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-7, max_iter = 80,
            smooth_E = false,
        )
        ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = icfg, units = NormalizedUnits())
    else
        ecfg = ExplicitSolverConfig(n_subcycle = 4, use_predictor_corrector = true, smooth_current = false)
        ExplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = ecfg, units = NormalizedUnits())
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> n0_code * (1.0 + spec.amp * cos(k_code * x)),
        rng = MersenneTwister(601), random_pos = false,
    )
    _apply_quiet_1d_maxwellian!(sim.species[1], grid, vth)
    init_particles_maxwellian!(
        sim.species[2], grid;
        density_fn = (x, y, z) -> n0_code * spec.mi_me,
        rng = MersenneTwister(602), random_pos = false,
    )
    _apply_quiet_1d_maxwellian!(sim.species[2], grid, 0.0)

    E_fn = (x, y, z) -> (-(spec.amp / k_code) * sin(k_code * x), 0.0, 0.0)
    if is_impl
        init_implicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = E_fn)
    else
        init_explicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = E_fn)
    end

    dt = if is_impl
        0.05
    else
        min(0.05, 0.35 * dx / sqrt(2.0))
    end
    nsteps = max(4, round(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))

    t_arr = Float64[]
    step_arr = Float64[]
    ex_k1_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    Ly_code = ny * dx
    function _rec!(istep::Int)
        (xr_n, _), ex_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
        ex_v = _pic_1d_avg_x(Float64.(ex_2d))[1:nx] ./ vth
        _, im_sin = _pic_fourier_k1(collect(Float64, xr_n[1:nx]), ex_v, k_code)
        ee = calc_E_energy(grid, sim.node_E)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        push!(t_arr, sim.time)
        push!(step_arr, Float64(istep))
        push!(ex_k1_arr, im_sin)
        push!(we_arr, ee / (vth^3 * Ly_code))
        push!(etot_arr, (ee + eb + ep) / (vth^3 * Ly_code))
    end
    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt)
        else
            step_explicit_pic!(sim, dt)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    _refresh_pic_moments!(sim)
    (xr_n, _), ex_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    ex_f = _pic_1d_avg_x(Float64.(ex_2d))[1:nx] ./ vth
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :landau_damping_1d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_ld" => dx / vth, "n_steps" => nsteps, "t_final_wpe" => sim.time, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_n[1:nx]) ./ vth),
        fields = Dict{String, Array{Float64}}("ex" => ex_f),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "Ex_k1_re" => ex_k1_arr, "W_E" => we_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.time),
    )
end

function _run_pic_two_stream_1d(spec::TwoStream1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 24 : 48
    ny = 4
    scale_v = spec.v0_over_c / spec.v0
    v0_code = spec.v0_over_c
    vth_code = spec.vth * scale_v
    k_code = spec.k_norm / scale_v
    Lx_code = 2π / k_code
    dx = Lx_code / nx
    is_impl = (model == "implicit")

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (0.0, 0.0, -0.5 * dx),
            prob_hi = (Lx_code, ny * dx, 0.5 * dx),
            is_periodic = (true, true, true),
            max_grid_size = max(16, nx),
        ),
    )
    n0_code = 1.0 / FOUR_PI
    ppc_b = spec.profile === :smoke ? (24, 2, 1) : (48, 2, 1)
    ppc_i = (4, 2, 1)
    sp_p = SpeciesConfig(
        name = "e+_beam", charge = -1.0, mass = 1.0, ppc = ppc_b,
        density = 0.5 * n0_code, u_bulk = (v0_code, 0.0, 0.0), u_th = (vth_code, 0.0, 0.0), quiet_start = true,
    )
    sp_m = SpeciesConfig(
        name = "e-_beam", charge = -1.0, mass = 1.0, ppc = ppc_b,
        density = 0.5 * n0_code, u_bulk = (-v0_code, 0.0, 0.0), u_th = (vth_code, 0.0, 0.0), quiet_start = true,
    )
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = spec.mi_me, ppc = ppc_i,
        density = n0_code * spec.mi_me, u_th = (0.0, 0.0, 0.0), quiet_start = true,
    )

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-7, max_iter = 80,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.5,
        )
        ImplicitPICSimulation(grid, [sp_p, sp_m, sp_i]; solver_cfg = icfg, units = NormalizedUnits())
    else
        ecfg = ExplicitSolverConfig(n_subcycle = 4, use_predictor_corrector = true, smooth_current = true, n_smooth = 1)
        ExplicitPICSimulation(grid, [sp_p, sp_m, sp_i]; solver_cfg = ecfg, units = NormalizedUnits())
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> 0.5 * n0_code * (1.0 + spec.amp * cos(k_code * x)),
        rng = MersenneTwister(611), random_pos = false,
    )
    _apply_quiet_1d_maxwellian!(sim.species[1], grid, vth_code; v_shift = v0_code)
    init_particles_maxwellian!(
        sim.species[2], grid;
        density_fn = (x, y, z) -> 0.5 * n0_code * (1.0 + spec.amp * cos(k_code * x)),
        rng = MersenneTwister(612), random_pos = false,
    )
    _apply_quiet_1d_maxwellian!(sim.species[2], grid, vth_code; v_shift = -v0_code)
    init_particles_maxwellian!(
        sim.species[3], grid;
        density_fn = (x, y, z) -> n0_code * spec.mi_me,
        rng = MersenneTwister(613), random_pos = false,
    )
    _apply_quiet_1d_maxwellian!(sim.species[3], grid, 0.0)

    E_fn = (x, y, z) -> (-(spec.amp / k_code) * sin(k_code * x), 0.0, 0.0)
    if is_impl
        init_implicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = E_fn)
    else
        init_explicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = E_fn)
    end

    dt = if is_impl
        0.05
    else
        min(0.05, 0.35 * dx / sqrt(2.0))
    end
    nsteps = max(4, round(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))

    t_arr = Float64[]
    step_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    Ly_code = ny * dx
    # In Gaussian PIC n0 = 1/(4*pi), E_norm = sqrt(4*pi) * E_code / scale_v (Wait: Gaussian Poisson dEx/dx = -(n - n0)/(1/(4pi))*... actually dEx/dx = -4*pi*(n - n0)/1 = -(ne - n0) because 4*pi * n0 = 1 => dEx_code/dx_code = -alpha cos(k_code x), so E_norm = E_code / scale_v, and W_E_norm = 0.5 * int E_norm^2 dx_norm = 0.5 * int (E_code/scale_v)^2 (dx_code * scale_v) = (FOUR_PI / scale_v^3) * (calc_E_energy / Ly_code)!)
    en_scale = FOUR_PI / (scale_v^3 * Ly_code)
    function _rec!(istep::Int)
        ee = calc_E_energy(grid, sim.node_E)
        eb = calc_B_energy(grid, sim.center_B)
        ep = sim.total_plasma_energy
        push!(t_arr, sim.time)
        push!(step_arr, Float64(istep))
        push!(we_arr, ee * en_scale)
        push!(etot_arr, (ee + eb + ep) * en_scale)
    end
    _rec!(0)
    for st in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt)
        else
            step_explicit_pic!(sim, dt)
        end
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :two_stream_1d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_norm" => dx / scale_v, "n_steps" => nsteps, "t_final_wpe" => sim.time, "wall_s" => wall_s),
        coords = Dict{String, Vector{Float64}}(),
        fields = Dict{String, Array{Float64}}(),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "W_E" => we_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.time),
    )
end

function _run_pic_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:pic_gaussian; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 32 : 60
    ny = spec.profile === :smoke ? 20 : 40
    dx = (spec.x_hi_di - spec.x_lo_di) / nx
    is_impl = (model == "implicit")
    dt_wci = 0.02
    dt_code = dt_wci * sc.T
    nsteps = max(4, round(Int, spec.t_end_wci / dt_wci))

    B_imf_vec = (spec.B_imf_x * sc.B, spec.B_imf_y * sc.B, spec.B_imf_z * sc.B)
    u_sw = spec.u_sw * sc.U
    E_sw_vec = (0.0, u_sw * B_imf_vec[3], -u_sw * B_imf_vec[2])
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vthe = thermal_speed_code(sc, spec.beta_e; species = :electron)

    grid = PICGrid(
        GridConfig(
            n_cells = (nx, ny, 1),
            prob_lo = (spec.x_lo_di, -spec.y_half_di, -0.5 * dx),
            prob_hi = (spec.x_hi_di, spec.y_half_di, 0.5 * dx),
            is_periodic = (false, false, true),
            max_grid_size = 64,
            n_ghost = 2,
            use_body = true,
            body_center = (spec.x_body_di, spec.y_body_di, 0.0),
            body_radius = spec.R_body_di,
            body_field_bc = BODY_INSULATING,
        ),
    )
    ppc = spec.profile === :smoke ? (2, 2, 1) : (4, 4, 1)
    sp_i = SpeciesConfig(
        name = "H+", charge = 1.0, mass = sc.m_i, ppc = ppc,
        density = sc.n * sc.m_i, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthi, vthi, vthi), quiet_start = true,
    )
    species = if is_impl
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = sc.m_e, ppc = ppc,
            density = sc.n * sc.m_e, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        [sp_i, sp_e]
    else
        [sp_i]
    end

    fbc = FieldBCConfig(
        lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
        fixed_B_lo = (B_imf_vec, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_E_lo = (E_sw_vec, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        body_mode = BODY_INSULATING, B_body = B_imf_vec,
    )
    pbc = ParticleBCConfig(
        lo = (PBC_INFLOW, PBC_OPEN, PBC_PERIODIC),
        hi = (PBC_OUTFLOW, PBC_OPEN, PBC_PERIODIC),
        absorb_at_body = true,
        body_mode = BODY_PBC_ABSORB,
    )
    inflow_cfg = LingXiaoPIC.inflow_bc_from_species(species, pbc)

    sim = if is_impl
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-5, max_iter = 80,
            nl_tol = 5.0e-4, nl_max_iter = 6,
            smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.4,
        )
        ImplicitPICSimulation(
            grid, species;
            solver_cfg = icfg, field_bc = fbc, part_bc = pbc,
            units = NormalizedUnits(), inflow_cfg = inflow_cfg, bc_rng = MersenneTwister(621),
        )
    else
        Te_code = 0.5 * spec.beta_e * sc.B^2
        hcfg = HybridSolverConfig(
            use_rk4 = true, n_subcycle = 6, auto_subcycle = true,
            use_predictor_corrector = true, use_hall = true,
            electron_temperature = Te_code, electron_density0 = sc.n,
            electron_gamma = spec.gamma, rho_min_ohm = 0.08 * sc.n,
            use_upwind = true, upwind_limiter_theta = 1.5,
            smooth_moments = true, n_smooth_moments = 1, coef_smooth_moments = 0.3,
        )
        HybridSimulation(
            grid, species;
            solver_cfg = hcfg, field_bc = fbc, part_bc = pbc,
            units = NormalizedUnits(), inflow_cfg = inflow_cfg, bc_rng = MersenneTwister(621),
        )
    end

    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = (x, y, z) -> lunar_wake_ic(x, y, spec).in_body ? 0.0 : sc.n * sc.m_i,
        u_bulk_fn = (x, y, z) -> (u_sw, 0.0, 0.0),
        rng = MersenneTwister(622), random_pos = false,
    )
    if is_impl
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> lunar_wake_ic(x, y, spec).in_body ? 0.0 : sc.n * sc.m_e,
            u_bulk_fn = (x, y, z) -> (u_sw, 0.0, 0.0),
            rng = MersenneTwister(623), random_pos = false,
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> B_imf_vec,
            E_fn = (x, y, z) -> lunar_wake_ic(x, y, spec).in_body ? (0.0, 0.0, 0.0) : E_sw_vec,
        )
    else
        init_hybrid_fields!(
            sim;
            B_fn = (x, y, z) -> B_imf_vec,
            E_fn = (x, y, z) -> lunar_wake_ic(x, y, spec).in_body ? (0.0, 0.0, 0.0) : E_sw_vec,
        )
    end

    for _ in 1:nsteps
        if is_impl
            step_implicit_pic!(sim, dt_code)
        else
            step_hybrid!(sim, dt_code)
        end
    end

    _refresh_pic_moments!(sim)
    (xr_n, yr_n), rho_i = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), ex_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    (_, _), ey_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 2)
    (_, _), ez_2d = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)
    b_tot_mf = lorentz_node_B(sim)[1]
    (_, _), bx_2d = extract_level_grid_data(grid, b_tot_mf; comp = 1)
    (_, _), by_2d = extract_level_grid_data(grid, b_tot_mf; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(grid, b_tot_mf; comp = 3)

    ni = Float64.(rho_i) ./ (sc.n * sc.m_i)
    bx = Float64.(bx_2d) ./ sc.B
    by = Float64.(by_2d) ./ sc.B
    bz = Float64.(bz_2d) ./ sc.B
    ex = Float64.(ex_2d) ./ sc.E
    ey = Float64.(ey_2d) ./ sc.E
    ez = Float64.(ez_2d) ./ sc.E
    epar = zeros(Float64, size(ni))
    inv_Esw = 1.0 / max(abs(spec.u_sw), 1.0e-12)
    @inbounds for j in eachindex(yr_n), i in eachindex(xr_n)
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoPIC.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => length(xr_n), "ny" => length(yr_n), "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.time / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => collect(Float64, xr_n), "y" => collect(Float64, yr_n)),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(nsteps)], "t" => [sim.time / sc.T]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.time / sc.T),
    )
end

function _run_one_pic(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_pic_wave_1d(spec, model, tier)
    elseif spec isa IawLandauSpec
        _run_pic_iaw_1d(spec, model, tier)
    elseif spec isa PcaiSpec
        _run_pic_pcai_1d(spec, model, tier)
    elseif spec isa BrioWuShockSpec
        _run_pic_brio_wu_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_pic_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        _run_pic_forcefree_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_pic_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_pic_orszag_tang_2d(spec, model, tier)
    elseif spec isa LandauDamping1DSpec
        _run_pic_landau_1d(spec, model, tier)
    elseif spec isa TwoStream1DSpec
        _run_pic_two_stream_1d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_pic_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoPIC"))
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
                    _run_one_pic(item)
                catch ex
                    @error "PIC benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
                end
            end
        else
            _run_one_pic(cfg)
        end
    finally
        GC.gc()
        AMReX.amrex_initialized() && AMReX.amrex_finalize()
    end
end

main()
