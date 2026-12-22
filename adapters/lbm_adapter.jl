# ==============================================================================
# LingXiaoLBM.jl Adapter for LingXiaoBenchmarks.jl
# Supports: vectorial_mhd, vectorial_hall
# ==============================================================================

using KernelAbstractions: CPU
using LingXiaoBase
using LingXiaoLBM
using StaticArrays
using TOML

function _lbm_fourier_k1(xr::Vector{Float64}, vals::Vector{Float64}, k::Float64)
    n = length(xr)
    re = 0.0
    imv = 0.0
    @inbounds for i in 1:n
        re += vals[i] * cos(k * xr[i])
        imv += vals[i] * sin(k * xr[i])
    end
    return (2.0 / n) * re, (2.0 / n) * imv
end

function _run_lbm_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    use_hall = (model == "vectorial_hall")
    nx = spec.profile === :smoke ? 48 : 96
    Lx = 2π / spec.k_di
    dx = Lx / nx
    k = spec.k_di
    s = Float64(spec.handedness)

    u_scale = 0.08
    sc = solver_scales(:lbm; u_scale = u_scale)
    dt_wci = u_scale * dx
    hall_di_lat = use_hall ? (1.0 / dx) : 0.0

    w_pol = use_hall ? 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s) : k
    u_fac = -k / w_pol
    p0_lat = 0.5 * (spec.beta_i + spec.beta_e) * sc.P

    sim = Simulation(
        CPU();
        dim = 1,
        n_comp = 3,
        N = nx,
        bounds = ((0.0, Lx),),
        mhd = true,
        tau_g = 0.515,
        tau_v = 0.515,
        mu_visc = 0.0,
        hall_di = hall_di_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = spec.gamma,
        shock_sensor = false,
        field_splitting = UniformBackgroundField((sc.B, 0.0, 0.0)),
    )

    init_fields!(
        sim;
        rho = 1.0,
        p = p0_lat,
        u = x -> begin
            by = spec.amp * cos(k * x[1])
            bz = -s * spec.amp * sin(k * x[1])
            return (0.0, sc.U * u_fac * by, sc.U * u_fac * bz)
        end,
        B = x -> begin
            by = spec.amp * cos(k * x[1])
            bz = -s * spec.amp * sin(k * x[1])
            return (0.0, sc.B * by, sc.B * bz)
        end,
    )

    ir = interior_ranges(sim.grid)
    xr = Float64[cell_coord(sim.grid, 1, ix - sim.grid.halo) for ix in ir[1]]
    n_total_steps = max(2, ceil(Int, spec.t_end_wci / dt_wci))
    diag_every = max(1, fld(n_total_steps, 60))

    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        By = Float64.(Array(sim.state.fields.B)[ir[1], 2]) ./ sc.B
        re, imv = _lbm_fourier_k1(xr, By, k)
        # Canonical total energy per cell volume
        etot = Float64(compute_total_energy(sim)) / (sc.P * dx) * dx
        push!(t_arr, istep * dt_wci)
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, etot)
    end

    _rec!(0)
    cur_step = 0
    while cur_step < n_total_steps
        chunk = min(diag_every, n_total_steps - cur_step)
        run_simulation!(sim; nsteps = chunk)
        cur_step += chunk
        _rec!(cur_step)
    end

    rho_v = Float64.(Array(sim.state.fields.rho)[ir[1]])
    by_v = Float64.(Array(sim.state.fields.B)[ir[1], 2]) ./ sc.B
    bz_v = Float64.(Array(sim.state.fields.B)[ir[1], 3]) ./ sc.B
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx, "dx_di" => dx, "u_scale" => u_scale,
            "n_steps" => cur_step, "t_final_wci" => cur_step * dt_wci, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => rho_v, "by" => by_v, "bz" => bz_v),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => cur_step * dt_wci),
    )
end

function _run_lbm_brio_wu_1d(spec::BrioWuShockSpec, model::String, tier::Symbol)
    t_wall0 = time()
    use_hall = (model == "vectorial_hall")
    nx = spec.profile === :smoke ? 160 : 400
    L = spec.L_di
    dx = L / nx
    u_scale = 0.08
    sc = solver_scales(:lbm; u_scale = u_scale)
    dt_wci = u_scale * dx
    hall_di_lat = use_hall ? (1.0 / dx) : 0.0
    t_end = spec.t_end_frac * L
    nsteps = max(4, round(Int, t_end / dt_wci))

    bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
    sim = Simulation(
        CPU();
        dim = 1,
        n_comp = 3,
        N = nx,
        bounds = ((0.0, L),),
        bcs = bcs,
        mhd = true,
        tau_g = 0.55,
        tau_v = 0.55,
        mu_visc = 0.0,
        hall_di = hall_di_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = spec.gamma,
        glm = true,
        shock_sensor = true,
    )
    x0 = spec.x0_frac * L
    init_fields!(
        sim;
        rho = x -> x[1] < x0 ? spec.rho_L : spec.rho_R,
        u = (0.0, 0.0, 0.0),
        p = x -> (x[1] < x0 ? spec.p_L : spec.p_R) * sc.P,
        B = x -> (spec.Bx * sc.B, (x[1] < x0 ? spec.By_L : spec.By_R) * sc.B, 0.0),
    )
    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    xr = Float64[cell_coord(sim.grid, 1, ix - sim.grid.halo) for ix in ir[1]]
    ni = Float64.(Array(sim.state.fields.rho)[ir[1]])
    ux = Float64.(Array(sim.state.fields.u)[ir[1], 1]) ./ sc.U
    by = Float64.(Array(sim.state.fields.B)[ir[1], 2]) ./ sc.B
    p = Float64.(Array(sim.state.fields.p)[ir[1]]) ./ sc.P
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :brio_wu_1d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => nsteps * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "ux" => ux, "by" => by, "p" => p),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => nsteps * dt_wci),
    )
end

function _run_lbm_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    use_hall = (model == "vectorial_hall")
    nx = spec.profile === :smoke ? 64 : 128
    ny = spec.profile === :smoke ? 32 : 64
    dx = spec.Lx_di / nx
    u_scale = use_hall ? 0.02 : 0.08
    sc = solver_scales(:lbm; u_scale = u_scale)
    dt_wci = u_scale * dx
    hall_di_lat = use_hall ? (1.0 / dx) : 0.0

    w_y = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 3,
        N = (nx, ny),
        bounds = ((-0.5 * spec.Lx_di, 0.5 * spec.Lx_di), (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.525,
        tau_v = 0.525,
        mu_visc = 0.0,
        hall_di = hall_di_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = spec.gamma,
        glm = true,
        shock_sensor = false,
    )

    init_fields!(
        sim;
        rho = x -> harris_sheet_equilibrium(x[1], x[2], spec).n,
        u = (0.0, 0.0, 0.0),
        p = x -> begin
            eq = harris_sheet_equilibrium(x[1], x[2], spec)
            (eq.pi + eq.pe) * sc.P
        end,
        B = x -> begin
            eq = harris_sheet_equilibrium(x[1], x[2], spec)
            (eq.Bx * sc.B, eq.By * sc.B, 0.0)
        end,
    )

    n_total_steps = max(4, ceil(Int, spec.t_end_wci / dt_wci))
    diag_every = max(1, fld(n_total_steps, 25))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        rec = compute_reconnection_rate(sim; x_point = (0.0, 0.0))
        psi = Float64(rec.reconnected_flux) / sc.B
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        push!(t_arr, istep * dt_wci)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, Float64(compute_total_energy(sim)) / sc.P)
    end

    _rec!(0)
    cur_step = 0
    while cur_step < n_total_steps
        chunk = min(diag_every, n_total_steps - cur_step)
        run_simulation!(sim; nsteps = chunk)
        cur_step += chunk
        _rec!(cur_step)
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    ir = interior_ranges(sim.grid)
    xr = Float64[cell_coord(sim.grid, 1, ix - sim.grid.halo) for ix in ir[1]]
    yr = Float64[cell_coord(sim.grid, 2, iy - sim.grid.halo) for iy in ir[2]]
    ni = Float64.(Array(sim.state.fields.rho)[ir[1], ir[2]])
    B_h = Array(sim.state.fields.B)
    bx = Float64.(B_h[ir[1], ir[2], 1]) ./ sc.B
    by = Float64.(B_h[ir[1], ir[2], 2]) ./ sc.B
    bz = Float64.(B_h[ir[1], ir[2], 3]) ./ sc.B
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => cur_step, "t_final_wci" => cur_step * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => cur_step * dt_wci),
    )
end

function _lbm_midplane_psi(bx::Matrix{Float64}, yr::Vector{Float64})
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

function _run_lbm_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    use_hall = (model == "vectorial_hall")
    nx = spec.profile === :smoke ? 64 : 128
    ny = spec.profile === :smoke ? 32 : 64
    dx = spec.Lx_di / nx
    u_scale = use_hall ? 0.02 : 0.05
    tau_g_val = use_hall ? (spec.profile === :smoke ? 0.502 : 0.501) : 0.503
    tau_v_val = use_hall ? (spec.profile === :smoke ? 0.502 : 0.5005) : 0.503
    c_hyper_B_val = use_hall ? (spec.profile === :smoke ? 0.008 : 0.015) : 0.0
    sc = solver_scales(:lbm; u_scale = u_scale)
    dt_wci = u_scale * dx
    hall_di_lat = use_hall ? (1.0 / dx) : 0.0

    w_y = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 3,
        N = (nx, ny),
        bounds = ((-0.5 * spec.Lx_di, 0.5 * spec.Lx_di), (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di)),
        bcs = bcs,
        mhd = true,
        tau_g = tau_g_val,
        tau_v = tau_v_val,
        mu_visc = 0.0,
        hall_di = hall_di_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = spec.gamma,
        glm = true,
        shock_sensor = false,
        c_hyper_B = c_hyper_B_val,
    )

    init_fields!(
        sim;
        rho = x -> force_free_equilibrium(x[1], x[2], spec).n,
        u = (0.0, 0.0, 0.0),
        p = x -> begin
            eq = force_free_equilibrium(x[1], x[2], spec)
            (eq.pi + eq.pe) * sc.P
        end,
        B = x -> begin
            eq = force_free_equilibrium(x[1], x[2], spec)
            (eq.Bx * sc.B, eq.By * sc.B, eq.Bz * sc.B)
        end,
    )

    ir = interior_ranges(sim.grid)
    xr = Float64[cell_coord(sim.grid, 1, ix - sim.grid.halo) for ix in ir[1]]
    yr = Float64[cell_coord(sim.grid, 2, iy - sim.grid.halo) for iy in ir[2]]

    n_samples = spec.profile === :smoke ? 25 : 60
    n_total_steps = max(4, ceil(Int, spec.t_end_wci / dt_wci))
    diag_every = max(1, fld(n_total_steps, n_samples))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        B_h = Array(sim.state.fields.B)
        bx_loc = Float64.(B_h[ir[1], ir[2], 1]) ./ sc.B
        psi = _lbm_midplane_psi(bx_loc, yr)
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        push!(t_arr, istep * dt_wci)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, Float64(compute_total_energy(sim)) / sc.P)
    end

    _rec!(0)
    cur_step = 0
    while cur_step < n_total_steps
        chunk = min(diag_every, n_total_steps - cur_step)
        run_simulation!(sim; nsteps = chunk)
        cur_step += chunk
        _rec!(cur_step)
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    ni = Float64.(Array(sim.state.fields.rho)[ir[1], ir[2]])
    B_h = Array(sim.state.fields.B)
    bx = Float64.(B_h[ir[1], ir[2], 1]) ./ sc.B
    by = Float64.(B_h[ir[1], ir[2], 2]) ./ sc.B
    bz = Float64.(B_h[ir[1], ir[2], 3]) ./ sc.B
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => cur_step, "t_final_wci" => cur_step * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => cur_step * dt_wci),
    )
end

function _run_lbm_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    dx = spec.profile === :smoke ? 2.0 : 0.8
    nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx)
    ny = round(Int, (2.0 * spec.y_half_di) / dx)

    u_sw_lat = 0.14
    c_lat = spec.u_sw / u_sw_lat
    inv_c = 1.0 / c_lat
    inv_c2 = inv_c * inv_c
    dt_wci = dx / c_lat
    nsteps = max(4, round(Int, spec.t_end_wci / dt_wci))

    B_imf_vec = (0.0, spec.imf_sign, 0.0)
    B_imf_lat = (0.0, spec.imf_sign * inv_c)
    p_tot_sw = 0.5 * (spec.beta_i + spec.beta_e)
    p_sw_lat = p_tot_sw * inv_c2
    p_body_lat = spec.rho_body_frac * spec.t_body_frac * p_tot_sw * inv_c2

    dip = LineDipole2D((0.0, -spec.m_dip * inv_c), (0.0, 0.0); r_min = 0.5 * spec.R_body_di)
    obs = CylinderObstacle(
        (0.0, 0.0), spec.R_body_di;
        hydro_bc = :magnetosphere_inner,
        rho_wall = spec.rho_body_frac,
        p_wall = p_body_lat,
        magnetic_bc = :conducting,
    )
    inflow_bc = SupersonicInflowBoundary(
        (coord, t) -> begin
            x_g = SVector{2, Float64}(coord[1] - 0.5 * dx, coord[2])
            b0 = evaluate_B0(dip, x_g, Val(2))
            return (rho = 1.0, u = (u_sw_lat, 0.0), p = p_sw_lat, B = (B_imf_lat[1] - b0[1], B_imf_lat[2] - b0[2]))
        end;
        dim = 2, n_comp = 2,
    )
    outflow_bc = ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1, extrapolate_total_B = true)
    bcs = DomainBoundaries(2; faces = (inflow_bc, outflow_bc, outflow_bc, outflow_bc))

    units = LBMUnits(
        ; L_phys = 1.0, U_phys = 1.0, rho_phys = 1.0, B_phys = 1.0,
        dx = dx, dt = dt_wci, u_lat = u_sw_lat, B_lat = inv_c, tau_f = 0.53, tau_g = 0.53,
    )
    sim = Simulation(
        CPU();
        dim = 2, n_comp = 2, N = (nx, ny),
        bounds = ((spec.x_lo_di, spec.x_hi_di), (-spec.y_half_di, spec.y_half_di)),
        bcs = bcs, obstacles = obs, mhd = true, field_splitting = dip,
        tau_g = 0.53, compressible = true, compressible_scheme = :vectorial,
        boris_cA = 0.30, tau_v = 0.53, mu_visc = 0.0, gamma = 5.0 / 3.0,
        glm = true, glm_alpha = 1.0, glm_ch = 0.12, shock_sensor = true, units = units,
    )
    init_fields!(
        sim;
        rho = x -> begin
            f = magnetosphere_sw_taper(x[1], x[2], spec.R_mp_di, spec.tanh_width)
            spec.rho_body_frac + (1.0 - spec.rho_body_frac) * f
        end,
        u = x -> begin
            f = magnetosphere_sw_taper(x[1], x[2], spec.R_mp_di, spec.tanh_width)
            (u_sw_lat * f, 0.0)
        end,
        p = x -> begin
            f = magnetosphere_sw_taper(x[1], x[2], spec.R_mp_di, spec.tanh_width)
            sc_p = spec.rho_body_frac * spec.t_body_frac + (1.0 - spec.rho_body_frac * spec.t_body_frac) * f
            p_sw_lat * sc_p
        end,
        B = x -> begin
            dbx, dby, _ = shielded_line_dipole_delta_B(
                x[1], x[2], spec.m_dip, B_imf_vec, spec.r_shield_1, spec.r_shield_2,
            )
            (dbx * inv_c, dby * inv_c)
        end,
    )
    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    xr = Float64[cell_coord(sim.grid, 1, ix - h) for ix in ir[1]]
    yr = Float64[cell_coord(sim.grid, 2, iy - h) for iy in ir[2]]
    ni = Float64.(Array(sim.state.fields.rho)[ir[1], ir[2]])
    ne = copy(ni)
    rhoq = zeros(Float64, nx, ny)
    u_h = Array(sim.state.fields.u)
    ux = Float64.(u_h[ir[1], ir[2], 1]) .* c_lat
    uy = Float64.(u_h[ir[1], ir[2], 2]) .* c_lat
    b1_h = Array(sim.state.fields.B)
    b0_h = Array(sim.state.fields.B0)
    bx = (Float64.(b1_h[ir[1], ir[2], 1]) .+ Float64.(b0_h[ir[1], ir[2], 1])) .* c_lat
    by = (Float64.(b1_h[ir[1], ir[2], 2]) .+ Float64.(b0_h[ir[1], ir[2], 2])) .* c_lat
    bz = zeros(Float64, nx, ny)
    ex = zeros(Float64, nx, ny)
    ey = zeros(Float64, nx, ny)
    ez = -(ux .* by .- uy .* bx)
    epar = zeros(Float64, nx, ny)
    wall_s = time() - t_wall0

    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => nsteps * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(nsteps)], "t" => [nsteps * dt_wci]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => nsteps * dt_wci),
    )
end

function _run_lbm_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    use_hall = (model == "vectorial_hall")
    nx = spec.profile === :smoke ? 32 : 64
    ny = nx
    dx = spec.L_di / nx
    u_scale = use_hall ? 0.04 : 0.08
    sc = solver_scales(:lbm; u_scale = u_scale)
    dt_wci = u_scale * dx
    hall_di_lat = use_hall ? (1.0 / dx) : 0.0

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 3,
        N = (nx, ny),
        bounds = ((0.0, spec.L_di), (0.0, spec.L_di)),
        mhd = true,
        tau_g = 0.525,
        tau_v = 0.525,
        mu_visc = 0.0,
        hall_di = hall_di_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = spec.gamma,
        glm = true,
        shock_sensor = false,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> begin
            ic = orszag_tang_ic(x[1], x[2], spec)
            (ic.ux * sc.U, ic.uy * sc.U, 0.0)
        end,
        p = x -> orszag_tang_ic(x[1], x[2], spec).p * sc.P,
        B = x -> begin
            ic = orszag_tang_ic(x[1], x[2], spec)
            (ic.Bx * sc.B, ic.By * sc.B, ic.Bz * sc.B)
        end,
    )

    n_total_steps = max(4, ceil(Int, spec.t_end_wci / dt_wci))
    diag_every = max(1, fld(n_total_steps, 25))
    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        push!(t_arr, istep * dt_wci)
        push!(step_arr, Float64(istep))
        push!(etot_arr, Float64(compute_total_energy(sim)) / sc.P)
    end
    _rec!(0)
    cur_step = 0
    while cur_step < n_total_steps
        chunk = min(diag_every, n_total_steps - cur_step)
        run_simulation!(sim; nsteps = chunk)
        cur_step += chunk
        _rec!(cur_step)
    end

    divb = compute_divergence_B(sim)
    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    xr = Float64[cell_coord(sim.grid, 1, ix - h) for ix in ir[1]]
    yr = Float64[cell_coord(sim.grid, 2, iy - h) for iy in ir[2]]
    ni = Float64.(Array(sim.state.fields.rho)[ir[1], ir[2]])
    B_h = Array(sim.state.fields.B)
    bx = Float64.(B_h[ir[1], ir[2], 1]) ./ sc.B
    by = Float64.(B_h[ir[1], ir[2], 2]) ./ sc.B
    bz = Float64.(B_h[ir[1], ir[2], 3]) ./ sc.B
    epar = zeros(Float64, nx, ny)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => cur_step, "t_final_wci" => cur_step * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => cur_step * dt_wci, "max_divB" => Float64(divb.linf) / sc.B),
    )
end

function _run_lbm_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    nx = spec.profile === :smoke ? 36 : 60
    ny = spec.profile === :smoke ? 24 : 40
    dx = (spec.x_hi_di - spec.x_lo_di) / nx
    u_sw_lat = 0.14
    c_lat = spec.u_sw / u_sw_lat
    inv_c = 1.0 / c_lat
    inv_c2 = inv_c * inv_c
    dt_wci = dx / c_lat
    nsteps = max(4, round(Int, spec.t_end_wci / dt_wci))

    sw_ic = lunar_wake_ic(spec.x_lo_di, 0.0, spec)
    p_sw_lat = sw_ic.p * inv_c2
    rho_wall = max(0.08, spec.rho_body_frac)
    p_wall_lat = rho_wall * p_sw_lat
    b_imf_lat = (spec.B_imf_x * inv_c, spec.B_imf_y * inv_c)

    obs = CylinderObstacle(
        (spec.x_body_di, spec.y_body_di), spec.R_body_di;
        hydro_bc = :magnetosphere_inner,
        rho_wall = rho_wall,
        p_wall = p_wall_lat,
        magnetic_bc = :insulating,
    )
    inflow_bc = SupersonicInflowBoundary(
        (coord, t) -> (rho = 1.0, u = (u_sw_lat, 0.0), p = p_sw_lat, B = b_imf_lat);
        dim = 2, n_comp = 2,
    )
    outflow_bc = ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1, extrapolate_total_B = false)
    bcs = DomainBoundaries(2; faces = (inflow_bc, outflow_bc, outflow_bc, outflow_bc))
    units = LBMUnits(
        ; L_phys = 1.0, U_phys = 1.0, rho_phys = 1.0, B_phys = 1.0,
        dx = dx, dt = dt_wci, u_lat = u_sw_lat, B_lat = inv_c, tau_f = 0.53, tau_g = 0.53,
    )
    sim = Simulation(
        CPU();
        dim = 2, n_comp = 2, N = (nx, ny),
        bounds = ((spec.x_lo_di, spec.x_hi_di), (-spec.y_half_di, spec.y_half_di)),
        bcs = bcs, obstacles = obs, mhd = true,
        tau_g = 0.53, compressible = true, compressible_scheme = :vectorial,
        tau_v = 0.53, mu_visc = 0.0, gamma = spec.gamma,
        glm = true, glm_alpha = 1.0, glm_ch = 0.12, shock_sensor = true, units = units,
    )
    init_fields!(
        sim;
        rho = x -> lunar_wake_ic(x[1], x[2], spec).n,
        u = x -> (lunar_wake_ic(x[1], x[2], spec).ux * inv_c, 0.0),
        p = x -> lunar_wake_ic(x[1], x[2], spec).p * inv_c2,
        B = x -> b_imf_lat,
    )
    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    xr = Float64[cell_coord(sim.grid, 1, ix - h) for ix in ir[1]]
    yr = Float64[cell_coord(sim.grid, 2, iy - h) for iy in ir[2]]
    ni = Float64.(Array(sim.state.fields.rho)[ir[1], ir[2]])
    b1_h = Array(sim.state.fields.B)
    bx = Float64.(b1_h[ir[1], ir[2], 1]) .* c_lat
    by = Float64.(b1_h[ir[1], ir[2], 2]) .* c_lat
    bz = zeros(Float64, nx, ny)
    epar = zeros(Float64, nx, ny)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoLBM.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => nsteps * dt_wci, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => [Float64(nsteps)], "t" => [nsteps * dt_wci]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => nsteps * dt_wci),
    )
end

function _run_one_lbm(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_lbm_wave_1d(spec, model, tier)
    elseif spec isa BrioWuShockSpec
        _run_lbm_brio_wu_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_lbm_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        _run_lbm_forcefree_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_lbm_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_lbm_orszag_tang_2d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_lbm_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoLBM"))
    end
    write_benchmark_result(out_dir, res)
    return nothing
end

function main()
    cfg = TOML.parsefile(ARGS[1])
    if haskey(cfg, "runs")
        for item in cfg["runs"]
            try
                _run_one_lbm(item)
            catch ex
                @error "LBM benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
            end
        end
    else
        _run_one_lbm(cfg)
    end
end

main()
