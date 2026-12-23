# ==============================================================================
# LingXiaoBoltzX.jl Adapter for LingXiaoBenchmarks.jl
# Supports: hybrid_vlasov_amrex (AMReX 1D3V & 2D3V DG Hybrid-Vlasov)
# ==============================================================================

using AMReX
using LingXiaoBase
using LingXiaoBoltzX
using TOML

function _boltzx_cell_avg_1d(sim::Simulation{1}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    dom = AMReX.domain(geom)
    rx_dom, _, _ = AMReX.bounds(dom)
    ilo = first(rx_dom)
    nx = length(rx_dom)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)[1]
    P = grid.P
    w = sim.basis_f64.w
    xr = Float64[plo[1] + (ilo + i - 0.5) * dx for i in 1:nx]
    vals = zeros(Float64, nx)
    AMReX.each_fab(mf; tiling = false) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx
            s = 0.0
            for a in 1:P
                s += 0.5 * Float64(w[a]) * Float64(arr[i, 0, 0, a])
            end
            vals[i - ilo + 1] = s
        end
    end
    return xr, vals
end

function _boltzx_fourier_k1_1d(sim::Simulation{1}, mf::AMReX.JlMultiFab, Lx::Float64, k::Float64; offset::Float64 = 0.0)
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)[1]
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w
    P = grid.P
    re = 0.0
    imv = 0.0
    AMReX.each_fab(mf; tiling = false) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, a in 1:P
            x = plo[1] + dx * (i + 0.5 * (Float64(ξ[a]) + 1.0))
            wt = 0.5 * dx * Float64(w[a])
            v = Float64(arr[i, 0, 0, a]) - offset
            re += v * cos(k * x) * wt
            imv += v * sin(k * x) * wt
        end
    end
    return (2.0 / Lx) * re, (2.0 / Lx) * imv
end

function _boltzx_cell_avg_2d(sim::Simulation{2}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    P = grid.P
    nn = P * P
    wx = sim.basis_f64.w
    w_avg = Vector{Float64}(undef, nn)
    for ay in 1:P, ax in 1:P
        w_avg[(ay - 1) * P + ax] = 0.25 * Float64(wx[ax] * wx[ay])
    end
    geom = AMReX.geometry(grid, 0)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    ilo, jlo, k0 = first(drx), first(dry), first(drz)
    nx, ny = length(drx), length(dry)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    xr = Float64[plo[1] + (ilo + i - 0.5) * dx[1] for i in 1:nx]
    yr = Float64[plo[2] + (jlo + j - 0.5) * dx[2] for j in 1:ny]
    mat = zeros(Float64, nx, ny)
    AMReX.each_fab(mf; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k0 in rz || return
        @inbounds for j in ry, i in rx
            s = 0.0
            for sp in 1:nn
                s += w_avg[sp] * Float64(arr[i, j, k0, sp])
            end
            mat[i - ilo + 1, j - jlo + 1] = s
        end
    end
    return xr, yr, mat
end

function _boltzx_gll_to_uniform_mat(ξ::AbstractVector)
    P = length(ξ)
    L = Matrix{Float64}(undef, P, P)
    for s in 1:P
        xu = -1.0 + (2.0 * s - 1.0) / P
        for a in 1:P
            xa = Float64(ξ[a])
            num = 1.0
            den = 1.0
            for b in 1:P
                b == a && continue
                xb = Float64(ξ[b])
                num *= xu - xb
                den *= xa - xb
            end
            L[s, a] = num / den
        end
    end
    return L
end

function _boltzx_subcell_2d(sim::Simulation{2}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    P = grid.P
    L = _boltzx_gll_to_uniform_mat(sim.basis_f64.ξ)
    geom = AMReX.geometry(grid, 0)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    ilo, jlo, k0 = first(drx), first(dry), first(drz)
    nx, ny = length(drx), length(dry)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    dx_s = Float64(dx[1]) / P
    dy_s = Float64(dx[2]) / P
    xr = Float64[plo[1] + ilo * Float64(dx[1]) + (k - 0.5) * dx_s for k in 1:(nx * P)]
    yr = Float64[plo[2] + jlo * Float64(dx[2]) + (k - 0.5) * dy_s for k in 1:(ny * P)]
    mat = zeros(Float64, nx * P, ny * P)
    mf_h = sim.grid.is_gpu ? AMReX.pinned_multifab(mf; nghost = 0) : mf
    if sim.grid.is_gpu
        AMReX.copy_mf_to_host!(mf_h, mf; nghost = 0, sync = true)
    end
    AMReX.each_fab(mf_h; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k0 in rz || return
        @inbounds for j in ry, i in rx
            ix0 = (i - ilo) * P
            iy0 = (j - jlo) * P
            for sy in 1:P, sx in 1:P
                val = 0.0
                for ay in 1:P
                    ly = L[sy, ay]
                    row = 0.0
                    for ax in 1:P
                        sp = (ay - 1) * P + ax
                        row += L[sx, ax] * Float64(arr[i, j, k0, sp])
                    end
                    val += ly * row
                end
                mat[ix0 + sx, iy0 + sy] = val
            end
        end
    end
    return xr, yr, mat
end

function _run_boltzx_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hybrid_vlasov; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 16 : 32
    Nv = spec.profile === :smoke ? (6, 6, 6) : (8, 8, 8)
    P = 3
    Lx = 2π / spec.k_di
    k = spec.k_di
    s = Float64(spec.handedness)
    Te_code = 0.5 * spec.beta_e
    vth = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vmax = max(0.5, 6.0 * vth + 2.5 * spec.amp)
    w_pol = 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s)
    u_fac = -k / w_pol

    sim = Simulation(;
        dim = 1,
        N_cells = (Nx,),
        x_bounds = ((0.0, Lx),),
        Nv = Nv,
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        P = P, Pv = Pv,
        FT = Float64,
        max_grid_size = max(4, Nx ÷ 2),
        Bx0 = 1.0, qm = 1.0,
        Te = Te_code, gamma_e = spec.gamma,
        electron_model = :isothermal,
        cfl = 0.35, n_subcycles = 6,
        stepper = :lowstorage_rk2,
        use_limiter = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (0.0, u_fac * spec.amp * cos(k * x), -s * u_fac * spec.amp * sin(k * x)),
        B_fn = (x, y, z) -> (1.0, spec.amp * cos(k * x), -s * spec.amp * sin(k * x)),
        vth = max(vth, 1.0e-2),
    )

    dt = min(compute_vlasov_dt(sim), spec isa CircularAlfvenSpec ? 0.04 : 0.02)
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt))
    diag_every = max(1, fld(nsteps, 50))
    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        re, imv = _boltzx_fourier_k1_1d(sim, sim.fields.By[1], Lx, k)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, d.kinetic_energy + d.magnetic_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    xr, ni = _boltzx_cell_avg_1d(sim, sim.fields.n[1])
    _, by = _boltzx_cell_avg_1d(sim, sim.fields.By[1])
    _, bz = _boltzx_cell_avg_1d(sim, sim.fields.Bz[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_di" => Lx / Nx, "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_iaw_1d(spec::IawLandauSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hybrid_vlasov; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 12 : 16
    Nv = spec.profile === :smoke ? (16, 2, 2) : (24, 2, 2)
    P = 4
    Lx = 2π / spec.k_di
    k = spec.k_di
    Ti_code = 0.5 * spec.beta_i
    Te_code = spec.Te_over_Ti * Ti_code
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    cs = sqrt(Te_code)
    vmax_x = max(5.5 * vthi, 4.5 * cs)
    vmax_yz = 4.5 * vthi

    sim = Simulation(;
        dim = 1,
        N_cells = (Nx,),
        x_bounds = ((-0.5 * Lx, 0.5 * Lx),),
        Nv = Nv,
        v_bounds = ((-vmax_x, vmax_x), (-vmax_yz, vmax_yz), (-vmax_yz, vmax_yz)),
        P = P, Pv = P,
        FT = Float64,
        max_grid_size = max(4, Nx ÷ 2),
        Bx0 = 0.0, Te = Te_code,
        gamma_e = spec.electron_gamma,
        electron_model = :isothermal,
        n_subcycles = 2,
        use_limiter = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> 1.0 + spec.amp * cos(k * x),
        u_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        vth = vthi,
    )

    dt = 0.08
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt))
    diag_every = max(1, fld(nsteps, 60))
    t_arr = Float64[]
    step_arr = Float64[]
    nre_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
        re, _ = _boltzx_fourier_k1_1d(sim, sim.fields.n[1], Lx, k; offset = 1.0)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(nre_arr, re)
        push!(etot_arr, d.kinetic_energy + Te_code * d.mass)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    xr, ni = _boltzx_cell_avg_1d(sim, sim.fields.n[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :iaw_landau_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => Nx, "n_steps" => sim.step, "t_final_wci" => sim.t,
            "wall_s" => wall_s, "electron_gamma" => 1.0,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "n_k1_re" => nre_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _boltzx_pcai_diagnostics(sim::Simulation{1})
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    dx = AMReX.cell_sizes(geom)[1]
    bx = sim.basis_f64
    bv = sim.basis_v
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    Lx = grid.prob_hi[1] - grid.prob_lo[1]

    wb_acc = 0.0
    AMReX.each_fab(sim.fields.By[1]; tiling = false) do mfi, vbx, by_a
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, a in 1:grid.P
            wb_acc += 0.5 * dx * Float64(bx.w[a]) * 0.5 * (Float64(by_a[i, 0, 0, a])^2 + Float64(bz_a[i, 0, 0, a])^2)
        end
    end
    wb = wb_acc / Lx

    m0 = 0.0; qpar = 0.0; qperp = 0.0
    AMReX.each_fab(sim.fields.ux[1]; tiling = false) do mfi, _, ux_a
        gid = Int(AMReX.index(mfi))
        patch = sim.phase[1].patches[gid]
        uy_a = AMReX.array4(sim.fields.uy[1], mfi)
        uz_a = AMReX.array4(sim.fields.uz[1], mfi)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ax in 1:grid.P
                wx = 0.5 * dx * Float64(bx.w[ax])
                ux = Float64(ux_a[ci, 0, 0, ax])
                uy = Float64(uy_a[ci, 0, 0, ax])
                uz = Float64(uz_a[ci, 0, 0, ax])
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    wt = wx * Float64(bv.w[β] * bv.w[γ] * bv.w[δ]) * vol_v
                    vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(bv.ξ[β]) + 1.0))
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(bv.ξ[γ]) + 1.0))
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(bv.ξ[δ]) + 1.0))
                    fv = Float64(f[β, γ, δ, ax, b])
                    m0 += wt * fv
                    qpar += wt * fv * (vx - ux)^2
                    qperp += 0.5 * wt * fv * ((vy - uy)^2 + (vz - uz)^2)
                end
            end
        end
    end
    return wb, qperp / max(qpar, 1.0e-30)
end

function _run_boltzx_pcai_1d(spec::PcaiSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 8 : 12
    Nv = spec.profile === :smoke ? (8, 6, 6) : (12, 8, 8)
    P = 3
    Lx = 2π / spec.k_di
    k = spec.k_di
    t_par = 0.5 * spec.beta_par_i
    t_perp = t_par * spec.anisotropy
    Te_code = 0.5 * spec.beta_e

    sim = Simulation(;
        dim = 1,
        N_cells = (Nx,),
        x_bounds = ((0.0, Lx),),
        Nv = Nv,
        v_bounds = ((-3.5, 3.5), (-5.5, 5.5), (-5.5, 5.5)),
        P = P, Pv = P,
        FT = Float64,
        max_grid_size = max(4, Nx ÷ 2),
        Bx0 = 1.0, Te = Te_code,
        electron_model = :isothermal,
        n_subcycles = 6,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)[1]
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    norm_v = 0.0
    for ivz in 1:grid.Nv[3], ivy in 1:grid.Nv[2], ivx in 1:grid.Nv[1]
        for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
            vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
            vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
            vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
            norm_v += Float64(wv[β] * wv[γ] * wv[δ]) * exp(-0.5 * (vx^2 / t_par + (vy^2 + vz^2) / t_perp))
        end
    end
    norm_v *= vol_v

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ax in 1:grid.P
                x = plo[1] + dx * (ci + 0.5 * (Float64(ξx[ax]) + 1.0))
                uz = -sqrt(2.0) * spec.amp * sin(k * x)
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    patch.f[β, γ, δ, ax, b] = exp(-0.5 * (vx^2 / t_par + (vy^2 + (vz - uz)^2) / t_perp)) / norm_v
                end
            end
        end
    end

    AMReX.each_fab(sim.fields.Bx[1]; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(sim.fields.By[1], mfi)
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, a in 1:grid.P
            x = plo[1] + dx * (i + 0.5 * (Float64(ξx[a]) + 1.0))
            bx_a[i, 0, 0, a] = 1.0
            by_a[i, 0, 0, a] = sqrt(2.0) * spec.amp * cos(k * x)
            bz_a[i, 0, 0, a] = 0.0
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = Te_code, n_floor = sim.n_floor)

    dt = min(compute_vlasov_dt(sim), 0.02)
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt))
    diag_every = max(1, fld(nsteps, 60))
    t_arr = Float64[]
    step_arr = Float64[]
    wb_arr = Float64[]
    anis_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
        wb, anis = _boltzx_pcai_diagnostics(sim)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(wb_arr, wb)
        push!(anis_arr, anis)
        push!(etot_arr, d.kinetic_energy + d.magnetic_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr, ni = _boltzx_cell_avg_1d(sim, sim.fields.n[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :pcai_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "W_Bperp" => wb_arr, "Tperp_Tpar" => anis_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_brio_wu_1d(spec::BrioWuShockSpec, model::String, tier::Symbol)
    t_wall0 = time()
    pad_factor = spec.profile === :smoke ? 1.25 : 1.75
    L = spec.L_di
    half_dom = 0.5 * pad_factor * L
    Nx = spec.profile === :smoke ? 48 : 80
    Nv = spec.profile === :smoke ? (5, 4, 4) : (6, 5, 5)
    P = 3
    Te0 = spec.Te_frac * spec.p_L / spec.rho_L
    bcs = BoundaryCondition1D(left = :outflow, right = :outflow)

    sim = Simulation(;
        dim = 1,
        N_cells = (Nx,),
        x_bounds = ((-half_dom, half_dom),),
        Nv = Nv,
        v_bounds = ((-4.8, 4.8), (-4.8, 4.8), (-4.8, 4.8)),
        P = P, Pv = P,
        FT = Float64,
        max_grid_size = max(8, Nx ÷ 2),
        periodic = (false,),
        bcs = bcs,
        Bx0 = spec.Bx, qm = 1.0,
        Te = Te0, gamma_e = spec.gamma,
        electron_model = :adiabatic,
        eta = 0.015, n_floor = 1.0e-4,
        stepper = :lowstorage_rk2,
        limiter_mode = :subcell,
        use_limiter = true,
        cfl = 0.35, n_subcycles = 8,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)[1]
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    function _q3d(ti_loc::Float64)
        p = 1.0
        for d in 1:3
            q1 = 0.0
            for iv in 1:grid.Nv[d], β in 1:grid.Pv
                v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                q1 += 0.5 * Float64(grid.dv[d]) * Float64(wv[β]) * exp(-0.5 * v^2 / ti_loc)
            end
            p *= q1
        end
        return max(p, 1.0e-30)
    end
    pe_L = Te0 * spec.rho_L^spec.gamma
    pe_R = Te0 * spec.rho_R^spec.gamma
    ti_L = max((spec.p_L - pe_L) / spec.rho_L, 1.0e-3)
    ti_R = max((spec.p_R - pe_R) / spec.rho_R, 1.0e-3)
    norm_L = spec.rho_L / _q3d(ti_L)
    norm_R = spec.rho_R / _q3d(ti_R)

    AMReX.each_fab(sim.fields.Bx[1]; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(sim.fields.By[1], mfi)
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, a in 1:grid.P
            x = plo[1] + dx * (i + 0.5 * (Float64(ξx[a]) + 1.0))
            bx_a[i, 0, 0, a] = spec.Bx
            by_a[i, 0, 0, a] = x < 0.0 ? spec.By_L : spec.By_R
            bz_a[i, 0, 0, a] = 0.0
        end
    end

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            x_mid = plo[1] + (ci + 0.5) * dx
            ti_loc = x_mid < 0.0 ? ti_L : ti_R
            amp_loc = x_mid < 0.0 ? norm_L : norm_R
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                fv = amp_loc * exp(-0.5 * (vx^2 + vy^2 + vz^2) / ti_loc)
                for ax in 1:grid.P
                    patch.f[β, γ, δ, ax, b] = fv
                end
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    initialize_electron_pressure!(sim.fields, grid, Te0; gamma_e = spec.gamma, electron_model = :adiabatic, n_floor = sim.n_floor)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, grid, 0;
        Te = Te0, gamma_e = spec.gamma, electron_model = :adiabatic, eta = sim.eta, n_floor = sim.n_floor,
    )

    t_end = spec.t_end_frac * L
    while sim.t < t_end - 1.0e-12
        dt_step = min(compute_vlasov_dt(sim), t_end - sim.t)
        dt_step > 1.0e-12 || break
        step!(sim; dt = dt_step)
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    xr_all, ni_all = _boltzx_cell_avg_1d(sim, sim.fields.n[1])
    _, ux_all = _boltzx_cell_avg_1d(sim, sim.fields.ux[1])
    _, by_all = _boltzx_cell_avg_1d(sim, sim.fields.By[1])
    pe_all = Te0 .* max.(ni_all, 0.0) .^ spec.gamma

    # Scalar isotropic ion pressure from phase space
    pi_all = zeros(Float64, length(xr_all))
    dom = AMReX.domain(geom)
    rx_dom, _, _ = AMReX.bounds(dom)
    ilo = first(rx_dom)
    bx = sim.basis_f64
    AMReX.each_fab(sim.fields.ux[1]; tiling = false) do mfi, _, ux_a
        gid = Int(AMReX.index(mfi))
        patch = sim.phase[1].patches[gid]
        uy_a = AMReX.array4(sim.fields.uy[1], mfi)
        uz_a = AMReX.array4(sim.fields.uz[1], mfi)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            idx_x = ci - ilo + 1
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ax in 1:grid.P
                ux = Float64(ux_a[ci, 0, 0, ax]); uy = Float64(uy_a[ci, 0, 0, ax]); uz = Float64(uz_a[ci, 0, 0, ax])
                wx_loc = 0.5 * Float64(bx.w[ax])
                s_tr = 0.0
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    wf = vol_v * Float64(wv[β] * wv[γ] * wv[δ]) * Float64(f[β, γ, δ, ax, b])
                    s_tr += wf * ((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2)
                end
                pi_all[idx_x] += wx_loc * (s_tr / 3.0)
            end
        end
    end
    p_all = pe_all .+ pi_all

    mask = findall(x -> abs(x) <= 0.5 * L + 1.0e-9, xr_all)
    xr = xr_all[mask] .+ 0.5 * L
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :brio_wu_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => length(xr), "dx_di" => dx, "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni_all[mask], "ux" => ux_all[mask], "by" => by_all[mask], "p" => p_all[mask],
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Ny = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (4, 4, 4) : (6, 6, 6)
    P = 2
    vmax = 4.0
    eq_c = harris_sheet_equilibrium(0.0, 0.0, spec)
    Te_code = eq_c.Te
    Ti_code = eq_c.Ti

    bcs = DomainBoundaries2D(
        x_lo = FaceBC(:periodic), x_hi = FaceBC(:periodic),
        y_lo = FaceBC(:conducting_wall), y_hi = FaceBC(:conducting_wall),
    )
    sim = Simulation(;
        dim = 2,
        N_cells = (Nx, Ny),
        x_bounds = ((-0.5 * spec.Lx_di, 0.5 * spec.Lx_di), (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di)),
        Nv = Nv,
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        P = P, Pv = Pv,
        FT = Float64,
        max_grid_size = max(8, max(Nx, Ny)),
        periodic = (true, false),
        bcs = bcs,
        Te = Te_code,
        electron_model = :isothermal,
        eta = 0.005, eta_h = 0.001,
        stepper = :lowstorage_rk2,
        cfl = 0.4, n_subcycles = 6,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx_v = AMReX.cell_sizes(geom)
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w

    AMReX.each_fab(sim.fields.Bx[1]; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(sim.fields.By[1], mfi)
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx, ay in 1:P, ax in 1:P
            x = plo[1] + dx_v[1] * (i + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = plo[2] + dx_v[2] * (j + 0.5 * (Float64(ξ[ay]) + 1.0))
            eq = harris_sheet_equilibrium(x, y, spec)
            sp = (ay - 1) * P + ax
            bx_a[i, j, 0, sp] = eq.Bx
            by_a[i, j, 0, sp] = eq.By
            bz_a[i, j, 0, sp] = 0.0
        end
    end

    uz_h = -(2.0 * Ti_code) / (spec.B0 * spec.lambda_di)
    vth2 = 2.0 * Ti_code
    function quad_1d(d::Int, u0::Float64)
        q = 0.0
        for iv in 1:Nv[d], a in 1:P
            v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[a]) + 1.0))
            q += Float64(wv[a]) * exp(-(v - u0)^2 / vth2)
        end
        return 0.5 * Float64(grid.dv[d]) * q
    end
    norm_h = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, uz_h))
    norm_b = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, 0.0))

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            cj = Int(coords[2, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ay in 1:P, ax in 1:P
                y = plo[2] + dx_v[2] * (cj + 0.5 * (Float64(ξ[ay]) + 1.0))
                nh = spec.n0 / cosh(y / spec.lambda_di)^2
                for δ in 1:P
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    ez_h = exp(-(vz - uz_h)^2 / vth2)
                    ez_b = exp(-vz^2 / vth2)
                    for γ in 1:P
                        vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                        ey = exp(-vy^2 / vth2)
                        for β in 1:P
                            vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                            ex = exp(-vx^2 / vth2)
                            patch.f[β, γ, δ, (ay - 1) * P + ax, b] = nh * norm_h * ex * ey * ez_h + spec.nb * norm_b * ex * ey * ez_b
                        end
                    end
                end
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = Te_code, eta = sim.eta, n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, grid, bcs, 0)

    function _boltzx_gem_psi_max()
        _, yr, bx_mat = _boltzx_cell_avg_2d(sim, sim.fields.Bx[1])
        dy_c = yr[2] - yr[1]
        j_mid = argmin(abs.(yr))
        psi_mid = zeros(Float64, size(bx_mat, 1))
        @inbounds for i in 1:size(bx_mat, 1)
            s = 0.0
            for j in 1:j_mid
                s += bx_mat[i, j] * dy_c
            end
            psi_mid[i] = s
        end
        return maximum(psi_mid) - minimum(psi_mid)
    end

    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)
    diag_t = max(spec.t_end_wci / 25.0, 0.25)
    next_diag_t = diag_t

    function _rec!()
        dp = _boltzx_gem_psi_max()
        isnan(psi0_ref[]) && (psi0_ref[] = dp)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(sim.step))
        push!(dpsi_arr, abs(dp - psi0_ref[]))
        push!(etot_arr, d.kinetic_energy + d.magnetic_energy + 1.5 * Te_code * d.mass)
    end

    _rec!()
    while sim.t < spec.t_end_wci - 1.0e-12
        dt_step = min(compute_vlasov_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if sim.t >= next_diag_t - 1.0e-12 || sim.t >= spec.t_end_wci - 1.0e-12
            _rec!()
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += diag_t
            end
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    xr, yr, ni = _boltzx_cell_avg_2d(sim, sim.fields.n[1])
    _, _, bx = _boltzx_cell_avg_2d(sim, sim.fields.Bx[1])
    _, _, by = _boltzx_cell_avg_2d(sim, sim.fields.By[1])
    _, _, bz = _boltzx_cell_avg_2d(sim, sim.fields.Bz[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(dx_v[1]), "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 12 : 24
    Ny = spec.profile === :smoke ? 12 : 12
    Nv = (5, 5, 5)
    P = spec.profile === :smoke ? 3 : 4
    Pv = 3
    vmax = 2.5
    eq_c = force_free_equilibrium(0.0, 0.0, spec)
    Te_code = eq_c.Te
    Ti_code = eq_c.Ti

    bcs = DomainBoundaries2D(
        x_lo = FaceBC(:periodic), x_hi = FaceBC(:periodic),
        y_lo = FaceBC(:conducting_wall), y_hi = FaceBC(:conducting_wall),
    )
    sim = Simulation(;
        dim = 2,
        N_cells = (Nx, Ny),
        x_bounds = ((-0.5 * spec.Lx_di, 0.5 * spec.Lx_di), (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di)),
        Nv = Nv,
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        P = P, Pv = Pv,
        FT = Float64,
        max_grid_size = max(8, max(Nx, Ny)),
        periodic = (true, false),
        periodic_v = true,
        bcs = bcs,
        Te = Te_code,
        electron_model = :isothermal,
        eta = 0.0, eta_h = 0.0,
        upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
        stepper = :lowstorage_rk2,
        cfl = 0.4, n_subcycles = 0,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx_v = AMReX.cell_sizes(geom)
    ξ = sim.basis_f64.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    is_gpu = grid.is_gpu

    bx_h = is_gpu ? AMReX.pinned_multifab(sim.fields.Bx[1]; nghost = 0) : sim.fields.Bx[1]
    by_h = is_gpu ? AMReX.pinned_multifab(sim.fields.By[1]; nghost = 0) : sim.fields.By[1]
    bz_h = is_gpu ? AMReX.pinned_multifab(sim.fields.Bz[1]; nghost = 0) : sim.fields.Bz[1]
    AMReX.each_fab(bx_h; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(by_h, mfi)
        bz_a = AMReX.array4(bz_h, mfi)
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx, ay in 1:P, ax in 1:P
            x = plo[1] + dx_v[1] * (i + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = plo[2] + dx_v[2] * (j + 0.5 * (Float64(ξ[ay]) + 1.0))
            eq = force_free_equilibrium(x, y, spec)
            sp = (ay - 1) * P + ax
            bx_a[i, j, 0, sp] = eq.Bx
            by_a[i, j, 0, sp] = eq.By
            bz_a[i, j, 0, sp] = eq.Bz
        end
    end
    if is_gpu
        AMReX.copy_mf_to_device!(sim.fields.Bx[1], bx_h; nghost = 0, sync = true)
        AMReX.copy_mf_to_device!(sim.fields.By[1], by_h; nghost = 0, sync = true)
        AMReX.copy_mf_to_device!(sim.fields.Bz[1], bz_h; nghost = 0, sync = true)
    end

    vth2 = 2.0 * Ti_code
    function quad_1d(d::Int)
        q = 0.0
        for iv in 1:Nv[d], a in 1:Pv
            v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[a]) + 1.0))
            q += Float64(wv[a]) * exp(-v^2 / vth2)
        end
        return 0.5 * Float64(grid.dv[d]) * q
    end
    norm_b = 1.0 / (quad_1d(1) * quad_1d(2) * quad_1d(3))

    for patch in values(sim.phase[1].patches)
        coords = is_gpu ? Array(patch.block_coords) : patch.block_coords
        fh = is_gpu ? zeros(Float64, Pv, Pv, Pv, P * P, patch.n_active) : patch.f
        @inbounds for b in 1:patch.n_active
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                ez_b = exp(-vz^2 / vth2)
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    ey = exp(-vy^2 / vth2)
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        ex = exp(-vx^2 / vth2)
                        fv = spec.n0 * norm_b * ex * ey * ez_b
                        for ay in 1:P, ax in 1:P
                            fh[β, γ, δ, (ay - 1) * P + ax, b] = fv
                        end
                    end
                end
            end
        end
        is_gpu && copyto!(patch.f, fh)
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = Te_code, eta = sim.eta, n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, grid, bcs, 0)

    function _boltzx_ff_psi_max()
        _, yr, bx_mat = _boltzx_subcell_2d(sim, sim.fields.Bx[1])
        dy_c = yr[2] - yr[1]
        j_mid = size(bx_mat, 2) ÷ 2
        psi_mid = zeros(Float64, size(bx_mat, 1))
        @inbounds for i in 1:size(bx_mat, 1)
            s = 0.0
            for j in 1:j_mid
                s += bx_mat[i, j] * dy_c
            end
            psi_mid[i] = s
        end
        return maximum(psi_mid) - minimum(psi_mid)
    end

    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)
    n_samples = spec.profile === :smoke ? 25.0 : 60.0
    diag_t = max(spec.t_end_wci / n_samples, 0.2)
    next_diag_t = diag_t

    function _rec!()
        dp = _boltzx_ff_psi_max()
        isnan(psi0_ref[]) && (psi0_ref[] = dp)
        is_gpu && AMReX.sync_julia_stream!()
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(sim.step))
        push!(dpsi_arr, abs(dp - psi0_ref[]))
        push!(etot_arr, d.kinetic_energy + d.magnetic_energy + 1.5 * Te_code * d.mass)
    end

    _rec!()
    while sim.t < spec.t_end_wci - 1.0e-12
        dt_step = min(compute_vlasov_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if sim.t >= next_diag_t - 1.0e-12 || sim.t >= spec.t_end_wci - 1.0e-12
            _rec!()
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += diag_t
            end
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    is_gpu && AMReX.sync_julia_stream!()
    xr, yr, ni = _boltzx_subcell_2d(sim, sim.fields.n[1])
    _, _, bx = _boltzx_subcell_2d(sim, sim.fields.Bx[1])
    _, _, by = _boltzx_subcell_2d(sim, sim.fields.By[1])
    _, _, bz = _boltzx_subcell_2d(sim, sim.fields.Bz[1])
    _, _, ez = _boltzx_subcell_2d(sim, sim.fields.Ez[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => Nx * P, "ny" => Ny * P, "dx_di" => Float64(dx_v[1]) / P,
            "n_elem_x" => Nx, "n_elem_y" => Ny, "P" => P, "Pv" => Pv,
            "periodic_v" => true, "backend" => (is_gpu ? "gpu" : "cpu"),
            "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "ez" => ez),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    FT = Float32
    set_zero_subnormals(true)
    dx = spec.profile === :smoke ? 3.2 : 2.0
    Nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx)
    Ny = round(Int, (2.0 * spec.y_half_di) / dx)
    P = 2
    Pv = 2
    Nv = spec.profile === :smoke ? (4, 4, 4) : (10, 10, 10)
    v_bounds = ((-5.25, 7.0), (-5.25, 5.25), (-5.25, 5.25))
    p_i_sw = 0.5 * spec.beta_i
    p_e_sw = 0.5 * spec.beta_e
    vth_i = sqrt(p_i_sw)
    B_imf_vec = (0.0, spec.imf_sign, 0.0)
    E_sw_vec = (0.0, 0.0, -spec.imf_sign * spec.u_sw)

    bg = LineDipole2D(; center = (0.0, 0.0), moment = spec.m_dip, core_radius = 0.5 * spec.R_body_di)
    obs = SphericalObstacle(
        ; center = (0.0, 0.0, 0.0), radius = spec.R_body_di,
        particle_bc = :reservoir, field_bc = :conducting,
        reservoir_n = spec.rho_body_frac, reservoir_T = spec.t_body_frac * p_i_sw,
        reservoir_r_max = 4.8 * (spec.R_mp_di / 10.0), line_tied_B1 = true,
    )
    x_lo_bc = FaceBC(
        :inflow; n_sw = 1.0, u_sw = (spec.u_sw, 0.0, 0.0), vth_sw = vth_i,
        B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = true,
    )
    x_hi_bc = FaceBC(:outflow)
    y_face_bc = FaceBC(
        :inflow; n_sw = 1.0, u_sw = (spec.u_sw, 0.0, 0.0), vth_sw = vth_i,
        B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = false, field_kind = :outflow,
    )
    bcs = DomainBoundaries2D(; x_lo = x_lo_bc, x_hi = x_hi_bc, y_lo = y_face_bc, y_hi = y_face_bc)

    sim = Simulation(;
        dim = 2,
        N_cells = (Nx, Ny),
        x_bounds = ((spec.x_lo_di, spec.x_hi_di), (-spec.y_half_di, spec.y_half_di)),
        Nv = Nv,
        v_bounds = v_bounds,
        P = P, Pv = Pv,
        FT = FT,
        max_grid_size = 64,
        periodic = (false, false),
        cfl = 0.45,
        stepper = :boris_strang, field_solver = :explicit_rk3,
        use_limiter = true, limiter_mode = :zhang_shu,
        Te = p_e_sw, gamma_e = 5.0 / 3.0, electron_model = :adiabatic,
        eta = 0.005, upwind_fields = true, n_floor = 0.05,
        background_field = bg, bcs = bcs, obstacle = obs,
        sparse = false, adapt_sparse = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> begin
            f = magnetosphere_sw_taper(Float64(x), Float64(y), spec.R_mp_di, spec.tanh_width)
            spec.rho_body_frac + (1.0 - spec.rho_body_frac) * f
        end,
        u_fn = (x, y, z) -> begin
            f = magnetosphere_sw_taper(Float64(x), Float64(y), spec.R_mp_di, spec.tanh_width)
            (spec.u_sw * f, 0.0, 0.0)
        end,
        B_fn = (x, y, z) -> shielded_line_dipole_delta_B(
            Float64(x), Float64(y), spec.m_dip, B_imf_vec, spec.r_shield_1, spec.r_shield_2,
        ),
        vth = vth_i,
    )
    apply_obstacle_particles!(sim.phase[1], obs, sim.obstacle_masks[1], sim.basis_x, sim.basis_v, sim.grid, 0)
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, sim.grid, bcs, 0)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, sim.grid, 0;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
        eta = sim.eta, n_floor = sim.n_floor,
    )
    apply_domain_boundaries_E!(sim.fields, sim.grid, bcs, 0)
    apply_obstacle_fields!(sim.fields, obs, sim.obstacle_masks[1], sim.basis_f64, sim.grid, 0)

    while sim.t < spec.t_end_wci - 1.0e-12
        dt_step = min(compute_boris_dt(sim), spec.t_end_wci - sim.t)
        step!(sim; dt = dt_step)
    end

    xr, yr, ni = _boltzx_cell_avg_2d(sim, sim.fields.n[1])
    ne = copy(ni)
    rhoq = zeros(Float64, size(ni))
    _, _, bx1 = _boltzx_cell_avg_2d(sim, sim.fields.Bx[1])
    _, _, by1 = _boltzx_cell_avg_2d(sim, sim.fields.By[1])
    _, _, bz = _boltzx_cell_avg_2d(sim, sim.fields.Bz[1])
    _, _, ex = _boltzx_cell_avg_2d(sim, sim.fields.Ex[1])
    _, _, ey = _boltzx_cell_avg_2d(sim, sim.fields.Ey[1])
    _, _, ez = _boltzx_cell_avg_2d(sim, sim.fields.Ez[1])
    bx, by = if sim.fields.has_B0
        _, _, b0x = _boltzx_cell_avg_2d(sim, sim.fields.B0x[1])
        _, _, b0y = _boltzx_cell_avg_2d(sim, sim.fields.B0y[1])
        bx1 .+ b0x, by1 .+ b0y
    else
        bx1, by1
    end
    epar = zeros(Float64, size(ni))
    inv_Esw = 1.0 / abs(spec.u_sw)
    @inbounds for j in eachindex(yr), i in eachindex(xr)
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => length(xr), "ny" => length(yr), "dx_di" => Float64(xr[2] - xr[1]), "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(sim.step)], "t" => [sim.t]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 8 : 16
    Ny = Nx
    Nv = spec.profile === :smoke ? (4, 4, 4) : (6, 6, 6)
    P = 3
    Pv = 3
    vth = sqrt(0.5 * spec.beta_i)
    vmax = max(2.0, 5.5 * vth + 2.0 * spec.du)
    Te_code = 0.5 * spec.beta_e

    sim = Simulation(;
        dim = 2,
        N_cells = (Nx, Ny),
        x_bounds = ((0.0, spec.L_di), (0.0, spec.L_di)),
        Nv = Nv,
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        P = P, Pv = Pv,
        FT = Float64,
        max_grid_size = max(4, Nx ÷ 2),
        periodic = (true, true),
        Te = Te_code,
        gamma_e = spec.gamma,
        electron_model = :isothermal,
        eta = 0.002, eta_h = 0.0,
        stepper = :boris_strang, field_solver = :explicit_rk3,
        cfl = 0.4, n_subcycles = 6,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx_v = AMReX.cell_sizes(geom)
    ξ = sim.basis_f64.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    vth2 = spec.beta_i

    AMReX.each_fab(sim.fields.Bx[1]; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(sim.fields.By[1], mfi)
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx, ay in 1:P, ax in 1:P
            x = plo[1] + dx_v[1] * (i + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = plo[2] + dx_v[2] * (j + 0.5 * (Float64(ξ[ay]) + 1.0))
            ic = orszag_tang_ic(x, y, spec)
            sp = (ay - 1) * P + ax
            bx_a[i, j, 0, sp] = ic.Bx
            by_a[i, j, 0, sp] = ic.By
            bz_a[i, j, 0, sp] = ic.Bz
        end
    end

    function _q1d(d::Int, u0::Float64)
        q = 0.0
        for iv in 1:Nv[d], a in 1:Pv
            v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[a]) + 1.0))
            q += Float64(wv[a]) * exp(-(v - u0)^2 / vth2)
        end
        return 0.5 * Float64(grid.dv[d]) * q
    end
    qz0 = _q1d(3, 0.0)

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            ci, cj = Int(coords[1, b]), Int(coords[2, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ay in 1:P, ax in 1:P
                x = plo[1] + dx_v[1] * (ci + 0.5 * (Float64(ξ[ax]) + 1.0))
                y = plo[2] + dx_v[2] * (cj + 0.5 * (Float64(ξ[ay]) + 1.0))
                ic = orszag_tang_ic(x, y, spec)
                norm_loc = ic.n / (_q1d(1, ic.ux) * _q1d(2, ic.uy) * qz0)
                sp = (ay - 1) * P + ax
                for δ in 1:Pv
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    ez = exp(-vz^2 / vth2)
                    for γ in 1:Pv
                        vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                        ey = exp(-(vy - ic.uy)^2 / vth2)
                        for β in 1:Pv
                            vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                            patch.f[β, γ, δ, sp, b] = norm_loc * exp(-(vx - ic.ux)^2 / vth2) * ey * ez
                        end
                    end
                end
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = Te_code, eta = sim.eta, n_floor = sim.n_floor)

    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!()
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(sim.step))
        push!(etot_arr, d.kinetic_energy + d.magnetic_energy + 1.5 * Te_code * d.mass)
    end
    _rec!()
    diag_t = spec.t_end_wci / 25.0
    next_diag_t = diag_t
    step_cnt = 0
    while sim.t < spec.t_end_wci - 1.0e-12 && step_cnt < 2000
        dt_step = min(compute_boris_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        step_cnt += 1
        if sim.t >= next_diag_t - 1.0e-12 || sim.t >= spec.t_end_wci - 1.0e-12 || step_cnt >= 2000
            _rec!()
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += diag_t
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    xr, yr, ni = _boltzx_cell_avg_2d(sim, sim.fields.n[1])
    _, _, bx = _boltzx_cell_avg_2d(sim, sim.fields.Bx[1])
    _, _, by = _boltzx_cell_avg_2d(sim, sim.fields.By[1])
    _, _, bz = _boltzx_cell_avg_2d(sim, sim.fields.Bz[1])
    _, _, ex = _boltzx_cell_avg_2d(sim, sim.fields.Ex[1])
    _, _, ey = _boltzx_cell_avg_2d(sim, sim.fields.Ey[1])
    _, _, ez = _boltzx_cell_avg_2d(sim, sim.fields.Ez[1])
    epar = zeros(Float64, Nx, Ny)
    @inbounds for j in 1:Ny, i in 1:Nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(dx_v[1]), "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltzx_landau_1d(spec::LandauDamping1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (24, 1, 1) : (48, 1, 1)
    k = spec.k_ld
    Lx = 2π / k
    sim = Simulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, Lx),),
        Nv = Nv, v_bounds = ((-6.0, 6.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 4, Pv = 4, FT = Float64, max_grid_size = max(8, Nx ÷ 2),
        stepper = :poisson_rk2, cfl = 0.25, qm = 1.0, Bx0 = 0.0, n_bg = 1.0, use_limiter = false,
    )
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx_v = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    norm_vx = 1.0 / sqrt(2π)
    norm_vyz = 0.25
    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b]); ivx = Int(coords[4, b])
            for ax in 1:grid.P
                x = plo[1] + dx_v[1] * (ci + 0.5 * (Float64(ξx[ax]) + 1.0))
                n_loc = 1.0 + spec.amp * cos(k * x)
                for β in 1:grid.Pv
                    vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    fval = n_loc * norm_vx * exp(-0.5 * vx * vx) * norm_vyz
                    for δ in 1:grid.Pv, γ in 1:grid.Pv
                        f[β, γ, δ, ax, b] = fval
                        patch.f0[β, γ, δ, ax, b] = fval
                    end
                end
            end
        end
    end
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    solve_poisson!(sim.fields, sim.basis_f64, grid, 0; n_bg = sim.n_bg, method = sim.poisson_method)

    dt = min(compute_vlasov_dt(sim), 0.05)
    nsteps = max(4, ceil(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))
    t_arr = Float64[]
    step_arr = Float64[]
    ex_k1_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        _, im_sin = _boltzx_fourier_k1_1d(sim, sim.fields.Ex[1], Lx, k)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(ex_k1_arr, im_sin)
        push!(we_arr, d.electric_energy)
        push!(etot_arr, d.kinetic_energy + d.electric_energy)
    end
    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wpe - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr, ex_avg = _boltzx_cell_avg_1d(sim, sim.fields.Ex[1])
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :landau_damping_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_ld" => Float64(dx_v[1]), "n_steps" => sim.step, "t_final_wpe" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ex" => ex_avg),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "Ex_k1_re" => ex_k1_arr, "W_E" => we_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.t),
    )
end

function _run_boltzx_two_stream_1d(spec::TwoStream1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (24, 1, 1) : (48, 1, 1)
    k = spec.k_norm
    Lx = 2π / k
    sim = Simulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, Lx),),
        Nv = Nv, v_bounds = ((-4.0, 4.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 4, Pv = 4, FT = Float64, max_grid_size = max(8, Nx ÷ 2),
        stepper = :poisson_rk2, cfl = 0.25, qm = 1.0, Bx0 = 0.0, n_bg = 1.0, use_limiter = true,
    )
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx_v = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    norm_vx = 0.5 / (sqrt(2π) * spec.vth)
    norm_vyz = 0.25
    inv_2vth2 = 1.0 / (2.0 * spec.vth^2)
    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b]); ivx = Int(coords[4, b])
            for ax in 1:grid.P
                x = plo[1] + dx_v[1] * (ci + 0.5 * (Float64(ξx[ax]) + 1.0))
                pert = 1.0 + spec.amp * cos(k * x)
                for β in 1:grid.Pv
                    vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    fval = norm_vx * (exp(-((vx - spec.v0)^2) * inv_2vth2) + exp(-((vx + spec.v0)^2) * inv_2vth2)) * pert * norm_vyz
                    for δ in 1:grid.Pv, γ in 1:grid.Pv
                        f[β, γ, δ, ax, b] = fval
                        patch.f0[β, γ, δ, ax, b] = fval
                    end
                end
            end
        end
    end
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    solve_poisson!(sim.fields, sim.basis_f64, grid, 0; n_bg = sim.n_bg, method = sim.poisson_method)

    dt = min(compute_vlasov_dt(sim), 0.05)
    nsteps = max(4, ceil(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))
    t_arr = Float64[]
    step_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(we_arr, d.electric_energy)
        push!(etot_arr, d.kinetic_energy + d.electric_energy)
    end
    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wpe - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :two_stream_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_norm" => Float64(dx_v[1]), "n_steps" => sim.step, "t_final_wpe" => sim.t, "wall_s" => wall_s),
        coords = Dict{String, Vector{Float64}}(),
        fields = Dict{String, Array{Float64}}(),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "W_E" => we_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.t),
    )
end

function _run_boltzx_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    FT = Float64
    Nx = spec.profile === :smoke ? 16 : 24
    Ny = spec.profile === :smoke ? 10 : 16
    Nv = spec.profile === :smoke ? (3, 3, 2) : (4, 4, 3)
    P = 2
    Pv = 2
    p_i_sw = 0.5 * spec.beta_i
    p_e_sw = 0.5 * spec.beta_e
    vth_i = sqrt(p_i_sw)
    vmax_x = max(5.0, spec.u_sw + 4.0 * vth_i)
    vmax_yz = max(4.0, 4.5 * vth_i)
    B_imf_vec = (spec.B_imf_x, spec.B_imf_y, spec.B_imf_z)
    E_sw_vec = (0.0, spec.u_sw * spec.B_imf_z, -spec.u_sw * spec.B_imf_y)
    n_floor = 0.05

    obs = CylindricalObstacle(
        ; center = (spec.x_body_di, spec.y_body_di, 0.0), radius = spec.R_body_di,
        axis = :z, particle_bc = :absorbing, field_bc = :insulating,
    )
    x_lo_bc = FaceBC(
        :inflow; n_sw = 1.0, u_sw = (spec.u_sw, 0.0, 0.0), vth_sw = vth_i,
        B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = false,
    )
    out_bc = FaceBC(:outflow)
    y_face_bc = FaceBC(
        :inflow; n_sw = 1.0, u_sw = (spec.u_sw, 0.0, 0.0), vth_sw = vth_i,
        B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = false, field_kind = :outflow,
    )
    bcs = DomainBoundaries2D(; x_lo = x_lo_bc, x_hi = out_bc, y_lo = y_face_bc, y_hi = y_face_bc)

    sim = Simulation(;
        dim = 2, N_cells = (Nx, Ny),
        x_bounds = ((spec.x_lo_di, spec.x_hi_di), (-spec.y_half_di, spec.y_half_di)),
        Nv = Nv,
        v_bounds = ((-vmax_x, vmax_x), (-vmax_yz, vmax_yz), (-vmax_yz, vmax_yz)),
        P = P, Pv = Pv, FT = FT, max_grid_size = 64,
        periodic = (false, false), cfl = 0.35,
        stepper = :boris_strang, field_solver = :explicit_rk3,
        use_limiter = true, limiter_mode = :zhang_shu,
        Te = p_e_sw, gamma_e = spec.gamma, electron_model = :adiabatic,
        eta = 0.008, upwind_fields = true, n_floor = n_floor,
        bcs = bcs, obstacle = obs, sparse = false, adapt_sparse = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> lunar_wake_ic(Float64(x), Float64(y), spec).in_body ? 0.0 : 1.0,
        u_fn = (x, y, z) -> (spec.u_sw, 0.0, 0.0),
        B_fn = (x, y, z) -> B_imf_vec,
        vth = vth_i,
    )
    apply_obstacle_particles!(sim.phase[1], obs, sim.obstacle_masks[1], sim.basis_x, sim.basis_v, sim.grid, 0)
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, sim.grid, bcs, 0)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, sim.grid, 0;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
        eta = sim.eta, n_floor = sim.n_floor,
    )
    apply_domain_boundaries_E!(sim.fields, sim.grid, bcs, 0)
    apply_obstacle_fields!(sim.fields, obs, sim.obstacle_masks[1], sim.basis_f64, sim.grid, 0)

    step_cnt_lw = 0
    while sim.t < spec.t_end_wci - 1.0e-12 && step_cnt_lw < 2000
        dt_step = min(compute_boris_dt(sim), 0.02, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        step_cnt_lw += 1
    end

    xr, yr, ni = _boltzx_cell_avg_2d(sim, sim.fields.n[1])
    _, _, bx = _boltzx_cell_avg_2d(sim, sim.fields.Bx[1])
    _, _, by = _boltzx_cell_avg_2d(sim, sim.fields.By[1])
    _, _, bz = _boltzx_cell_avg_2d(sim, sim.fields.Bz[1])
    _, _, ex = _boltzx_cell_avg_2d(sim, sim.fields.Ex[1])
    _, _, ey = _boltzx_cell_avg_2d(sim, sim.fields.Ey[1])
    _, _, ez = _boltzx_cell_avg_2d(sim, sim.fields.Ez[1])
    epar = zeros(Float64, size(ni))
    inv_Esw = 1.0 / max(abs(spec.u_sw), 1.0e-12)
    @inbounds for j in eachindex(yr), i in eachindex(xr)
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltzX.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => length(xr), "ny" => length(yr), "dx_di" => Float64(xr[2] - xr[1]), "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(sim.step)], "t" => [sim.t]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_one_boltzx(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_boltzx_wave_1d(spec, model, tier)
    elseif spec isa IawLandauSpec
        _run_boltzx_iaw_1d(spec, model, tier)
    elseif spec isa PcaiSpec
        _run_boltzx_pcai_1d(spec, model, tier)
    elseif spec isa BrioWuShockSpec
        _run_boltzx_brio_wu_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_boltzx_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        _run_boltzx_forcefree_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_boltzx_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_boltzx_orszag_tang_2d(spec, model, tier)
    elseif spec isa LandauDamping1DSpec
        _run_boltzx_landau_1d(spec, model, tier)
    elseif spec isa TwoStream1DSpec
        _run_boltzx_two_stream_1d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_boltzx_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoBoltzX"))
    end
    write_benchmark_result(out_dir, res)
    return nothing
end

function main()
    cfg = TOML.parsefile(ARGS[1])
    if AMReX.is_gpu_build()
        @eval using CUDA, KernelAbstractions, Adapt, Krylov
        !AMReX.amrex_initialized() && Base.invokelatest(AMReX.amrex_init; arena_init_size = 1073741824)
    else
        !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    end
    try
        if haskey(cfg, "runs")
            for item in cfg["runs"]
                try
                    Base.invokelatest(_run_one_boltzx, item)
                catch ex
                    @error "BoltzX benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
                end
            end
        else
            Base.invokelatest(_run_one_boltzx, cfg)
        end
    finally
        GC.gc()
        AMReX.amrex_initialized() && AMReX.amrex_finalize()
    end
end

main()
