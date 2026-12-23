# ==============================================================================
# LingXiaoBoltz.jl Adapter for LingXiaoBenchmarks.jl
# Supports: hybrid_vlasov (1D3V & 2D3V DG Hybrid-Vlasov)
# ==============================================================================

using KernelAbstractions
using LingXiaoBase
using LingXiaoBoltz
using StaticArrays
using TOML

@inline function _boltz_v_basis(sim, FT::Type)
    Pv = size(sim.pool.f, 1)
    P = length(sim.basis.ξ)
    return Pv == P ? sim.basis : LingXiaoBoltz.BasisGLL.gll_basis(Val(Pv), FT)
end

function _boltz_fourier_k1_1d(sim::Simulation, arr::AbstractMatrix{<:Real}, Lx::Float64, k::Float64)
    ξ = sim.basis.ξ
    w = sim.basis.w
    P = length(ξ)
    Nx = size(arr, 2)
    dx = Float64(sim.grid.dx)
    xmin = Float64(sim.grid.xmin)
    re = 0.0
    imv = 0.0
    @inbounds for ix in 1:Nx, ax in 1:P
        x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξ[ax]) + 1.0) * dx
        wt = 0.5 * dx * Float64(w[ax])
        v = Float64(arr[ax, ix])
        re += v * cos(k * x) * wt
        imv += v * sin(k * x) * wt
    end
    return (2.0 / Lx) * re, (2.0 / Lx) * imv
end

function _boltz_cell_avg_1d(arr::AbstractMatrix{<:Real}, w::AbstractVector)
    P, nx = size(arr)
    out = Vector{Float64}(undef, nx)
    @inbounds for ix in 1:nx
        s = 0.0
        for ax in 1:P
            s += 0.5 * Float64(w[ax]) * Float64(arr[ax, ix])
        end
        out[ix] = s
    end
    return out
end

function _boltz_cell_avg_2d(arr::AbstractArray{<:Real, 4}, w::AbstractVector)
    P, _, nx, ny = size(arr)
    out = Matrix{Float64}(undef, nx, ny)
    @inbounds for iy in 1:ny, ix in 1:nx
        s = 0.0
        for ay in 1:P
            wy = Float64(w[ay])
            for ax in 1:P
                s += 0.25 * Float64(w[ax]) * wy * Float64(arr[ax, ay, ix, iy])
            end
        end
        out[ix, iy] = s
    end
    return out
end

function _boltz_gll_to_uniform_mat(ξ::AbstractVector)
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

function _boltz_subcell_2d(arr::AbstractArray{<:Real, 4}, ξ::AbstractVector)
    arr_h = arr isa Array ? arr : Array(arr)
    ξ_h = ξ isa Vector ? ξ : Array(ξ)
    P, _, nx, ny = size(arr_h)
    L = _boltz_gll_to_uniform_mat(ξ_h)
    out = Matrix{Float64}(undef, nx * P, ny * P)
    @inbounds for iy in 1:ny, ix in 1:nx
        ix0 = (ix - 1) * P
        iy0 = (iy - 1) * P
        for sy in 1:P, sx in 1:P
            val = 0.0
            for ay in 1:P
                ly = L[sy, ay]
                row = 0.0
                for ax in 1:P
                    row += L[sx, ax] * Float64(arr_h[ax, ay, ix, iy])
                end
                val += ly * row
            end
            out[ix0 + sx, iy0 + sy] = val
        end
    end
    return out
end

function _boltz_norm_v_factor(sim::Simulation, t_par::Float64, t_perp::Float64)
    grid = sim.grid
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    Pv = length(ξv)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    coords = Array(sim.pool.block_coords)
    n_act = sim.mgr.n_active
    norm_v = 0.0
    @inbounds for b in 1:n_act
        coords[1, b] == 1 || continue
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
            vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
            vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
            norm_v += Float64(wv[β] * wv[γ] * wv[δ]) * exp(-0.5 * (vx^2 / t_par + (vy^2 + vz^2) / t_perp))
        end
    end
    return max(norm_v * vol_v, 1.0e-30)
end

function _run_boltz_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hybrid_vlasov; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 16 : 32
    Nv = spec.profile === :smoke ? (6, 6, 6) : (8, 8, 8)
    P = 3
    Pv = 3
    Lx = 2π / spec.k_di
    k = spec.k_di
    s = Float64(spec.handedness)
    Te_code = 0.5 * spec.beta_e
    vth = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vmax = max(0.5, 6.0 * vth + 2.5 * spec.amp)

    w_pol = 0.5 * k^2 * (sqrt(1.0 + 4.0 / (k * k)) + s)
    u_fac = -k / w_pol

    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = P, Pv = Pv,
        x_bounds = (0.0, Lx),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        stepper = :lowstorage_rk2,
        cfl = 0.35,
        FT = Float64, FTF = Float64,
        Bx = 1.0, qm = 1.0,
        Te = Te_code, gamma_e = spec.gamma,
        electron_model = :isothermal,
        periodic_x = true, periodic_v = false,
    )

    (; grid, basis, pool, mgr, fields) = sim
    ξx = basis.ξ
    dx = Float64(grid.dx)
    xmin = Float64(grid.xmin)
    for ix in 1:Nx, ax in 1:P
        x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
        fields.By[ax, ix] = spec.amp * cos(k * x)
        fields.Bz[ax, ix] = -s * spec.amp * sin(k * x)
    end

    t_i = max(0.5 * spec.beta_i, 1.0e-4)
    norm_v = _boltz_norm_v_factor(sim, t_i, t_i)
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for ax in 1:P
            x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
            uy = u_fac * spec.amp * cos(k * x)
            uz = -s * u_fac * spec.amp * sin(k * x)
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        pool.f[β, γ, δ, ax, b] = exp(-0.5 * (vx^2 + (vy - uy)^2 + (vz - uz)^2) / t_i) / norm_v
                    end
                end
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = Te_code, gamma_e = spec.gamma, electron_model = :isothermal, periodic = true,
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
        re, imv = _boltz_fourier_k1_1d(sim, fields.By, Lx, k)
        ep = compute_energy_partition(sim; Te = Te_code, gamma_e = spec.gamma, electron_model = :isothermal)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, ep.E_tot)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te_code, gamma_e = spec.gamma,
            electron_model = :isothermal, apply_limiter = false,
        )
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    xr = Float64[xmin + (ix - 0.5) * dx for ix in 1:Nx]
    ni = _boltz_cell_avg_1d(fields.n, basis.w)
    by = _boltz_cell_avg_1d(fields.By, basis.w)
    bz = _boltz_cell_avg_1d(fields.Bz, basis.w)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_di" => dx, "n_steps" => nsteps, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltz_iaw_1d(spec::IawLandauSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hybrid_vlasov; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 12 : 16
    Nv = spec.profile === :smoke ? (16, 2, 2) : (24, 4, 4)
    P = spec.profile === :smoke ? 3 : 4
    Pv = P
    Lx = 2π / spec.k_di
    k = spec.k_di
    Ti_code = 0.5 * spec.beta_i
    Te_code = spec.Te_over_Ti * Ti_code
    vthi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    cs = sqrt(Te_code)
    vmax_x = max(5.5 * vthi, 4.5 * cs)
    vmax_yz = 4.5 * vthi

    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = P, Pv = Pv,
        x_bounds = (-0.5 * Lx, 0.5 * Lx),
        v_bounds = ((-vmax_x, vmax_x), (-vmax_yz, vmax_yz), (-vmax_yz, vmax_yz)),
        Bx = 0.0, Te = Te_code, gamma_e = spec.electron_gamma,
        electron_model = :isothermal,
        FT = Float64, FTF = Float64,
        periodic_x = true, periodic_v = false,
    )

    (; grid, basis, pool, mgr, fields) = sim
    ξx = basis.ξ
    dx = Float64(grid.dx)
    xmin = Float64(grid.xmin)
    norm_v = _boltz_norm_v_factor(sim, Ti_code, Ti_code)
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for ax in 1:P
            x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
            n_loc = 1.0 + spec.amp * cos(k * x)
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        pool.f[β, γ, δ, ax, b] = n_loc * exp(-0.5 * (vx^2 + vy^2 + vz^2) / Ti_code) / norm_v
                    end
                end
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = Te_code, gamma_e = spec.electron_gamma, electron_model = :isothermal, periodic = true,
    )

    dt = 0.08
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt))
    diag_every = max(1, fld(nsteps, 60))

    t_arr = Float64[]
    step_arr = Float64[]
    nre_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        compute_moments!(fields, pool, basis, grid, mgr)
        re, _ = _boltz_fourier_k1_1d(sim, fields.n .- 1.0, Lx, k)
        ep = compute_energy_partition(sim; Te = 0.0, gamma_e = 5.0 / 3.0, electron_model = :isothermal)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(nre_arr, re)
        push!(etot_arr, ep.E_tot)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = 2,
            Te = Te_code, gamma_e = spec.electron_gamma,
            electron_model = :isothermal, apply_limiter = false,
        )
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    xr = Float64[xmin + (ix - 0.5) * dx for ix in 1:Nx]
    ni = _boltz_cell_avg_1d(fields.n, basis.w)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :iaw_landau_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => Nx, "n_steps" => nsteps, "t_final_wci" => sim.t,
            "wall_s" => wall_s, "electron_gamma" => 1.0,
        ),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "n_k1_re" => nre_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _boltz_pcai_diagnostics(sim::Simulation)
    (; grid, basis, pool, mgr, fields) = sim
    compute_moments!(fields, pool, basis, grid, mgr)
    ξx = basis.ξ
    wx = basis.w
    P = length(ξx)
    dx = Float64(grid.dx)
    Nx = size(fields.By, 2)
    Lx = Nx * dx
    wb_sum = 0.0
    @inbounds for ix in 1:Nx, ax in 1:P
        wt = 0.5 * dx * Float64(wx[ax])
        wb_sum += 0.5 * (Float64(fields.By[ax, ix])^2 + Float64(fields.Bz[ax, ix])^2) * wt
    end
    wb = wb_sum / Lx

    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    Pv = length(ξv)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    coords = Array(pool.block_coords)
    m0 = 0.0
    q_par = 0.0
    q_perp = 0.0
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for ax in 1:P
            wx_loc = 0.5 * dx * Float64(wx[ax])
            ux = Float64(fields.ux[ax, ix])
            uy = Float64(fields.uy[ax, ix])
            uz = Float64(fields.uz[ax, ix])
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                dvz = vz - uz
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    dvy = vy - uy
                    w_yz = wx_loc * vol_v * Float64(wv[γ] * wv[δ])
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        dvx = vx - ux
                        wf = w_yz * Float64(wv[β]) * Float64(pool.f[β, γ, δ, ax, b])
                        m0 += wf
                        q_par += wf * (dvx * dvx)
                        q_perp += 0.5 * wf * (dvy * dvy + dvz * dvz)
                    end
                end
            end
        end
    end
    anis = q_perp / max(q_par, 1.0e-30)
    return wb, anis
end

function _run_boltz_pcai_1d(spec::PcaiSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hybrid_vlasov; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 8 : 12
    Nv = spec.profile === :smoke ? (8, 6, 6) : (12, 8, 8)
    P = spec.profile === :smoke ? 3 : 4
    Pv = P
    Lx = 2π / spec.k_di
    k = spec.k_di
    t_par = 0.5 * spec.beta_par_i
    t_perp = t_par * spec.anisotropy
    Te_code = 0.5 * spec.beta_e

    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = P, Pv = Pv,
        x_bounds = (0.0, Lx),
        v_bounds = ((-3.5, 3.5), (-5.5, 5.5), (-5.5, 5.5)),
        Bx = 1.0, Te = Te_code, gamma_e = spec.electron_gamma,
        electron_model = :isothermal,
        FT = Float64, FTF = Float64,
        periodic_x = true, periodic_v = false,
    )

    (; grid, basis, pool, mgr, fields) = sim
    ξx = basis.ξ
    dx = Float64(grid.dx)
    xmin = Float64(grid.xmin)
    for ix in 1:Nx, ax in 1:P
        x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
        fields.By[ax, ix] = sqrt(2.0) * spec.amp * cos(k * x)
        fields.Bz[ax, ix] = 0.0
    end

    norm_v = _boltz_norm_v_factor(sim, t_par, t_perp)
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for ax in 1:P
            x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
            uz = -sqrt(2.0) * spec.amp * sin(k * x)
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        pool.f[β, γ, δ, ax, b] = exp(-0.5 * (vx^2 / t_par + (vy^2 + (vz - uz)^2) / t_perp)) / norm_v
                    end
                end
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = Te_code, gamma_e = spec.electron_gamma, electron_model = :isothermal, periodic = true,
    )

    dt = min(compute_vlasov_dt(sim), 0.02)
    nsteps = max(4, ceil(Int, spec.t_end_wci / dt))
    diag_every = max(1, fld(nsteps, 60))

    t_arr = Float64[]
    step_arr = Float64[]
    wb_arr = Float64[]
    anis_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        wb, anis = _boltz_pcai_diagnostics(sim)
        ep = compute_energy_partition(sim; Te = Te_code, gamma_e = 5.0 / 3.0, electron_model = :isothermal)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(wb_arr, wb)
        push!(anis_arr, anis)
        push!(etot_arr, ep.E_tot)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te_code, gamma_e = spec.electron_gamma,
            electron_model = :isothermal, apply_limiter = false,
        )
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr = Float64[xmin + (ix - 0.5) * dx for ix in 1:Nx]
    ni = _boltz_cell_avg_1d(fields.n, basis.w)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :pcai_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "n_steps" => nsteps, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "W_Bperp" => wb_arr, "Tperp_Tpar" => anis_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltz_brio_wu_1d(spec::BrioWuShockSpec, model::String, tier::Symbol)
    t_wall0 = time()
    pad_factor = spec.profile === :smoke ? 1.25 : 1.75
    L = spec.L_di
    half_dom = 0.5 * pad_factor * L
    Nx = spec.profile === :smoke ? 48 : 80
    Nv = spec.profile === :smoke ? (5, 4, 4) : (6, 5, 5)
    P = 3
    Pv = 3
    Te0 = spec.Te_frac * spec.p_L / spec.rho_L

    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = P, Pv = Pv,
        x_bounds = (-half_dom, half_dom),
        v_bounds = ((-4.8, 4.8), (-4.8, 4.8), (-4.8, 4.8)),
        stepper = :lowstorage_rk2,
        limiter_mode = :subcell,
        cfl = 0.35,
        FT = Float64, FTF = Float64,
        Bx = spec.Bx, qm = 1.0,
        Te = Te0, gamma_e = spec.gamma,
        electron_model = :adiabatic,
        periodic_x = false, periodic_v = false,
    )

    (; grid, basis, pool, mgr, fields) = sim
    ξx = basis.ξ
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    coords = Array(pool.block_coords)
    dx = Float64(grid.dx)
    xmin = Float64(grid.xmin)

    # Seed discontinuous Riemann state mapped smoothly into [-0.5*L, 0.5*L] (jump at x=0)
    for ix in 1:Nx, ax in 1:P
        x = xmin + (ix - 1) * dx + 0.5 * (Float64(ξx[ax]) + 1.0) * dx
        fields.By[ax, ix] = x < 0.0 ? spec.By_L : spec.By_R
        fields.Bz[ax, ix] = 0.0
    end

    @inbounds for ix in 1:Nx
        x_mid = xmin + (ix - 0.5) * dx
        is_left = x_mid < 0.0
        n_loc = is_left ? spec.rho_L : spec.rho_R
        p_tot = is_left ? spec.p_L : spec.p_R
        pe_loc = Te0 * n_loc^spec.gamma
        ti_loc = max((p_tot - pe_loc) / n_loc, 1.0e-3)
        q_sum = 0.0
        for b in 1:mgr.n_active
            Int(coords[1, b]) == ix || continue
            ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                g = exp(-0.5 * (vx^2 + vy^2 + vz^2) / ti_loc)
                q_sum += Float64(wv[β] * wv[γ] * wv[δ]) * g
                for ax in 1:P
                    pool.f[β, γ, δ, ax, b] = g
                end
            end
        end
        sc_norm = n_loc / max(q_sum * vol_v, 1.0e-30)
        for b in 1:mgr.n_active
            Int(coords[1, b]) == ix || continue
            for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                pool.f[β, γ, δ, ax, b] *= sc_norm
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    initialize_electron_pressure!(fields, Te0; gamma_e = spec.gamma, electron_model = :adiabatic)
    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = Te0, gamma_e = spec.gamma, electron_model = :adiabatic, periodic = false,
    )

    bc = BoundaryCondition1D(left = :outflow, right = :outflow)
    t_end = spec.t_end_frac * L
    dt = min(compute_vlasov_dt(sim), 0.1)
    nsteps = max(4, ceil(Int, t_end / dt))
    for _ in 1:nsteps
        dt_step = min(compute_vlasov_dt(sim), t_end - sim.t)
        dt_step > 1.0e-12 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te0, gamma_e = spec.gamma,
            electron_model = :adiabatic, eta = 0.015, n_floor = 1.0e-4,
            boundary_cond = bc,
        )
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    xr_all = Float64[xmin + (ix - 0.5) * dx for ix in 1:Nx]
    ni_all = _boltz_cell_avg_1d(fields.n, basis.w)
    ux_all = _boltz_cell_avg_1d(fields.ux, basis.w)
    by_all = _boltz_cell_avg_1d(fields.By, basis.w)
    pe_all = _boltz_cell_avg_1d(fields.Pe, basis.w)

    # Ion pressure average on cell centers
    pi_all = zeros(Float64, Nx)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for ax in 1:P
            ux_loc = Float64(fields.ux[ax, ix])
            uy_loc = Float64(fields.uy[ax, ix])
            uz_loc = Float64(fields.uz[ax, ix])
            wx_loc = 0.5 * Float64(basis.w[ax])
            s_tr = 0.0
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                wf = vol_v * Float64(wv[β] * wv[γ] * wv[δ]) * Float64(pool.f[β, γ, δ, ax, b])
                s_tr += wf * ((vx - ux_loc)^2 + (vy - uy_loc)^2 + (vz - uz_loc)^2)
            end
            pi_all[ix] += wx_loc * (s_tr / 3.0)
        end
    end
    p_all = pe_all .+ pi_all

    mask = findall(x -> abs(x) <= 0.5 * L + 1.0e-9, xr_all)
    xr = xr_all[mask] .+ 0.5 * L
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :brio_wu_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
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

function _run_boltz_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Ny = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (4, 4, 4) : (6, 6, 6)
    P = 2
    Pv = 2
    vmax = 4.0
    eq_c = harris_sheet_equilibrium(0.0, 0.0, spec)
    Te_code = eq_c.Te
    Ti_code = eq_c.Ti

    sim = Simulation(
        CPU();
        dim = 2, P = P, Pv = Pv,
        Nx = Nx, Ny = Ny, Nv = Nv,
        x_bounds = (-0.5 * spec.Lx_di, 0.5 * spec.Lx_di),
        y_bounds = (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = Float64, FTF = Float64,
        stepper = :lowstorage_rk2, cfl = 0.4,
        periodic_x = true, periodic_y = false,
        Te = Te_code,
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; dx, dy) = grid
    ξ = basis.ξ
    w = basis.w
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w

    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        x = Float64(grid.xmin) + Float64(dx) * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
        y = Float64(grid.ymin) + Float64(dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
        eq = harris_sheet_equilibrium(x, y, spec)
        fields.Bx[ax, ay, ix, iy] = eq.Bx
        fields.By[ax, ay, ix, iy] = eq.By
        fields.Bz[ax, ay, ix, iy] = 0.0
    end

    uz_h = -(2.0 * Ti_code) / (spec.B0 * spec.lambda_di)
    vth2 = 2.0 * Ti_code
    function quad_1d(d::Int, u0::Float64)
        q = 0.0
        for iv in 1:Nv[d], a in 1:Pv
            v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[a]) + 1.0))
            q += Float64(wv[a]) * exp(-(v - u0)^2 / vth2)
        end
        return 0.5 * Float64(grid.dv[d]) * q
    end
    norm_h = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, uz_h))
    norm_b = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, 0.0))

    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        iy = Int(coords[2, b])
        ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
        for ay in 1:P, ax in 1:P
            y = Float64(grid.ymin) + Float64(dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
            nh = spec.n0 / cosh(y / spec.lambda_di)^2
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                ez_h = exp(-(vz - uz_h)^2 / vth2)
                ez_b = exp(-vz^2 / vth2)
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    ey = exp(-vy^2 / vth2)
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        ex = exp(-vx^2 / vth2)
                        pool.f[β, γ, δ, ax, ay, b] = nh * norm_h * ex * ey * ez_h + spec.nb * norm_b * ex * ey * ez_b
                    end
                end
            end
        end
    end

    bc = DomainBoundaries2D(
        x_min = PeriodicBoundary(),
        x_max = PeriodicBoundary(),
        y_min = ConductingWallBoundary(),
        y_max = ConductingWallBoundary(),
    )
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv; Te = Te_code, eta = 0.005, eta_h = 0.001, periodic = (true, false))
    apply_domain_boundaries_2d_fields!(fields, bc)

    iy_lo = Ny ÷ 2
    iy_hi = iy_lo + 1
    function _gem_psi_max()
        psi_mid = zeros(Float64, P, Nx)
        running = 0.0
        @inbounds for ix in 1:Nx
            for ax in 1:P
                s = 0.0
                for m in 1:P
                    by_m = 0.5 * (Float64(fields.By[m, P, ix, iy_lo]) + Float64(fields.By[m, 1, ix, iy_hi]))
                    s += Float64(basis.M_int[ax, m]) * (-by_m)
                end
                psi_mid[ax, ix] = running + 0.5 * Float64(dx) * s
            end
            running = psi_mid[P, ix]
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
        dp = _gem_psi_max()
        isnan(psi0_ref[]) && (psi0_ref[] = dp)
        ep = compute_energy_partition(sim; Te = Te_code, gamma_e = 5.0 / 3.0, electron_model = :isothermal)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(sim.step))
        push!(dpsi_arr, abs(dp - psi0_ref[]))
        push!(etot_arr, ep.E_tot)
    end

    _rec!()
    while sim.t < spec.t_end_wci - 1.0e-12
        dt_step = min(compute_vlasov_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te_code, eta = 0.005, eta_h = 0.001,
            boundary_cond = bc, apply_limiter = false,
        )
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
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    xr = Float64[Float64(grid.xmin) + (ix - 0.5) * Float64(dx) for ix in 1:Nx]
    yr = Float64[Float64(grid.ymin) + (iy - 0.5) * Float64(dy) for iy in 1:Ny]
    ni = _boltz_cell_avg_2d(fields.n, w)
    bx = _boltz_cell_avg_2d(fields.Bx, w)
    by = _boltz_cell_avg_2d(fields.By, w)
    bz = _boltz_cell_avg_2d(fields.Bz, w)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(dx), "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltz_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol; backend::Symbol = :cpu)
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
    eta_h = 0.0
    use_gpu = backend === :gpu
    arch = if use_gpu
        cuda_mod = Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
        Base.invokelatest(getproperty(cuda_mod, :CUDABackend))
    else
        CPU()
    end

    sim = Simulation(
        arch;
        dim = 2, P = P, Pv = Pv,
        Nx = Nx, Ny = Ny, Nv = Nv,
        x_bounds = (-0.5 * spec.Lx_di, 0.5 * spec.Lx_di),
        y_bounds = (-0.5 * spec.Ly_di, 0.5 * spec.Ly_di),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = Float64, FTF = Float64,
        stepper = :lowstorage_rk2, cfl = 0.4,
        periodic_x = true, periodic_y = false, periodic_v = true,
        Te = Te_code,
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; dx, dy) = grid
    ξ = Array(basis.ξ)
    w = Array(basis.w)
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w

    bx_h = use_gpu ? zeros(Float64, P, P, Nx, Ny) : fields.Bx
    by_h = use_gpu ? zeros(Float64, P, P, Nx, Ny) : fields.By
    bz_h = use_gpu ? zeros(Float64, P, P, Nx, Ny) : fields.Bz
    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        x = Float64(grid.xmin) + Float64(dx) * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
        y = Float64(grid.ymin) + Float64(dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
        eq = force_free_equilibrium(x, y, spec)
        bx_h[ax, ay, ix, iy] = eq.Bx
        by_h[ax, ay, ix, iy] = eq.By
        bz_h[ax, ay, ix, iy] = eq.Bz
    end
    if use_gpu
        copyto!(fields.Bx, bx_h)
        copyto!(fields.By, by_h)
        copyto!(fields.Bz, bz_h)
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

    coords = Array(pool.block_coords)
    f_h = use_gpu ? zeros(Float64, Pv, Pv, Pv, P, P, mgr.n_active) : pool.f
    @inbounds for b in 1:mgr.n_active
        ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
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
                        f_h[β, γ, δ, ax, ay, b] = fv
                    end
                end
            end
        end
    end
    use_gpu && copyto!(pool.f, f_h)

    bc = DomainBoundaries2D(
        x_min = PeriodicBoundary(),
        x_max = PeriodicBoundary(),
        y_min = ConductingWallBoundary(),
        y_max = ConductingWallBoundary(),
    )
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv; Te = Te_code, eta = 0.0, eta_h = eta_h, periodic = (true, false))
    apply_domain_boundaries_2d_fields!(fields, bc)

    function _ff_psi_max()
        bx_mat = _boltz_subcell_2d(fields.Bx, ξ)
        nx_s, ny_s = size(bx_mat)
        dy_s = Float64(dy) / P
        j_mid = ny_s ÷ 2
        psi_mid = zeros(Float64, nx_s)
        @inbounds for i in 1:nx_s
            s = 0.0
            for j in 1:j_mid
                s += bx_mat[i, j] * dy_s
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
        dp = _ff_psi_max()
        isnan(psi0_ref[]) && (psi0_ref[] = dp)
        ep = compute_energy_partition(sim; Te = Te_code, gamma_e = 5.0 / 3.0, electron_model = :isothermal, include_electric = false)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(sim.step))
        push!(dpsi_arr, abs(dp - psi0_ref[]))
        push!(etot_arr, ep.E_tot)
    end

    _rec!()
    while sim.t < spec.t_end_wci - 1.0e-12
        dt_step = min(compute_vlasov_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te_code, eta = 0.0, eta_h = eta_h,
            upwind_fields = true,
            boundary_cond = bc, apply_limiter = false,
        )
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
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    dx_sub = Float64(dx) / P
    dy_sub = Float64(dy) / P
    xr = Float64[Float64(grid.xmin) + (ix - 0.5) * dx_sub for ix in 1:(Nx * P)]
    yr = Float64[Float64(grid.ymin) + (iy - 0.5) * dy_sub for iy in 1:(Ny * P)]
    ni = _boltz_subcell_2d(fields.n, ξ)
    bx = _boltz_subcell_2d(fields.Bx, ξ)
    by = _boltz_subcell_2d(fields.By, ξ)
    bz = _boltz_subcell_2d(fields.Bz, ξ)
    ez = _boltz_subcell_2d(fields.Ez, ξ)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => Nx * P, "ny" => Ny * P, "dx_di" => dx_sub,
            "n_elem_x" => Nx, "n_elem_y" => Ny, "P" => P, "Pv" => Pv,
            "periodic_v" => true, "backend" => String(backend),
            "n_steps" => sim.step, "t_final_wci" => sim.t, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "ez" => ez),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t),
    )
end

function _run_boltz_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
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
    n_floor = 0.05
    eta = 0.005

    sim = Simulation(
        CPU();
        dim = 2, Nx = Nx, Ny = Ny, Nv = Nv, P = P, Pv = Pv,
        FT = FT, FTF = Float64,
        x_bounds = (spec.x_lo_di, spec.x_hi_di),
        y_bounds = (-spec.y_half_di, spec.y_half_di),
        v_bounds = v_bounds,
        periodic_x = false, periodic_y = false,
        stepper = :boris_strang, field_solver = :explicit_rk3,
        electron_model = :adiabatic,
        Te = p_e_sw, gamma_e = 5.0 / 3.0, cfl = 0.45, sparse = false,
    )

    dipole = LineDipole2D(; center = (0.0, 0.0), moment = spec.m_dip, core_radius = 0.5 * spec.R_body_di)
    obs = SphericalObstacle(
        ; center = (0.0, 0.0, 0.0), radius = spec.R_body_di,
        particle_bc = :reservoir, field_bc = :conducting,
        reservoir_n = spec.rho_body_frac, reservoir_T = spec.t_body_frac * p_i_sw,
        reservoir_r_max = 4.8 * (spec.R_mp_di / 10.0), line_tied_B1 = true, FT = FT,
    )
    x_min_bc = InflowBoundary(
        ; n0 = 1.0, u0 = (spec.u_sw, 0.0, 0.0), T0 = p_i_sw,
        B1_ext = B_imf_vec, shield_B0 = true, FT = FT,
    )
    x_max_bc = OutflowBoundary()
    y_face_bc = InflowBoundary(
        ; n0 = 1.0, u0 = (spec.u_sw, 0.0, 0.0), T0 = p_i_sw,
        B1_ext = B_imf_vec, shield_B0 = false, field_outflow = true, FT = FT,
    )
    bcs = DomainBoundaries2D(; x_min = x_min_bc, x_max = x_max_bc, y_min = y_face_bc, y_max = y_face_bc)

    B0x = zeros(Float64, P, P, Nx, Ny)
    B0y = zeros(Float64, P, P, Nx, Ny)
    B0z = zeros(Float64, P, P, Nx, Ny)
    ξ = sim.basis.ξ
    @inbounds for iy in 1:Ny
        yc = Float64(sim.grid.ymin) + Float64(iy - 1) * Float64(sim.grid.dy)
        for ix in 1:Nx
            xc = Float64(sim.grid.xmin) + Float64(ix - 1) * Float64(sim.grid.dx)
            for ay in 1:P
                y = yc + 0.5 * (Float64(ξ[ay]) + 1.0) * Float64(sim.grid.dy)
                for ax in 1:P
                    x = xc + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(sim.grid.dx)
                    b0 = evaluate_background_field(dipole, x, y)
                    B0x[ax, ay, ix, iy] = b0[1]
                    B0y[ax, ay, ix, iy] = b0[2]
                    B0z[ax, ay, ix, iy] = b0[3]
                    b1 = shielded_line_dipole_delta_B(x, y, spec.m_dip, B_imf_vec, spec.r_shield_1, spec.r_shield_2)
                    sim.fields.Bx[ax, ay, ix, iy] = b1[1]
                    sim.fields.By[ax, ay, ix, iy] = b1[2]
                    sim.fields.Bz[ax, ay, ix, iy] = b1[3]
                end
            end
        end
    end

    pool = sim.pool
    coords = pool.block_coords
    bv = _boltz_v_basis(sim, FT)
    ξv = bv.ξ
    wv = bv.w
    vth2_i = FT(2) * FT(p_i_sw)
    inv_vth2_i = one(FT) / vth2_i
    dvx, dvy, dvz = sim.grid.dv
    vx_min, vy_min, vz_min = sim.grid.vmin
    qy_0 = zero(FT); qz_0 = zero(FT)
    for ivy in 1:Nv[2], γ in 1:Pv
        vy = vy_min + dvy * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
        qy_0 += wv[γ] * exp(-vy^2 * inv_vth2_i)
    end
    qy_0 *= FT(0.5) * dvy
    for ivz in 1:Nv[3], δ in 1:Pv
        vz = vz_min + dvz * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
        qz_0 += wv[δ] * exp(-vz^2 * inv_vth2_i)
    end
    qz_0 *= FT(0.5) * dvz
    qyz_0 = qy_0 * qz_0
    function _norm_for_ux(ux_v)
        ux_ft = FT(ux_v)
        qx = zero(FT)
        for ivx in 1:Nv[1], β in 1:Pv
            vx = vx_min + dvx * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
            qx += wv[β] * exp(-(vx - ux_ft)^2 * inv_vth2_i)
        end
        qx *= FT(0.5) * dvx
        return one(FT) / max(FT(1.0e-12), qx * qyz_0)
    end

    @inbounds for b in 1:sim.mgr.n_active
        ix = Int(coords[1, b]); iy = Int(coords[2, b])
        ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
        yc = Float64(sim.grid.ymin) + Float64(iy - 1) * Float64(sim.grid.dy)
        xc = Float64(sim.grid.xmin) + Float64(ix - 1) * Float64(sim.grid.dx)
        for ay in 1:P
            y = yc + 0.5 * (Float64(ξ[ay]) + 1.0) * Float64(sim.grid.dy)
            for ax in 1:P
                x = xc + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(sim.grid.dx)
                f_tap = magnetosphere_sw_taper(x, y, spec.R_mp_di, spec.tanh_width)
                n_loc = FT(spec.rho_body_frac + (1.0 - spec.rho_body_frac) * f_tap)
                ux_loc = FT(spec.u_sw * f_tap)
                amp = n_loc * _norm_for_ux(ux_loc)
                for δ in 1:Pv
                    vz = vz_min + dvz * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
                    ez = exp(-vz^2 * inv_vth2_i)
                    for γ in 1:Pv
                        vy = vy_min + dvy * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
                        eyz = ez * exp(-vy^2 * inv_vth2_i)
                        for β in 1:Pv
                            vx = vx_min + dvx * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
                            pool.f[β, γ, δ, ax, ay, b] = amp * exp(-(vx - ux_loc)^2 * inv_vth2_i) * eyz
                        end
                    end
                end
            end
        end
    end

    apply_obstacle_particles_2d!(pool, obs, sim.grid, sim.basis, sim.mgr.n_active)
    compute_moments_2d!(sim.fields, pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = n_floor)
    apply_domain_boundaries_2d_fields!(sim.fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    compute_ohm_electric_field_2d!(
        sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
        Te = p_e_sw, gamma_e = 5.0 / 3.0, electron_model = :adiabatic,
        eta = eta, n_floor = n_floor, periodic = (false, false),
        B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work,
    )
    apply_domain_boundaries_2d_fields!(sim.fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    apply_obstacle_fields_2d!(sim.fields, obs, sim.grid, sim.basis; work = sim.work)

    while sim.t < spec.t_end_wci - 1.0e-12
        dt_auto = compute_boris_dt(sim; B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs)
        dt_step = min(dt_auto, spec.t_end_wci - sim.t)
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            boundary_cond = bcs, obstacle = obs,
            B0x = B0x, B0y = B0y, B0z = B0z,
            eta = eta, n_floor = n_floor,
            upwind_fields = true, upwind_iso_alpha = 0.5,
            apply_limiter = true, limiter_mode = :zhang_shu,
        )
    end

    w = sim.basis.w
    xr = Float64[Float64(sim.grid.xmin) + (i - 0.5) * Float64(sim.grid.dx) for i in 1:Nx]
    yr = Float64[Float64(sim.grid.ymin) + (j - 0.5) * Float64(sim.grid.dy) for j in 1:Ny]
    ni = _boltz_cell_avg_2d(sim.fields.n, w)
    ne = copy(ni)
    rhoq = zeros(Float64, Nx, Ny)
    bx = _boltz_cell_avg_2d(sim.fields.Bx, w) .+ _boltz_cell_avg_2d(B0x, w)
    by = _boltz_cell_avg_2d(sim.fields.By, w) .+ _boltz_cell_avg_2d(B0y, w)
    bz = _boltz_cell_avg_2d(sim.fields.Bz, w)
    ex = _boltz_cell_avg_2d(sim.fields.Ex, w)
    ey = _boltz_cell_avg_2d(sim.fields.Ey, w)
    ez = _boltz_cell_avg_2d(sim.fields.Ez, w)
    epar = zeros(Float64, Nx, Ny)
    inv_Esw = 1.0 / abs(spec.u_sw)
    @inbounds for j in 1:Ny, i in 1:Nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(sim.grid.dx), "n_steps" => sim.step, "t_final_wci" => Float64(sim.t), "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict{String, Vector{Float64}}("step" => Float64[sim.step], "t" => Float64[sim.t]),
        metrics = Dict{String, Float64}("wall_s" => wall_s, "t_final_wci" => Float64(sim.t)),
    )
end

function _run_boltz_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 8 : 16
    Ny = Nx
    Nv = spec.profile === :smoke ? (4, 4, 4) : (6, 6, 6)
    P = 2
    Pv = 2
    vth = sqrt(0.5 * spec.beta_i)
    vmax = max(2.0, 5.5 * vth + 2.0 * spec.du)
    Te_code = 0.5 * spec.beta_e

    sim = Simulation(
        CPU();
        dim = 2, P = P, Pv = Pv,
        Nx = Nx, Ny = Ny, Nv = Nv,
        x_bounds = (0.0, spec.L_di),
        y_bounds = (0.0, spec.L_di),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = Float64, FTF = Float64,
        stepper = :boris_strang, field_solver = :explicit_rk3, cfl = 0.4,
        periodic_x = true, periodic_y = true,
        Te = Te_code,
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; dx, dy) = grid
    ξ = basis.ξ
    w = basis.w
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    vth2 = spec.beta_i

    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        x = Float64(grid.xmin) + Float64(dx) * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
        y = Float64(grid.ymin) + Float64(dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
        ic = orszag_tang_ic(x, y, spec)
        fields.Bx[ax, ay, ix, iy] = ic.Bx
        fields.By[ax, ay, ix, iy] = ic.By
        fields.Bz[ax, ay, ix, iy] = ic.Bz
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

    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b]); iy = Int(coords[2, b])
        ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
        for ay in 1:P, ax in 1:P
            x = Float64(grid.xmin) + Float64(dx) * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = Float64(grid.ymin) + Float64(dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
            ic = orszag_tang_ic(x, y, spec)
            norm_loc = ic.n / (_q1d(1, ic.ux) * _q1d(2, ic.uy) * qz0)
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                ez = exp(-vz^2 / vth2)
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    ey = exp(-(vy - ic.uy)^2 / vth2)
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        ex = exp(-(vx - ic.ux)^2 / vth2)
                        pool.f[β, γ, δ, ax, ay, b] = norm_loc * ex * ey * ez
                    end
                end
            end
        end
    end

    bc = DomainBoundaries2D(
        x_min = PeriodicBoundary(), x_max = PeriodicBoundary(),
        y_min = PeriodicBoundary(), y_max = PeriodicBoundary(),
    )
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv; Te = Te_code, eta = 0.002, eta_h = 0.0, periodic = (true, true))

    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!()
        ep = compute_energy_partition(sim; Te = Te_code, gamma_e = spec.gamma, electron_model = :isothermal)
        push!(t_arr, Float64(sim.t))
        push!(step_arr, Float64(sim.step))
        push!(etot_arr, Float64(ep.E_tot))
    end
    _rec!()
    diag_t = spec.t_end_wci / 25.0
    next_diag = diag_t
    step_cnt = 0
    while sim.t < spec.t_end_wci - 1.0e-12 && step_cnt < 2000
        dt_step = min(compute_boris_dt(sim), spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            Te = Te_code, eta = 0.002, eta_h = 0.0,
            boundary_cond = bc, apply_limiter = false,
        )
        step_cnt += 1
        if sim.t >= next_diag - 1.0e-12 || sim.t >= spec.t_end_wci - 1.0e-12 || step_cnt >= 2000
            _rec!()
            while next_diag <= sim.t + 1.0e-12
                next_diag += diag_t
            end
        end
    end

    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    xr = Float64[Float64(grid.xmin) + (ix - 0.5) * Float64(dx) for ix in 1:Nx]
    yr = Float64[Float64(grid.ymin) + (iy - 0.5) * Float64(dy) for iy in 1:Ny]
    ni = _boltz_cell_avg_2d(fields.n, w)
    bx = _boltz_cell_avg_2d(fields.Bx, w)
    by = _boltz_cell_avg_2d(fields.By, w)
    bz = _boltz_cell_avg_2d(fields.Bz, w)
    ex = _boltz_cell_avg_2d(fields.Ex, w)
    ey = _boltz_cell_avg_2d(fields.Ey, w)
    ez = _boltz_cell_avg_2d(fields.Ez, w)
    epar = zeros(Float64, Nx, Ny)
    @inbounds for j in 1:Ny, i in 1:Nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(dx), "n_steps" => sim.step, "t_final_wci" => Float64(sim.t), "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict{String, Vector{Float64}}("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict{String, Float64}("wall_s" => wall_s, "t_final_wci" => Float64(sim.t)),
    )
end

function _run_boltz_landau_1d(spec::LandauDamping1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (24, 1, 1) : (48, 1, 1)
    k = spec.k_ld
    Lx = 2π / k
    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = 4, Pv = 4,
        x_bounds = (0.0, Lx),
        v_bounds = ((-6.0, 6.0), (-1.0, 1.0), (-1.0, 1.0)),
        stepper = :poisson_rk2, cfl = 0.25, FT = Float64, FTF = Float64,
        qm = -1.0, Bx = 0.0, periodic_x = true,
    )
    (; grid, basis, pool, mgr, fields) = sim
    (; ξ, w) = basis
    (; dx, dv, vmin) = grid
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    norm_vx = 1.0 / sqrt(2π)
    norm_vyz = 0.25

    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        ivx = pool.block_coords[2, b]
        for ax in 1:4
            x = Float64(grid.xmin) + (ix - 1) * Float64(dx) + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(dx)
            n_loc = 1.0 + spec.amp * cos(k * x)
            for β in 1:4
                vx = Float64(vmin[1]) + (ivx - 1) * Float64(dv[1]) + 0.5 * (Float64(ξv[β]) + 1.0) * Float64(dv[1])
                fval = n_loc * norm_vx * exp(-0.5 * vx^2) * norm_vyz
                for δ in 1:4, γ in 1:4
                    pool.f[β, γ, δ, ax, b] = fval
                end
            end
        end
    end
    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, dx, basis; q = -1.0, n0 = 1.0)

    function _we_kin()
        we = 0.0
        ke = 0.0
        @inbounds for ix in 1:Nx, ax in 1:4
            wt = 0.5 * Float64(dx) * Float64(w[ax])
            we += 0.5 * Float64(fields.Ex[ax, ix])^2 * wt
        end
        vol_v = Float64(dv[1] * dv[2] * dv[3]) * 0.125
        @inbounds for b in 1:mgr.n_active
            ix = Int(pool.block_coords[1, b])
            ivx = Int(pool.block_coords[2, b])
            for ax in 1:4, β in 1:4, γ in 1:4, δ in 1:4
                vx = Float64(vmin[1]) + (ivx - 1) * Float64(dv[1]) + 0.5 * (Float64(ξv[β]) + 1.0) * Float64(dv[1])
                wt_x = 0.5 * Float64(dx) * Float64(w[ax])
                wt_v = vol_v * Float64(wv[β] * wv[γ] * wv[δ])
                ke += 0.5 * vx^2 * Float64(pool.f[β, γ, δ, ax, b]) * wt_x * wt_v
            end
        end
        return we, ke
    end

    dt = min(compute_vlasov_dt(sim), 0.05)
    nsteps = max(4, ceil(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))
    t_arr = Float64[]
    step_arr = Float64[]
    ex_k1_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        _, im_sin = _boltz_fourier_k1_1d(sim, fields.Ex, Lx, k)
        we, ke = _we_kin()
        push!(t_arr, Float64(sim.t))
        push!(step_arr, Float64(istep))
        push!(ex_k1_arr, im_sin)
        push!(we_arr, we)
        push!(etot_arr, we + ke)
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

    xr = Float64[Float64(grid.xmin) + (ix - 0.5) * Float64(dx) for ix in 1:Nx]
    ex_avg = _boltz_cell_avg_1d(fields.Ex, w)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :landau_damping_1d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_ld" => Float64(dx), "n_steps" => sim.step, "t_final_wpe" => Float64(sim.t), "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ex" => ex_avg),
        timeseries = Dict{String, Vector{Float64}}(
            "step" => step_arr, "t" => t_arr,
            "Ex_k1_re" => ex_k1_arr, "W_E" => we_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict{String, Float64}("wall_s" => wall_s, "t_final_wpe" => Float64(sim.t)),
    )
end

function _run_boltz_two_stream_1d(spec::TwoStream1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 24
    Nv = spec.profile === :smoke ? (24, 1, 1) : (48, 1, 1)
    k = spec.k_norm
    Lx = 2π / k
    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv, P = 4, Pv = 4,
        x_bounds = (0.0, Lx),
        v_bounds = ((-4.0, 4.0), (-1.0, 1.0), (-1.0, 1.0)),
        stepper = :poisson_rk2, cfl = 0.25, FT = Float64, FTF = Float64,
        qm = -1.0, Bx = 0.0, periodic_x = true,
    )
    (; grid, basis, pool, mgr, fields) = sim
    (; ξ, w) = basis
    (; dx, dv, vmin) = grid
    bv = _boltz_v_basis(sim, Float64)
    ξv = bv.ξ
    wv = bv.w
    norm_vx = 0.5 / (sqrt(2π) * spec.vth)
    norm_vyz = 0.25
    inv_2vth2 = 1.0 / (2.0 * spec.vth^2)

    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        ivx = pool.block_coords[2, b]
        for ax in 1:4
            x = Float64(grid.xmin) + (ix - 1) * Float64(dx) + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(dx)
            pert = 1.0 + spec.amp * cos(k * x)
            for β in 1:4
                vx = Float64(vmin[1]) + (ivx - 1) * Float64(dv[1]) + 0.5 * (Float64(ξv[β]) + 1.0) * Float64(dv[1])
                fval = norm_vx * (exp(-((vx - spec.v0)^2) * inv_2vth2) + exp(-((vx + spec.v0)^2) * inv_2vth2)) * pert * norm_vyz
                for δ in 1:4, γ in 1:4
                    pool.f[β, γ, δ, ax, b] = fval
                end
            end
        end
    end
    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, dx, basis; q = -1.0, n0 = 1.0)

    function _we_kin()
        we = 0.0
        ke = 0.0
        @inbounds for ix in 1:Nx, ax in 1:4
            wt = 0.5 * Float64(dx) * Float64(w[ax])
            we += 0.5 * Float64(fields.Ex[ax, ix])^2 * wt
        end
        vol_v = Float64(dv[1] * dv[2] * dv[3]) * 0.125
        @inbounds for b in 1:mgr.n_active
            ix = Int(pool.block_coords[1, b])
            ivx = Int(pool.block_coords[2, b])
            for ax in 1:4, β in 1:4, γ in 1:4, δ in 1:4
                vx = Float64(vmin[1]) + (ivx - 1) * Float64(dv[1]) + 0.5 * (Float64(ξv[β]) + 1.0) * Float64(dv[1])
                wt_x = 0.5 * Float64(dx) * Float64(w[ax])
                wt_v = vol_v * Float64(wv[β] * wv[γ] * wv[δ])
                ke += 0.5 * vx^2 * Float64(pool.f[β, γ, δ, ax, b]) * wt_x * wt_v
            end
        end
        return we, ke
    end

    dt = min(compute_vlasov_dt(sim), 0.05)
    nsteps = max(4, ceil(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))
    t_arr = Float64[]
    step_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        we, ke = _we_kin()
        push!(t_arr, Float64(sim.t))
        push!(step_arr, Float64(istep))
        push!(we_arr, we)
        push!(etot_arr, we + ke)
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
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_norm" => Float64(dx), "n_steps" => sim.step, "t_final_wpe" => Float64(sim.t), "wall_s" => wall_s),
        coords = Dict{String, Vector{Float64}}(),
        fields = Dict{String, Array{Float64}}(),
        timeseries = Dict{String, Vector{Float64}}(
            "step" => step_arr, "t" => t_arr,
            "W_E" => we_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict{String, Float64}("wall_s" => wall_s, "t_final_wpe" => Float64(sim.t)),
    )
end

function _run_boltz_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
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
    n_floor = 0.05

    sim = Simulation(
        CPU();
        dim = 2, Nx = Nx, Ny = Ny, Nv = Nv, P = P, Pv = Pv,
        FT = FT, FTF = Float64,
        x_bounds = (spec.x_lo_di, spec.x_hi_di),
        y_bounds = (-spec.y_half_di, spec.y_half_di),
        v_bounds = ((-vmax_x, vmax_x), (-vmax_yz, vmax_yz), (-vmax_yz, vmax_yz)),
        periodic_x = false, periodic_y = false,
        stepper = :boris_strang, field_solver = :explicit_rk3,
        electron_model = :adiabatic,
        Te = p_e_sw, gamma_e = spec.gamma, cfl = 0.35, sparse = false,
    )

    obs = SphericalObstacle(
        ; center = (spec.x_body_di, spec.y_body_di, 0.0), radius = spec.R_body_di,
        particle_bc = :absorbing, field_bc = :insulating, FT = FT,
    )
    inflow = InflowBoundary(
        ; n0 = 1.0, u0 = (spec.u_sw, 0.0, 0.0), T0 = p_i_sw, B1_ext = B_imf_vec, FT = FT,
    )
    outflow = OutflowBoundary()
    bcs = DomainBoundaries2D(; x_min = inflow, x_max = outflow, y_min = outflow, y_max = outflow)

    (; fields, pool, grid, basis, mgr) = sim
    ξ = basis.ξ
    w = basis.w
    bv = _boltz_v_basis(sim, FT)
    ξv = bv.ξ
    wv = bv.w

    fill!(fields.Bx, spec.B_imf_x)
    fill!(fields.By, spec.B_imf_y)
    fill!(fields.Bz, spec.B_imf_z)

    vth2 = 2.0 * p_i_sw
    function _q1(d::Int, u0::Float64)
        q = 0.0
        for iv in 1:Nv[d], a in 1:Pv
            v = Float64(grid.vmin[d]) + Float64(grid.dv[d]) * ((iv - 1) + 0.5 * (Float64(ξv[a]) + 1.0))
            q += Float64(wv[a]) * exp(-(v - u0)^2 / vth2)
        end
        return 0.5 * Float64(grid.dv[d]) * q
    end
    norm_sw = 1.0 / (_q1(1, spec.u_sw) * _q1(2, 0.0) * _q1(3, 0.0))

    coords = Array(pool.block_coords)
    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b]); iy = Int(coords[2, b])
        ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
        for ay in 1:P, ax in 1:P
            x = Float64(grid.xmin) + Float64(grid.dx) * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = Float64(grid.ymin) + Float64(grid.dy) * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
            ic = lunar_wake_ic(x, y, spec)
            amp = ic.in_body ? 0.0 : norm_sw
            for δ in 1:Pv
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                ez = exp(-vz^2 / vth2)
                for γ in 1:Pv
                    vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    ey = exp(-vy^2 / vth2)
                    for β in 1:Pv
                        vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                        pool.f[β, γ, δ, ax, ay, b] = amp * exp(-(vx - spec.u_sw)^2 / vth2) * ey * ez
                    end
                end
            end
        end
    end

    apply_obstacle_particles_2d!(pool, obs, grid, basis, mgr.n_active)
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active; n_floor = n_floor)
    apply_domain_boundaries_2d_fields!(fields, bcs)
    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = p_e_sw, gamma_e = spec.gamma, electron_model = :adiabatic,
        eta = 0.008, n_floor = n_floor, periodic = (false, false), work = sim.work,
    )
    apply_obstacle_fields_2d!(fields, obs, grid, basis; work = sim.work)

    step_cnt_lw = 0
    while sim.t < spec.t_end_wci - 1.0e-12 && step_cnt_lw < 2000
        dt_step = min(compute_boris_dt(sim; obstacle = obs), 0.02, spec.t_end_wci - sim.t)
        dt_step > 0.0 || break
        step!(
            sim;
            dt = dt_step, n_sub = :auto,
            boundary_cond = bcs, obstacle = obs, periodic = false,
            Te = p_e_sw, gamma_e = spec.gamma, electron_model = :adiabatic,
            eta = 0.008, n_floor = n_floor, upwind_fields = true,
            apply_limiter = true, limiter_mode = :zhang_shu,
        )
        step_cnt_lw += 1
    end

    xr = Float64[Float64(grid.xmin) + (i - 0.5) * Float64(grid.dx) for i in 1:Nx]
    yr = Float64[Float64(grid.ymin) + (j - 0.5) * Float64(grid.dy) for j in 1:Ny]
    ni = _boltz_cell_avg_2d(fields.n, w)
    bx = _boltz_cell_avg_2d(fields.Bx, w)
    by = _boltz_cell_avg_2d(fields.By, w)
    bz = _boltz_cell_avg_2d(fields.Bz, w)
    ex = _boltz_cell_avg_2d(fields.Ex, w)
    ey = _boltz_cell_avg_2d(fields.Ey, w)
    ez = _boltz_cell_avg_2d(fields.Ez, w)
    epar = zeros(Float64, Nx, Ny)
    inv_Esw = 1.0 / max(abs(spec.u_sw), 1.0e-12)
    @inbounds for j in 1:Ny, i in 1:Nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoBoltz.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => Float64(grid.dx), "n_steps" => sim.step, "t_final_wci" => Float64(sim.t), "wall_s" => wall_s),
        coords = Dict("x" => xr, "y" => yr),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict{String, Vector{Float64}}("step" => Float64[sim.step], "t" => Float64[sim.t]),
        metrics = Dict{String, Float64}("wall_s" => wall_s, "t_final_wci" => Float64(sim.t)),
    )
end

function _run_one_boltz(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_boltz_wave_1d(spec, model, tier)
    elseif spec isa IawLandauSpec
        _run_boltz_iaw_1d(spec, model, tier)
    elseif spec isa PcaiSpec
        _run_boltz_pcai_1d(spec, model, tier)
    elseif spec isa BrioWuShockSpec
        _run_boltz_brio_wu_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_boltz_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        be = Symbol(get(cfg_item, "backend", "cpu"))
        if be === :gpu
            Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
            Base.invokelatest(_run_boltz_forcefree_2d, spec, model, tier; backend = be)
        else
            _run_boltz_forcefree_2d(spec, model, tier; backend = be)
        end
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_boltz_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_boltz_orszag_tang_2d(spec, model, tier)
    elseif spec isa LandauDamping1DSpec
        _run_boltz_landau_1d(spec, model, tier)
    elseif spec isa TwoStream1DSpec
        _run_boltz_two_stream_1d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_boltz_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoBoltz"))
    end
    write_benchmark_result(out_dir, res)
    return nothing
end

function main()
    cfg = TOML.parsefile(ARGS[1])
    if haskey(cfg, "runs")
        for item in cfg["runs"]
            try
                _run_one_boltz(item)
            catch ex
                @error "Boltz benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
            end
        end
    else
        _run_one_boltz(cfg)
    end
end

main()
