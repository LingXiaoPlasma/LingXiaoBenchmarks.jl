# ==============================================================================
# LingXiaoHermite.jl Adapter for LingXiaoBenchmarks.jl
# Supports: full_kinetic_hermite (2-species full-kinetic DG-Hermite Vlasov-Maxwell)
# ==============================================================================

using AMReX
using LingXiaoBase
using LingXiaoHermite
using TOML

function _hermite_fourier_k1_1d(sim::HermiteSimulation{1}, mf::AMReX.JlMultiFab, Lx_code::Float64, k_code::Float64; offset::Float64 = 0.0)
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)[1]
    plo = grid.prob_lo[1]
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w
    P = grid.P
    re = 0.0
    imv = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, s in 1:P
            x = plo + dx * (i + 0.5 * (Float64(ξ[s]) + 1.0))
            wt = 0.5 * dx * Float64(w[s])
            v = Float64(arr[i, 0, 0, s]) - offset
            re += v * cos(k_code * x) * wt
            imv += v * sin(k_code * x) * wt
        end
    end
    return (2.0 / Lx_code) * re, (2.0 / Lx_code) * imv
end

function _hermite_density_k1_1d(sim::HermiteSimulation{1}, si::Int, Lx_code::Float64, k_code::Float64)
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)[1]
    plo = grid.prob_lo[1]
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w
    P = grid.P
    st = sim.species_states[si]
    sp = st.species
    αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
    re = 0.0
    imv = 0.0
    if st isa SpeciesState
        for patch in st.patches
            C = patch.C
            rx = patch.rx
            @inbounds for (ix, i) in enumerate(rx), s in 1:P
                x = plo + dx * (i + 0.5 * (Float64(ξ[s]) + 1.0))
                wt = 0.5 * dx * Float64(w[s])
                dens = Float64(C[1, 1, 1, s, ix, 1, 1]) * αvol - 1.0
                re += dens * cos(k_code * x) * wt
                imv += dens * sin(k_code * x) * wt
            end
        end
    end
    return (2.0 / Lx_code) * re, (2.0 / Lx_code) * imv
end

function _hermite_cell_avg_1d_field(sim::HermiteSimulation{1}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    nx = grid.n_cells[1]
    dx = AMReX.cell_sizes(grid, grid.coupling_level)[1]
    plo = grid.prob_lo[1]
    w = sim.basis_f64.w
    P = grid.P
    ix_off = first(grid.dom_bounds[1]) - 1
    xr = Float64[plo + (i + 0.5) * dx for i in 0:(nx - 1)]
    vals = zeros(Float64, nx)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx
            acc = 0.0
            for s in 1:P
                acc += 0.5 * Float64(w[s]) * Float64(arr[i, 0, 0, s])
            end
            vals[i - ix_off] = acc
        end
    end
    return xr, vals
end

function _hermite_cell_avg_1d_density(sim::HermiteSimulation{1}, si::Int)
    grid = sim.grid
    nx = grid.n_cells[1]
    P = grid.P
    w = sim.basis_f64.w
    ix_off = first(grid.dom_bounds[1]) - 1
    st = sim.species_states[si]
    sp = st.species
    αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
    ni = zeros(Float64, nx)
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        @inbounds for (ix, i) in enumerate(rx)
            acc = 0.0
            for s in 1:P
                acc += 0.5 * Float64(w[s]) * Float64(C[1, 1, 1, s, ix, 1, 1]) * αvol
            end
            ni[i - ix_off] = acc
        end
    end
    return ni
end

function _hermite_gll_to_uniform_mat(ξ::AbstractVector)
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

function _hermite_subcell_2d_field(sim::HermiteSimulation{2}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    nx, ny = grid.n_cells[1], grid.n_cells[2]
    P = grid.P
    L = _hermite_gll_to_uniform_mat(sim.basis_f64.ξ)
    ix_off = first(grid.dom_bounds[1]) - 1
    jy_off = first(grid.dom_bounds[2]) - 1
    mat = zeros(Float64, nx * P, ny * P)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k = first(rz)
        @inbounds for j in ry, i in rx
            ix0 = (i - ix_off - 1) * P
            jy0 = (j - jy_off - 1) * P
            for sy in 1:P, sx in 1:P
                val = 0.0
                for ay in 1:P
                    ly = L[sy, ay]
                    row = 0.0
                    for ax in 1:P
                        s = (ay - 1) * P + ax
                        row += L[sx, ax] * Float64(arr[i, j, k, s])
                    end
                    val += ly * row
                end
                mat[ix0 + sx, jy0 + sy] = val
            end
        end
    end
    return mat
end

function _hermite_subcell_2d_density(sim::HermiteSimulation{2}, si::Int)
    grid = sim.grid
    nx, ny = grid.n_cells[1], grid.n_cells[2]
    P = grid.P
    nn = P * P
    L = _hermite_gll_to_uniform_mat(sim.basis_f64.ξ)
    ix_off = first(grid.dom_bounds[1]) - 1
    jy_off = first(grid.dom_bounds[2]) - 1
    st = sim.species_states[si]
    sp = st.species
    αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
    nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(sp)
    i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
    mat = zeros(Float64, nx * P, ny * P)
    for patch in st.patches
        C = patch.C
        rx, ry = patch.rx, patch.ry
        pnx, pny = length(rx), length(ry)
        ix0, jy0 = first(rx) - 1, first(ry) - 1
        @inbounds for jy in 1:pny, ix in 1:pnx
            ig0 = (ix0 + ix - ix_off - 1) * P
            jg0 = (jy0 + jy - jy_off - 1) * P
            cell_lin = (ix - 1) + pnx * (jy - 1)
            for sy in 1:P, sx in 1:P
                val = 0.0
                for ay in 1:P
                    ly = L[sy, ay]
                    row = 0.0
                    for ax in 1:P
                        s = (ay - 1) * P + ax
                        c0 = Float64(C[cell_lin * nn * nh + (s - 1) * nh + i000])
                        row += L[sx, ax] * c0
                    end
                    val += ly * row
                end
                mat[ig0 + sx, jg0 + sy] = val * αvol
            end
        end
    end
    return mat
end

function _hermite_cell_avg_2d_field(sim::HermiteSimulation{2}, mf::AMReX.JlMultiFab)
    grid = sim.grid
    nx, ny = grid.n_cells[1], grid.n_cells[2]
    P = grid.P
    nn = P * P
    w_cell = spatial_node_weights(sim.basis_f64, Val(2)) ./ 4.0
    ix_off = first(grid.dom_bounds[1]) - 1
    jy_off = first(grid.dom_bounds[2]) - 1
    mat = zeros(Float64, nx, ny)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k = first(rz)
        @inbounds for j in ry, i in rx
            acc = 0.0
            for s in 1:nn
                acc += Float64(w_cell[s]) * Float64(arr[i, j, k, s])
            end
            mat[i - ix_off, j - jy_off] = acc
        end
    end
    return mat
end

function _hermite_cell_avg_2d_density(sim::HermiteSimulation{2}, si::Int)
    grid = sim.grid
    nx, ny = grid.n_cells[1], grid.n_cells[2]
    P = grid.P
    nn = P * P
    w_cell = spatial_node_weights(sim.basis_f64, Val(2)) ./ 4.0
    ix_off = first(grid.dom_bounds[1]) - 1
    jy_off = first(grid.dom_bounds[2]) - 1
    st = sim.species_states[si]
    sp = st.species
    αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
    nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(sp)
    i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
    mat = zeros(Float64, nx, ny)
    for patch in st.patches
        C = patch.C
        rx, ry = patch.rx, patch.ry
        pnx, pny = length(rx), length(ry)
        ix0, jy0 = first(rx) - 1, first(ry) - 1
        @inbounds for jy in 1:pny, ix in 1:pnx
            ig = ix0 + ix - ix_off
            jg = jy0 + jy - jy_off
            cell_lin = (ix - 1) + pnx * (jy - 1)
            val = 0.0
            for s in 1:nn
                c0 = Float64(C[cell_lin * nn * nh + (s - 1) * nh + i000])
                val += Float64(w_cell[s]) * c0 * αvol
            end
            mat[ig, jg] = val
        end
    end
    return mat
end

function _build_inflow_hermite_vector(sp::HermiteSpecies, dens::Real, vx::Real, vy::Real, vz::Real, vtx::Real, vty::Real, vtz::Real)
    Mx, My, Mz = sp.M
    max_deg = max(Mx, My, Mz) - 1
    cx = Vector{Float64}(undef, Mx)
    cy = Vector{Float64}(undef, My)
    cz = Vector{Float64}(undef, Mz)
    fill_maxwellian_1d_coeffs!(cx, Mx, vx, vtx, Float64(sp.u[1]), Float64(sp.alpha[1]))
    fill_maxwellian_1d_coeffs!(cy, My, vy, vty, Float64(sp.u[2]), Float64(sp.alpha[2]))
    fill_maxwellian_1d_coeffs!(cz, Mz, vz, vtz, Float64(sp.u[3]), Float64(sp.alpha[3]))
    tbl = sp.mode_table
    if tbl === nothing
        vec = Vector{Float64}(undef, Mx * My * Mz)
        idx = 1
        @inbounds for p in 1:Mz, m in 1:My, n in 1:Mx
            vec[idx] = (n + m + p - 3) <= max_deg ? dens * cx[n] * cy[m] * cz[p] : 0.0
            idx += 1
        end
        return vec
    else
        vec = Vector{Float64}(undef, tbl.n_modes)
        @inbounds for h in 1:tbl.n_modes
            n, m, p = tbl.modes[h]
            vec[h] = (n + m + p) <= max_deg ? dens * cx[n + 1] * cy[m + 1] * cz[p + 1] : 0.0
        end
        return vec
    end
end

function _run_hermite_wave_1d(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 16 : 32
    Nv = spec.profile === :smoke ? (4, 4, 4) : (6, 6, 6)
    P = 3
    Lx_di = 2π / spec.k_di
    Lx_code = Lx_di * sc.L
    k_code = spec.k_di / sc.L
    s = Float64(spec.handedness)
    w_pol = 0.5 * spec.k_di^2 * (sqrt(1.0 + 4.0 / (spec.k_di^2)) + s)
    u_fac = -spec.k_di / w_pol

    vTi = max(thermal_speed_code(sc, spec.beta_i; species = :ion), 0.1 * sc.U)
    vTe = max(thermal_speed_code(sc, spec.beta_e; species = :electron), 0.1 * sc.U * sqrt(spec.mi_me))
    αi = ntuple(_ -> sqrt(2.0) * vTi, Val(3))
    αe = ntuple(_ -> sqrt(2.0) * vTe, Val(3))
    coll = NoCollisions()

    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, Nv = Nv, alpha = αe, collisions = coll, FT = Float64)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, Nv = Nv, alpha = αi, collisions = coll, FT = Float64)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, Lx_code),),
        species = [sp_e, sp_i], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = sc.wpe_wce, stepper = :ssprk3, maxwell_flux = :central,
    )

    by_fn(x, y, z) = spec.amp * cos(k_code * x)
    bz_fn(x, y, z) = -s * spec.amp * sin(k_code * x)
    vy_i_fn(x, y, z) = sc.U * u_fac * by_fn(x, y, z)
    vz_i_fn(x, y, z) = sc.U * u_fac * bz_fn(x, y, z)
    # J = curl(B) / wpe_wce => J/n = v_i - v_e, with B=(B0, amp cos(kx), -s amp sin(kx)):
    # (curl B)_y = -dBz/dx = s*k_code*amp*cos(kx); (curl B)_z = dBy/dx = -k_code*amp*sin(kx)
    vy_e_fn(x, y, z) = vy_i_fn(x, y, z) - (s * k_code * spec.amp / sc.wpe_wce) * cos(k_code * x)
    vz_e_fn(x, y, z) = vz_i_fn(x, y, z) - (-k_code * spec.amp / sc.wpe_wce) * sin(k_code * x)
    # E = -v_e x B_0 = (0, -v_ez B0, v_ey B0) with B0 = 1.0
    ey_fn(x, y, z) = -vz_e_fn(x, y, z)
    ez_fn(x, y, z) = vy_e_fn(x, y, z)

    init_fields!(sim; Bx = 1.0, By = by_fn, Bz = bz_fn, Ey = ey_fn, Ez = ez_fn)
    init_maxwellian!(sim, 1; density = 1.0, Vy = vy_e_fn, Vz = vz_e_fn)
    init_maxwellian!(sim, 2; density = 1.0, Vy = vy_i_fn, Vz = vz_i_fn)
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt_code = min(compute_cfl_dt(sim; cfl = 0.35), 0.08 * sc.T)
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 50))
    t_arr = Float64[]
    step_arr = Float64[]
    bre_arr = Float64[]
    bim_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        re, imv = _hermite_fourier_k1_1d(sim, sim.fields.By, Lx_code, k_code)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(bre_arr, re)
        push!(bim_arr, imv)
        push!(etot_arr, d.total_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr_code, by = _hermite_cell_avg_1d_field(sim, sim.fields.By)
    _, bz = _hermite_cell_avg_1d_field(sim, sim.fields.Bz)
    ni = _hermite_cell_avg_1d_density(sim, 2)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = spec_case_id(spec),
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_di" => Lx_di / Nx, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_code ./ sc.L),
        fields = Dict{String, Array{Float64}}("ni" => ni, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "B_k1_re" => bre_arr, "B_k1_im" => bim_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_iaw_1d(spec::IawLandauSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 12 : 16
    Nvx = spec.profile === :smoke ? 24 : 32
    P = 3
    Lx_di = 2π / spec.k_di
    Lx_code = Lx_di * sc.L
    k_code = spec.k_di / sc.L
    vTi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vTe = thermal_speed_code(sc, spec.Te_over_Ti * spec.beta_i; species = :electron)

    coll = CubicCollisions(0.5)
    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, Nv = (Nvx, 0, 0), alpha = (sqrt(2.0) * vTe, 1.0, 1.0), collisions = coll, FT = Float64)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, Nv = (Nvx, 0, 0), alpha = (sqrt(2.0) * vTi, 1.0, 1.0), collisions = coll, FT = Float64)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, Lx_code),),
        species = [sp_e, sp_i], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = sc.wpe_wce, stepper = :ssprk3, maxwell_flux = :central,
    )

    # Quasi-neutral 2-species IAW: n_e = n_i = 1 + amp cos(kx) => Ex(0) = 0
    dens_fn(x, y, z) = 1.0 + spec.amp * cos(k_code * x)
    init_fields!(sim; Ex = 0.0)
    init_maxwellian!(sim, 1; density = dens_fn, vTx = vTe, vTy = 1.0 / sqrt(2.0), vTz = 1.0 / sqrt(2.0))
    init_maxwellian!(sim, 2; density = dens_fn, vTx = vTi, vTy = 1.0 / sqrt(2.0), vTz = 1.0 / sqrt(2.0))
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt_code = compute_cfl_dt(sim; cfl = 0.35)
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 60))
    t_arr = Float64[]
    step_arr = Float64[]
    nre_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        re, _ = _hermite_density_k1_1d(sim, 2, Lx_code, k_code)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(nre_arr, re)
        push!(etot_arr, d.total_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr_code, _ = _hermite_cell_avg_1d_field(sim, sim.fields.Ex)
    ni = _hermite_cell_avg_1d_density(sim, 2)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :iaw_landau_1d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => Nx, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T,
            "wall_s" => wall_s, "electron_gamma" => 1.0,
        ),
        coords = Dict("x" => xr_code ./ sc.L),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "n_k1_re" => nre_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _hermite_pcai_diagnostics(sim::HermiteSimulation{1})
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)[1]
    Lx = grid.prob_hi[1] - grid.prob_lo[1]
    w = sim.basis_f64.w
    P = grid.P

    wb_sum = 0.0
    AMReX.each_fab(sim.fields.By) do mfi, vbx, by_a
        bz_a = AMReX.array4(sim.fields.Bz, mfi)
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx, s in 1:P
            wb_sum += 0.5 * dx * Float64(w[s]) * 0.5 * (Float64(by_a[i, 0, 0, s])^2 + Float64(bz_a[i, 0, 0, s])^2)
        end
    end
    wb = wb_sum / Lx

    st = sim.species_states[2]
    sp = st.species
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αvol = αx * αy * αz
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)
    m0 = 0.0; p_par = 0.0; p_perp = 0.0
    Mx, My, Mz = sp.M
    for patch in st.patches
        C = patch.C
        @inbounds for ix in 1:length(patch.rx), s in 1:P
            ws = 0.5 * dx * Float64(w[s]) * αvol
            c000 = Float64(C[1, 1, 1, s, ix, 1, 1])
            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, 1, 1]) : 0.0
            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, 1, 1]) : 0.0
            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, 1, 1]) : 0.0
            c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, 1, 1]) : 0.0
            c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, 1, 1]) : 0.0
            c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, 1, 1]) : 0.0
            nloc = c000
            abs(nloc) > 1.0e-30 || continue
            vx_m = αx * inv_sqrt2 * c100 / nloc
            vy_m = αy * inv_sqrt2 * c010 / nloc
            vz_m = αz * inv_sqrt2 * c001 / nloc
            v2x = 0.5 * αx^2 * c000 + αx^2 * inv_sqrt2 * c200
            v2y = 0.5 * αy^2 * c000 + αy^2 * inv_sqrt2 * c020
            v2z = 0.5 * αz^2 * c000 + αz^2 * inv_sqrt2 * c002
            m0 += ws * nloc
            p_par += ws * (v2x - nloc * vx_m^2)
            p_perp += 0.5 * ws * ((v2y - nloc * vy_m^2) + (v2z - nloc * vz_m^2))
        end
    end
    return wb, p_perp / max(p_par, 1.0e-30)
end

function _run_hermite_pcai_1d(spec::PcaiSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 8 : 16
    Nv = spec.profile === :smoke ? (5, 5, 5) : (7, 7, 7)
    P = 3
    Lx_di = 2π / spec.k_di
    Lx_code = Lx_di * sc.L
    k_code = spec.k_di / sc.L
    vTi_par = thermal_speed_code(sc, spec.beta_par_i; species = :ion)
    vTi_perp = vTi_par * sqrt(spec.anisotropy)
    vTe = thermal_speed_code(sc, max(spec.beta_e, 0.02); species = :electron)

    αi = (sqrt(2.0) * vTi_par, sqrt(2.0) * vTi_perp, sqrt(2.0) * vTi_perp)
    αe = (sqrt(2.0) * vTe, sqrt(2.0) * vTe, sqrt(2.0) * vTe)
    coll = CubicCollisions(0.5)

    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, Nv = Nv, alpha = αe, collisions = coll, FT = Float64)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, Nv = Nv, alpha = αi, collisions = coll, FT = Float64)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, Lx_code),),
        species = [sp_e, sp_i], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = sc.wpe_wce, stepper = :bs32, maxwell_flux = :central,
    )

    a = max(spec.amp, 1.0e-3)
    By_fn(x, y, z) = sqrt(2.0) * a * cos(k_code * x)
    Vz_i(x, y, z) = -sqrt(2.0) * sc.U * a * sin(k_code * x)
    Vz_e(x, y, z) = -sqrt(2.0) * sc.U * a * sin(k_code * x) + (sqrt(2.0) * k_code * a / sc.wpe_wce) * sin(k_code * x)
    Ey_fn(x, y, z) = -Vz_e(x, y, z)

    init_fields!(sim; Bx = 1.0, By = By_fn, Bz = 0.0, Ey = Ey_fn, Ez = 0.0)
    init_maxwellian!(sim, 1; density = 1.0, Vy = 0.0, Vz = Vz_e)
    init_maxwellian!(sim, 2; density = 1.0, Vy = 0.0, Vz = Vz_i)
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt_code = min(compute_cfl_dt(sim; cfl = 0.35), 0.05 * sc.T)
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 60))
    t_arr = Float64[]
    step_arr = Float64[]
    wb_arr = Float64[]
    anis_arr = Float64[]
    etot_arr = Float64[]

    function _rec!(istep::Int)
        wb, anis = _hermite_pcai_diagnostics(sim)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(wb_arr, wb)
        push!(anis_arr, anis)
        push!(etot_arr, d.total_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    xr_code, _ = _hermite_cell_avg_1d_field(sim, sim.fields.By)
    ni = _hermite_cell_avg_1d_density(sim, 2)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :pcai_1d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_code ./ sc.L),
        fields = Dict{String, Array{Float64}}("ni" => ni),
        timeseries = Dict(
            "step" => step_arr, "t" => t_arr,
            "W_Bperp" => wb_arr, "Tperp_Tpar" => anis_arr, "total_energy" => etot_arr,
        ),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_gem_2d(spec::GemReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 24 : 48
    Ny = spec.profile === :smoke ? 16 : 32
    Nv = spec.profile === :smoke ? (4, 4, 4) : (5, 5, 5)
    P = 2
    Lx_code = spec.Lx_di * sc.L
    Ly_code = spec.Ly_di * sc.L

    eq_c = harris_sheet_equilibrium(0.0, 0.0, spec)
    vTi = sc.U * sqrt(eq_c.Ti)
    vTe = sc.U * sqrt(eq_c.Te * spec.mi_me)
    αi = ntuple(_ -> sqrt(2.0) * vTi, Val(3))
    αe = ntuple(_ -> sqrt(2.0) * vTe, Val(3))
    coll = CubicCollisions(0.5)

    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, Nv = Nv, alpha = αe, collisions = coll, FT = Float64)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, Nv = Nv, alpha = αi, collisions = coll, FT = Float64)

    sim = HermiteSimulation(;
        dim = 2, N_cells = (Nx, Ny),
        x_bounds = ((-0.5 * Lx_code, 0.5 * Lx_code), (-0.5 * Ly_code, 0.5 * Ly_code)),
        periodic = (true, false),
        bc_type = :perfect_conductor,
        species = [sp_e, sp_i], P = P,
        max_grid_size = max(8, max(Nx, Ny)),
        wpe_wce = sc.wpe_wce, stepper = :bs32, maxwell_flux = :central,
    )

    f_i = spec.Ti_over_Te / (1.0 + spec.Ti_over_Te)
    f_e = -1.0 / (1.0 + spec.Ti_over_Te)

    init_fields!(
        sim;
        Bx = (x, y, z) -> harris_sheet_equilibrium(x / sc.L, y / sc.L, spec).Bx,
        By = (x, y, z) -> harris_sheet_equilibrium(x / sc.L, y / sc.L, spec).By,
        Bz = 0.0,
    )
    init_maxwellian!(
        sim, 1;
        density = (x, y, z) -> harris_sheet_equilibrium(x / sc.L, y / sc.L, spec).n,
        Vz = (x, y, z) -> begin
            eq = harris_sheet_equilibrium(x / sc.L, y / sc.L, spec)
            sc.U * f_e * (eq.Jz / eq.n)
        end,
    )
    init_maxwellian!(
        sim, 2;
        density = (x, y, z) -> harris_sheet_equilibrium(x / sc.L, y / sc.L, spec).n,
        Vz = (x, y, z) -> begin
            eq = harris_sheet_equilibrium(x / sc.L, y / sc.L, spec)
            sc.U * f_i * (eq.Jz / eq.n)
        end,
    )
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dy_di = spec.Ly_di / Ny
    function _hermite_gem_flux()
        bx = _hermite_cell_avg_2d_field(sim, sim.fields.Bx)
        j_mid = Ny ÷ 2
        psi_mid = zeros(Float64, Nx)
        @inbounds for i in 1:Nx
            s = 0.0
            for j in 1:j_mid
                s += bx[i, j] * dy_di
            end
            psi_mid[i] = s
        end
        return maximum(psi_mid) - minimum(psi_mid)
    end

    dt_code = min(compute_cfl_dt(sim; cfl = 0.35), 0.1 * sc.T)
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 25))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        psi = _hermite_gem_flux()
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, d.total_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    dx_di = spec.Lx_di / Nx
    xr_di = Float64[-0.5 * spec.Lx_di + (i - 0.5) * dx_di for i in 1:Nx]
    yr_di = Float64[-0.5 * spec.Ly_di + (j - 0.5) * dy_di for j in 1:Ny]
    ni = _hermite_cell_avg_2d_density(sim, 2)
    bx = _hermite_cell_avg_2d_field(sim, sim.fields.Bx)
    by = _hermite_cell_avg_2d_field(sim, sim.fields.By)
    bz = _hermite_cell_avg_2d_field(sim, sim.fields.Bz)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :gem_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => dx_di, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_di, "y" => yr_di),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_forcefree_2d(spec::ForceFreeReconnectionSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 20 : 32
    Ny = spec.profile === :smoke ? 10 : 16
    P = spec.profile === :smoke ? 2 : 3
    H_ord = 4
    Lx_code = spec.Lx_di * sc.L
    Ly_code = spec.Ly_di * sc.L

    vTi = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vTe = thermal_speed_code(sc, spec.beta_e; species = :electron)
    αi = ntuple(_ -> sqrt(2.0) * vTi, Val(3))
    αe = ntuple(_ -> 1.15 * sqrt(2.0) * vTe, Val(3))
    coll = CubicCollisions(0.05)

    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, mode_set = TotalDegreeModes(H_ord), alpha = αe, collisions = coll, FT = Float64)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, mode_set = TotalDegreeModes(H_ord), alpha = αi, collisions = coll, FT = Float64)

    sim = HermiteSimulation(;
        dim = 2, N_cells = (Nx, Ny),
        x_bounds = ((-0.5 * Lx_code, 0.5 * Lx_code), (-0.5 * Ly_code, 0.5 * Ly_code)),
        periodic = (true, false),
        bc_type = :perfect_conductor,
        species = [sp_e, sp_i], P = P,
        max_grid_size = max(8, max(Nx, Ny)),
        wpe_wce = sc.wpe_wce, stepper = :bs32, maxwell_flux = :central,
    )

    init_fields!(
        sim;
        Bx = (x, y, z) -> force_free_equilibrium(x / sc.L, y / sc.L, spec).Bx,
        By = (x, y, z) -> force_free_equilibrium(x / sc.L, y / sc.L, spec).By,
        Bz = (x, y, z) -> force_free_equilibrium(x / sc.L, y / sc.L, spec).Bz,
    )
    init_maxwellian!(
        sim, 1;
        density = (x, y, z) -> force_free_equilibrium(x / sc.L, y / sc.L, spec).n,
        Vx = (x, y, z) -> begin
            eq = force_free_equilibrium(x / sc.L, y / sc.L, spec)
            -sc.U * (eq.Jx / eq.n)
        end,
        Vy = 0.0,
        Vz = (x, y, z) -> begin
            eq = force_free_equilibrium(x / sc.L, y / sc.L, spec)
            -sc.U * (eq.Jz / eq.n)
        end,
        vTx = vTe, vTy = vTe, vTz = vTe,
    )
    init_maxwellian!(
        sim, 2;
        density = (x, y, z) -> force_free_equilibrium(x / sc.L, y / sc.L, spec).n,
        Vx = 0.0, Vy = 0.0, Vz = 0.0,
        vTx = vTi, vTy = vTi, vTz = vTi,
    )
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    nx_sub = Nx * P
    ny_sub = Ny * P
    dy_sub = spec.Ly_di / ny_sub
    function _hermite_ff_flux()
        bx = _hermite_subcell_2d_field(sim, sim.fields.Bx)
        j_mid = ny_sub ÷ 2
        psi_mid = zeros(Float64, nx_sub)
        @inbounds for i in 1:nx_sub
            s = 0.0
            for j in 1:j_mid
                s += bx[i, j] * dy_sub
            end
            psi_mid[i] = s
        end
        return maximum(psi_mid) - minimum(psi_mid)
    end

    dt_code = min(compute_cfl_dt(sim; cfl = 0.35), 0.1 * sc.T)
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    n_samples = spec.profile === :smoke ? 25 : 60
    diag_every = max(1, fld(nsteps, n_samples))
    t_arr = Float64[]
    step_arr = Float64[]
    dpsi_arr = Float64[]
    etot_arr = Float64[]
    psi0_ref = Ref(NaN)

    function _rec!(istep::Int)
        psi = _hermite_ff_flux()
        isnan(psi0_ref[]) && (psi0_ref[] = psi)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(dpsi_arr, abs(psi - psi0_ref[]))
        push!(etot_arr, d.total_energy)
    end

    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    er_arr = zeros(Float64, length(t_arr))
    for i in 2:length(t_arr)
        er_arr[i] = (dpsi_arr[i] - dpsi_arr[i - 1]) / max(t_arr[i] - t_arr[i - 1], 1.0e-12)
    end
    dx_sub = spec.Lx_di / nx_sub
    xr_di = Float64[-0.5 * spec.Lx_di + (i - 0.5) * dx_sub for i in 1:nx_sub]
    yr_di = Float64[-0.5 * spec.Ly_di + (j - 0.5) * dy_sub for j in 1:ny_sub]
    ni = _hermite_subcell_2d_density(sim, 2)
    bx = _hermite_subcell_2d_field(sim, sim.fields.Bx)
    by = _hermite_subcell_2d_field(sim, sim.fields.By)
    bz = _hermite_subcell_2d_field(sim, sim.fields.Bz)
    ez = _hermite_subcell_2d_field(sim, sim.fields.Ez) ./ sc.E
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :forcefree_reconnection_2d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}(
            "nx" => nx_sub, "ny" => ny_sub, "dx_di" => dx_sub,
            "n_elem_x" => Nx, "n_elem_y" => Ny, "P" => P,
            "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s,
        ),
        coords = Dict("x" => xr_di, "y" => yr_di),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "ez" => ez),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "delta_psi" => dpsi_arr, "E_R" => er_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_magnetosphere_2d(spec::ScaledMagnetosphere2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    va_over_c = 0.06
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = va_over_c)
    dx_di = spec.profile === :smoke ? 2.5 : 1.0
    P_order = 2
    H_order_e = spec.profile === :smoke ? 4 : 4
    H_order_i = spec.profile === :smoke ? 4 : 6

    nx = round(Int, (spec.x_hi_di - spec.x_lo_di) / dx_di)
    ny = round(Int, (2.0 * spec.y_half_di) / dx_di)
    x_lo_de, x_hi_de = spec.x_lo_di * sc.L, spec.x_hi_di * sc.L
    y_lo_de, y_hi_de = -spec.y_half_di * sc.L, spec.y_half_di * sc.L
    R_body_de = spec.R_body_di * sc.L
    R_collar_de = spec.R_collar_di * sc.L
    R_mp_de = spec.R_mp_di * sc.L

    B_imf_vec = (0.0, spec.imf_sign, 0.0)
    u_sw = spec.u_sw * sc.U
    E_sw_vec = (0.0, 0.0, -spec.imf_sign * u_sw)
    vth_i = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vth_e = thermal_speed_code(sc, spec.beta_e; species = :electron)

    α_e = max(sqrt(2.0) * vth_e, 0.44)
    α_i = max(sqrt(2.0) * vth_i, 0.18)
    coll_lm = LocalMaxwellianCollisions(4.0; power = 2, min_mode = 3)
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = sc.m_e, mode_set = TotalDegreeModes(H_order_e),
        u = (0.10, 0.0, 0.0), alpha = (α_e, α_e, α_e), collisions = coll_lm,
    )
    sp_i = HermiteSpecies(
        :i; q = 1.0, m = sc.m_i, mode_set = TotalDegreeModes(H_order_i),
        u = (0.12, 0.0, 0.0), alpha = (α_i, α_i, α_i), collisions = coll_lm,
    )

    c_in_e = _build_inflow_hermite_vector(sp_e, 1.0, u_sw, 0.0, 0.0, vth_e, vth_e, vth_e)
    c_in_i = _build_inflow_hermite_vector(sp_i, 1.0, u_sw, 0.0, 0.0, vth_i, vth_i, vth_i)
    bc_cfg = BoundaryConfig{2}(
        ;
        x_lo = FaceBoundary(:inflow; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true, C_in = [c_in_e, c_in_i]),
        x_hi = FaceBoundary(:outflow),
        y_lo = FaceBoundary(:absorbing; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true),
        y_hi = FaceBoundary(:absorbing; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true),
    )

    tau_collar_omega = 0.25 * sc.T
    c_collar_e = _build_inflow_hermite_vector(sp_e, spec.rho_body_frac, 0.0, 0.0, 0.0, sqrt(spec.t_body_frac) * vth_e, sqrt(spec.t_body_frac) * vth_e, sqrt(spec.t_body_frac) * vth_e)
    c_collar_i = _build_inflow_hermite_vector(sp_i, spec.rho_body_frac, 0.0, 0.0, 0.0, sqrt(spec.t_body_frac) * vth_i, sqrt(spec.t_body_frac) * vth_i, sqrt(spec.t_body_frac) * vth_i)
    body = BodyConfig(
        ;
        center = (0.0, 0.0, 0.0), R_body = R_body_de, R_collar = R_collar_de,
        tau_core = 1.0e-12, tau_collar_species = [tau_collar_omega, tau_collar_omega],
        c0_collar = [spec.rho_body_frac / α_e^3, spec.rho_body_frac / α_i^3],
        C_collar = [c_collar_e, c_collar_i],
        sigma_par_collar = 1.0, filter_strength = 0.01, filter_strength_fields = 0.005, n_floor = 0.05,
    )

    grid = HermiteGrid{2}(
        (nx, ny), ((x_lo_de, x_hi_de), (y_lo_de, y_hi_de));
        P = P_order, is_periodic = (false, false), max_grid_size = 64,
    )
    sim = HermiteSimulation(
        grid;
        species = [sp_e, sp_i], wpe_wce = sc.wpe_wce, cfl = 0.20,
        stepper = :imex_ars222, maxwell_flux = :upwind,
        bc_type = :outflow, bc_config = bc_cfg, body = body,
        glm_ch = 0.20, glm_cr = 0.18, glm_ce = 0.20, glm_ce_cr = 0.18,
    )

    m_dip_de = spec.m_dip * (sc.L * sc.L)
    r_soft2 = (0.5 * R_body_de)^2
    b0x_fn(x, y, z) = -2.0 * m_dip_de * x * y / max(x * x + y * y, r_soft2)^2
    b0y_fn(x, y, z) = m_dip_de * (x * x - y * y) / max(x * x + y * y, r_soft2)^2
    init_background_B!(sim.fields, sim.grid, sim.basis_f64; Bx = b0x_fn, By = b0y_fn, Bz = 0.0)

    r1_de = spec.r_shield_1 * sc.L
    r2_de = spec.r_shield_2 * sc.L
    bx1_fn(x, y, z) = shielded_line_dipole_delta_B(x, y, m_dip_de, B_imf_vec, r1_de, r2_de)[1]
    by1_fn(x, y, z) = shielded_line_dipole_delta_B(x, y, m_dip_de, B_imf_vec, r1_de, r2_de)[2]

    tanh_width_de = spec.tanh_width * sc.L
    n_init_fn(x, y, z) = spec.rho_body_frac + (1.0 - spec.rho_body_frac) * magnetosphere_sw_taper(x, y, R_mp_de, tanh_width_de)
    vx_init_fn(x, y, z) = u_sw * magnetosphere_sw_taper(x, y, R_mp_de, tanh_width_de)
    ez_init_fn(x, y, z) = -vx_init_fn(x, y, z) * (b0y_fn(x, y, z) + by1_fn(x, y, z))

    init_fields!(sim; Ex = 0.0, Ey = 0.0, Ez = ez_init_fn, Bx = bx1_fn, By = by1_fn, Bz = 0.0)
    init_maxwellian!(sim, 1; density = n_init_fn, Vx = vx_init_fn, Vy = 0.0, Vz = 0.0, vTx = vth_e, vTy = vth_e, vTz = vth_e)
    init_maxwellian!(sim, 2; density = n_init_fn, Vx = vx_init_fn, Vy = 0.0, Vz = 0.0, vTx = vth_i, vTy = vth_i, vTz = vth_i)
    apply_body_post_step!(sim, body, 1.0)
    fill_em_ghosts!(sim.fields, sim.grid; bc_type = sim.bc_type, bc_config = sim.bc_config, glm_B = true, glm_E = sim.glm_ce > 0.0)

    sim.dt = min(compute_cfl_dt(sim; include_plasma_stiffness = false), 0.35)
    t_end_code = spec.t_end_wci * sc.T
    while sim.t < t_end_code - 1.0e-12
        dt_step = min(sim.dt, t_end_code - sim.t)
        step!(sim; dt = dt_step)
    end

    xr_di = Float64[spec.x_lo_di + (i - 0.5) * dx_di for i in 1:nx]
    yr_di = Float64[-spec.y_half_di + (j - 0.5) * dx_di for j in 1:ny]
    ne = _hermite_cell_avg_2d_density(sim, 1)
    ni = _hermite_cell_avg_2d_density(sim, 2)
    rhoq = ni .- ne
    bx = _hermite_cell_avg_2d_field(sim, sim.fields.Bx) .+ _hermite_cell_avg_2d_field(sim, sim.fields.B0x)
    by = _hermite_cell_avg_2d_field(sim, sim.fields.By) .+ _hermite_cell_avg_2d_field(sim, sim.fields.B0y)
    bz = _hermite_cell_avg_2d_field(sim, sim.fields.Bz) .+ _hermite_cell_avg_2d_field(sim, sim.fields.B0z)
    ex = _hermite_cell_avg_2d_field(sim, sim.fields.Ex) ./ sc.E
    ey = _hermite_cell_avg_2d_field(sim, sim.fields.Ey) ./ sc.E
    ez = _hermite_cell_avg_2d_field(sim, sim.fields.Ez) ./ sc.E
    epar = zeros(Float64, nx, ny)
    inv_u_sw = 1.0 / abs(spec.u_sw)
    @inbounds for j in 1:ny, i in 1:nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-10 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_u_sw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx_di, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_di, "y" => yr_di),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "ne" => ne, "rhoq" => rhoq, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(sim.step)], "t" => [sim.t / sc.T]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_orszag_tang_2d(spec::OrszagTang2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    Nx = spec.profile === :smoke ? 12 : 32
    Ny = Nx
    P = 2
    Nv = spec.profile === :smoke ? (3, 3, 3) : (4, 4, 4)
    vth_e = thermal_speed_code(sc, spec.beta_e; species = :electron)
    vth_i = thermal_speed_code(sc, spec.beta_i; species = :ion)
    αe = max(sqrt(2.0) * vth_e, 0.20)
    αi = max(sqrt(2.0) * vth_i, 0.04)
    coll = CubicCollisions(1.0)
    sp_e = HermiteSpecies(:e; q = -1.0, m = sc.m_e, Nv = Nv, alpha = (αe, αe, αe), collisions = coll)
    sp_i = HermiteSpecies(:i; q = 1.0, m = sc.m_i, Nv = Nv, alpha = (αi, αi, αi), collisions = coll)
    L_code = spec.L_di * sc.L
    sim = HermiteSimulation(;
        dim = 2, N_cells = (Nx, Ny), x_bounds = ((0.0, L_code), (0.0, L_code)),
        species = [sp_e, sp_i], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = sc.wpe_wce, stepper = :bs32, maxwell_flux = :central,
    )

    init_fields!(
        sim;
        Bx = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).Bx * sc.B,
        By = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).By * sc.B,
        Bz = (x, y, z) -> spec.B_guide * sc.B,
        Ex = (x, y, z) -> begin
            ic = orszag_tang_ic(x / sc.L, y / sc.L, spec)
            uze = -ic.Jz / ic.n
            -(ic.uy * ic.Bz - uze * ic.By) * sc.E
        end,
        Ey = (x, y, z) -> begin
            ic = orszag_tang_ic(x / sc.L, y / sc.L, spec)
            uze = -ic.Jz / ic.n
            -(uze * ic.Bx - ic.ux * ic.Bz) * sc.E
        end,
        Ez = (x, y, z) -> begin
            ic = orszag_tang_ic(x / sc.L, y / sc.L, spec)
            -(ic.ux * ic.By - ic.uy * ic.Bx) * sc.E
        end,
    )
    init_maxwellian!(
        sim, 1;
        density = 1.0,
        Vx = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).ux * sc.U,
        Vy = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).uy * sc.U,
        Vz = (x, y, z) -> -(orszag_tang_ic(x / sc.L, y / sc.L, spec).Jz) * sc.U,
        vTx = vth_e, vTy = vth_e, vTz = vth_e,
    )
    init_maxwellian!(
        sim, 2;
        density = 1.0,
        Vx = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).ux * sc.U,
        Vy = (x, y, z) -> orszag_tang_ic(x / sc.L, y / sc.L, spec).uy * sc.U,
        Vz = 0.0,
        vTx = vth_i, vTy = vth_i, vTz = vth_i,
    )
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt_code = min(0.08, compute_cfl_dt(sim; cfl = 0.35))
    t_end_code = spec.t_end_wci * sc.T
    nsteps = max(4, ceil(Int, t_end_code / dt_code))
    diag_every = max(1, fld(nsteps, 25))
    t_arr = Float64[]
    step_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t / sc.T)
        push!(step_arr, Float64(istep))
        push!(etot_arr, d.total_energy)
    end
    _rec!(0)
    for st in 1:nsteps
        dt_step = min(dt_code, t_end_code - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st % diag_every == 0 || st == nsteps
            _rec!(st)
        end
    end

    dx_di = spec.L_di / Nx
    xr_di = Float64[(i - 0.5) * dx_di for i in 1:Nx]
    yr_di = copy(xr_di)
    ni = _hermite_cell_avg_2d_density(sim, 2)
    bx = _hermite_cell_avg_2d_field(sim, sim.fields.Bx) ./ sc.B
    by = _hermite_cell_avg_2d_field(sim, sim.fields.By) ./ sc.B
    bz = _hermite_cell_avg_2d_field(sim, sim.fields.Bz) ./ sc.B
    ex = _hermite_cell_avg_2d_field(sim, sim.fields.Ex) ./ sc.E
    ey = _hermite_cell_avg_2d_field(sim, sim.fields.Ey) ./ sc.E
    ez = _hermite_cell_avg_2d_field(sim, sim.fields.Ez) ./ sc.E
    epar = zeros(Float64, Nx, Ny)
    @inbounds for j in 1:Ny, i in 1:Nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :orszag_tang_2d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "ny" => Ny, "dx_di" => dx_di, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_di, "y" => yr_di),
        fields = Dict{String, Array{Float64}}("ni" => ni, "bx" => bx, "by" => by, "bz" => bz, "epar" => epar),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_hermite_landau_1d(spec::LandauDamping1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 12 : 16
    Nvx = spec.profile === :smoke ? 24 : 32
    P = 4
    k = spec.k_ld
    L = 2π / k
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = 1.0,
        Nv = (Nvx, 0, 0), alpha = (sqrt(2.0), 1.0, 1.0),
        collisions = CubicCollisions(0.5),
    )
    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, L),),
        species = [sp_e], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = 1.0, stepper = :ssprk3, maxwell_flux = :central,
    )
    init_fields!(sim; Ex = (x, y, z) -> -(spec.amp / k) * sin(k * x))
    init_maxwellian!(
        sim, 1;
        density = (x, y, z) -> 1.0 + spec.amp * cos(k * x),
        vTx = 1.0, vTy = 1.0 / sqrt(2.0), vTz = 1.0 / sqrt(2.0),
    )
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt = min(0.01, compute_cfl_dt(sim; cfl = 0.35))
    nsteps = max(4, ceil(Int, spec.t_end_wpe / dt))
    diag_every = max(1, fld(nsteps, 80))
    t_arr = Float64[]
    step_arr = Float64[]
    ex_k1_arr = Float64[]
    we_arr = Float64[]
    etot_arr = Float64[]
    function _rec!(istep::Int)
        _, im_sin = _hermite_fourier_k1_1d(sim, sim.fields.Ex, L, k)
        d = compute_diagnostics(sim)
        push!(t_arr, sim.t)
        push!(step_arr, Float64(istep))
        push!(ex_k1_arr, im_sin)
        push!(we_arr, d.electric_energy)
        push!(etot_arr, d.total_energy)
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

    xr, ex_avg = _hermite_cell_avg_1d_field(sim, sim.fields.Ex)
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :landau_damping_1d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_ld" => L / Nx, "n_steps" => sim.step, "t_final_wpe" => sim.t, "wall_s" => wall_s),
        coords = Dict("x" => xr),
        fields = Dict{String, Array{Float64}}("ex" => ex_avg),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "Ex_k1_re" => ex_k1_arr, "W_E" => we_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.t),
    )
end

function _run_hermite_two_stream_1d(spec::TwoStream1DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    Nx = spec.profile === :smoke ? 16 : 20
    Nvx = spec.profile === :smoke ? 28 : 36
    P = 4
    k = spec.k_norm
    L = 2π / k
    αx = sqrt(2.0) * 0.85
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = 1.0,
        Nv = (Nvx, 0, 0), alpha = (αx, 1.0, 1.0),
        collisions = CubicCollisions(1.0),
    )
    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, L),),
        species = [sp_e], P = P, max_grid_size = max(4, Nx ÷ 2),
        wpe_wce = 1.0, stepper = :ssprk3, maxwell_flux = :central,
    )
    init_fields!(sim; Ex = (x, y, z) -> -(spec.amp / k) * sin(k * x))
    st = sim.species_states[1]
    dx = AMReX.cell_sizes(sim.grid, 0)[1]
    ξ = sim.basis_f64.ξ
    vT = (spec.vth, 1.0 / sqrt(2.0), 1.0 / sqrt(2.0))
    c_beam = [
        0.5 * (
            maxwellian_hermite_coeff(n, 0, 0, 1.0, (spec.v0, 0.0, 0.0), vT, sp_e.u, sp_e.alpha) +
                maxwellian_hermite_coeff(n, 0, 0, 1.0, (-spec.v0, 0.0, 0.0), vT, sp_e.u, sp_e.alpha)
        ) for n in 0:Nvx
    ]
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        @inbounds for ix in 1:length(rx), s in 1:P
            x = cell_node_coord(sim.grid.prob_lo[1], dx, first(rx) + ix - 1, ξ[s])
            pert = 1.0 + spec.amp * cos(k * x)
            for n in 1:(Nvx + 1)
                C[n, 1, 1, s, ix, 1, 1] = pert * c_beam[n]
            end
        end
    end
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    dt = min(0.01, compute_cfl_dt(sim; cfl = 0.35))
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
        push!(etot_arr, d.total_energy)
    end
    _rec!(0)
    for st_i in 1:nsteps
        dt_step = min(dt, spec.t_end_wpe - sim.t)
        dt_step > 0.0 || break
        step!(sim; dt = dt_step)
        if st_i % diag_every == 0 || st_i == nsteps
            _rec!(st_i)
        end
    end

    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :two_stream_1d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => Nx, "dx_norm" => dx, "n_steps" => sim.step, "t_final_wpe" => sim.t, "wall_s" => wall_s),
        coords = Dict{String, Vector{Float64}}(),
        fields = Dict{String, Array{Float64}}(),
        timeseries = Dict("step" => step_arr, "t" => t_arr, "W_E" => we_arr, "total_energy" => etot_arr),
        metrics = Dict("wall_s" => wall_s, "t_final_wpe" => sim.t),
    )
end

function _run_hermite_lunar_wake_2d(spec::LunarWake2DSpec, model::String, tier::Symbol)
    t_wall0 = time()
    sc = solver_scales(:hermite; mi_me = spec.mi_me, va_over_c = spec.va_over_c)
    nx = spec.profile === :smoke ? 16 : 32
    ny = spec.profile === :smoke ? 12 : 24
    P_order = 2
    H_order = 4
    x_lo_de, x_hi_de = spec.x_lo_di * sc.L, spec.x_hi_di * sc.L
    y_lo_de, y_hi_de = -spec.y_half_di * sc.L, spec.y_half_di * sc.L
    R_body_de = spec.R_body_di * sc.L
    u_sw = spec.u_sw * sc.U
    B_imf_vec = (spec.B_imf_x, spec.B_imf_y, spec.B_imf_z)
    E_sw_vec = (0.0, u_sw * spec.B_imf_z, -u_sw * spec.B_imf_y)
    vth_i = thermal_speed_code(sc, spec.beta_i; species = :ion)
    vth_e = thermal_speed_code(sc, spec.beta_e; species = :electron)

    α_e = max(sqrt(2.0) * vth_e, 0.44)
    α_i = max(sqrt(2.0) * vth_i, 0.18)
    coll_lm = LocalMaxwellianCollisions(4.0; power = 2, min_mode = 3)
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = sc.m_e, mode_set = TotalDegreeModes(H_order),
        u = (0.10, 0.0, 0.0), alpha = (α_e, α_e, α_e), collisions = coll_lm,
    )
    sp_i = HermiteSpecies(
        :i; q = 1.0, m = sc.m_i, mode_set = TotalDegreeModes(H_order),
        u = (0.12, 0.0, 0.0), alpha = (α_i, α_i, α_i), collisions = coll_lm,
    )
    c_in_e = _build_inflow_hermite_vector(sp_e, 1.0, u_sw, 0.0, 0.0, vth_e, vth_e, vth_e)
    c_in_i = _build_inflow_hermite_vector(sp_i, 1.0, u_sw, 0.0, 0.0, vth_i, vth_i, vth_i)
    bc_cfg = BoundaryConfig{2}(
        ;
        x_lo = FaceBoundary(:inflow; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = false, C_in = [c_in_e, c_in_i]),
        x_hi = FaceBoundary(:outflow),
        y_lo = FaceBoundary(:outflow),
        y_hi = FaceBoundary(:outflow),
    )

    c_col_e = _build_inflow_hermite_vector(sp_e, spec.rho_body_frac, 0.0, 0.0, 0.0, 0.5 * vth_e, 0.5 * vth_e, 0.5 * vth_e)
    c_col_i = _build_inflow_hermite_vector(sp_i, spec.rho_body_frac, 0.0, 0.0, 0.0, 0.5 * vth_i, 0.5 * vth_i, 0.5 * vth_i)
    body = BodyConfig(
        ;
        center = (spec.x_body_di * sc.L, spec.y_body_di * sc.L, 0.0),
        R_body = R_body_de, R_collar = R_body_de,
        tau_core = 1.0e-12, C_collar = [c_col_e, c_col_i],
        filter_strength = 0.01, filter_strength_fields = 0.005, n_floor = 0.05,
    )

    grid = HermiteGrid{2}(
        (nx, ny), ((x_lo_de, x_hi_de), (y_lo_de, y_hi_de));
        P = P_order, is_periodic = (false, false), max_grid_size = 64,
    )
    sim = HermiteSimulation(
        grid;
        species = [sp_e, sp_i], wpe_wce = sc.wpe_wce, cfl = 0.20,
        stepper = :imex_ars222, maxwell_flux = :upwind,
        bc_type = :outflow, bc_config = bc_cfg, body = body,
        glm_ch = 0.20, glm_cr = 0.18, glm_ce = 0.20, glm_ce_cr = 0.18,
    )

    init_fields!(sim; Ex = 0.0, Ey = E_sw_vec[2], Ez = E_sw_vec[3], Bx = spec.B_imf_x, By = spec.B_imf_y, Bz = spec.B_imf_z)
    init_maxwellian!(
        sim, 1;
        density = (x, y, z) -> lunar_wake_ic(x / sc.L, y / sc.L, spec).n,
        Vx = (x, y, z) -> lunar_wake_ic(x / sc.L, y / sc.L, spec).ux * sc.U,
        vTx = vth_e, vTy = vth_e, vTz = vth_e,
    )
    init_maxwellian!(
        sim, 2;
        density = (x, y, z) -> lunar_wake_ic(x / sc.L, y / sc.L, spec).n,
        Vx = (x, y, z) -> lunar_wake_ic(x / sc.L, y / sc.L, spec).ux * sc.U,
        vTx = vth_i, vTy = vth_i, vTz = vth_i,
    )
    apply_body_post_step!(sim, body, 1.0)
    fill_em_ghosts!(sim.fields, sim.grid; bc_type = sim.bc_type, bc_config = sim.bc_config, glm_B = true, glm_E = sim.glm_ce > 0.0)

    sim.dt = min(compute_cfl_dt(sim; include_plasma_stiffness = false), 0.35)
    t_end_code = spec.t_end_wci * sc.T
    while sim.t < t_end_code - 1.0e-12
        dt_step = min(sim.dt, t_end_code - sim.t)
        step!(sim; dt = dt_step)
    end

    dx_di = (spec.x_hi_di - spec.x_lo_di) / nx
    dy_di = (2.0 * spec.y_half_di) / ny
    xr_di = Float64[spec.x_lo_di + (i - 0.5) * dx_di for i in 1:nx]
    yr_di = Float64[-spec.y_half_di + (j - 0.5) * dy_di for j in 1:ny]
    ni = _hermite_cell_avg_2d_density(sim, 2)
    bx = _hermite_cell_avg_2d_field(sim, sim.fields.Bx)
    by = _hermite_cell_avg_2d_field(sim, sim.fields.By)
    bz = _hermite_cell_avg_2d_field(sim, sim.fields.Bz)
    ex = _hermite_cell_avg_2d_field(sim, sim.fields.Ex) ./ sc.E
    ey = _hermite_cell_avg_2d_field(sim, sim.fields.Ey) ./ sc.E
    ez = _hermite_cell_avg_2d_field(sim, sim.fields.Ez) ./ sc.E
    epar = zeros(Float64, nx, ny)
    inv_Esw = 1.0 / max(abs(spec.u_sw), 1.0e-12)
    @inbounds for j in 1:ny, i in 1:nx
        bm = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        epar[i, j] = bm > 1.0e-12 ? ((ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bm) * inv_Esw : 0.0
    end
    wall_s = time() - t_wall0
    return BenchmarkResult(;
        case_id = :lunar_wake_2d,
        profile = spec.profile,
        solver = "LingXiaoHermite.jl",
        model = model,
        tier = tier,
        params = Dict{String, Any}("nx" => nx, "ny" => ny, "dx_di" => dx_di, "n_steps" => sim.step, "t_final_wci" => sim.t / sc.T, "wall_s" => wall_s),
        coords = Dict("x" => xr_di, "y" => yr_di),
        fields = Dict{String, Array{Float64}}(
            "ni" => ni, "epar" => epar,
            "bx" => bx, "by" => by, "bz" => bz, "ex" => ex, "ey" => ey, "ez" => ez,
        ),
        timeseries = Dict("step" => [Float64(sim.step)], "t" => [sim.t / sc.T]),
        metrics = Dict("wall_s" => wall_s, "t_final_wci" => sim.t / sc.T),
    )
end

function _run_one_hermite(cfg_item::AbstractDict)
    case_id = Symbol(cfg_item["case_id"])
    model = String(cfg_item["model"])
    tier = Symbol(cfg_item["tier"])
    out_dir = String(cfg_item["out_dir"])
    spec = spec_from_dict(case_id, cfg_item["spec"])

    res = if spec isa CircularAlfvenSpec || spec isa WhistlerWaveSpec
        _run_hermite_wave_1d(spec, model, tier)
    elseif spec isa IawLandauSpec
        _run_hermite_iaw_1d(spec, model, tier)
    elseif spec isa PcaiSpec
        _run_hermite_pcai_1d(spec, model, tier)
    elseif spec isa GemReconnectionSpec
        _run_hermite_gem_2d(spec, model, tier)
    elseif spec isa ForceFreeReconnectionSpec
        _run_hermite_forcefree_2d(spec, model, tier)
    elseif spec isa ScaledMagnetosphere2DSpec
        _run_hermite_magnetosphere_2d(spec, model, tier)
    elseif spec isa OrszagTang2DSpec
        _run_hermite_orszag_tang_2d(spec, model, tier)
    elseif spec isa LandauDamping1DSpec
        _run_hermite_landau_1d(spec, model, tier)
    elseif spec isa TwoStream1DSpec
        _run_hermite_two_stream_1d(spec, model, tier)
    elseif spec isa LunarWake2DSpec
        _run_hermite_lunar_wake_2d(spec, model, tier)
    else
        throw(ArgumentError("Unsupported spec $(typeof(spec)) for LingXiaoHermite"))
    end
    write_benchmark_result(out_dir, res)
    return nothing
end

function main()
    cfg = TOML.parsefile(ARGS[1])
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        if haskey(cfg, "runs")
            for item in cfg["runs"]
                try
                    _run_one_hermite(item)
                catch ex
                    @error "Hermite benchmark run failed" case_id = item["case_id"] model = item["model"] exception = (ex, catch_backtrace())
                end
            end
        else
            _run_one_hermite(cfg)
        end
    finally
        GC.gc()
        AMReX.amrex_initialized() && AMReX.amrex_finalize()
    end
end

main()
