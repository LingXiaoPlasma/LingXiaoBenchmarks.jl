module LingXiaoBenchmarksMakieExt

using CairoMakie
using LingXiaoBase
using LingXiaoBenchmarks
using LingXiaoTest

const _PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
    "#7f7f7f", "#bcbd22", "#1b9e77", "#d95f02",
]

function _solver_label(res::BenchmarkResult)
    return "$(replace(res.solver, ".jl" => "")):$(res.model)"
end

function _plot_case_comparison(
        case_id::Symbol,
        results::Vector{BenchmarkResult},
        out_dir::AbstractString,
    )
    isempty(results) && return String[]
    mkpath(out_dir)
    written = String[]
    spec = benchmark_spec(case_id; profile = results[1].profile)

    if case_id in (:alfven_mhd_1d, :whistler_dispersive_1d)
        fig = Figure(; size = (1100, 480))
        ax1 = Axis(fig[1, 1]; xlabel = "t (Ω_ci⁻¹)", ylabel = "Re(B_k1)", title = "$case_id Waveform")
        ax2 = Axis(fig[1, 2]; xlabel = "Model", ylabel = "ω_r / Ω_ci", title = "Dispersion vs Theory", xticklabelrotation = 0.45)
        xs = Float64[]
        ws = Float64[]
        ths = Float64[]
        lbls = String[]
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            t = get(r.timeseries, "t", Float64[])
            re = get(r.timeseries, "B_k1_re", Float64[])
            imv = get(r.timeseries, "B_k1_im", zeros(length(re)))
            if !isempty(t) && length(re) == length(t)
                lines!(ax1, t, re; color = col, label = lbl)
                w = extract_wave_frequency(t, re, imv)
                th = alfven_whistler_theory(spec, tier_from_symbol(r.tier))
                push!(xs, Float64(idx))
                push!(ws, w.omega_r)
                push!(ths, th.omega_r)
                push!(lbls, lbl)
            end
        end
        if !isempty(xs)
            scatter!(ax2, xs, ws; color = :black, markersize = 10, label = "Measured")
            scatter!(ax2, xs, ths; color = :red, marker = :xcross, markersize = 12, label = "Tier theory")
            ax2.xticks = (xs, lbls)
            axislegend(ax2; position = :lt)
        end
        Legend(fig[1, 3], ax1; framevisible = false)
        p = joinpath(out_dir, "$(case_id)_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id in (:iaw_landau_1d, :pcai_1d)
        fig = Figure(; size = (960, 460))
        ycol = case_id === :iaw_landau_1d ? "n_k1_re" : "W_Bperp"
        ylbl = case_id === :iaw_landau_1d ? "|n_k1|" : "W_Bperp"
        ax = Axis(fig[1, 1]; xlabel = "t (Ω_ci⁻¹)", ylabel = ylbl, yscale = log10, title = "$case_id Mode Evolution")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            t = get(r.timeseries, "t", Float64[])
            y = abs.(get(r.timeseries, ycol, Float64[]))
            mask = y .> 1.0e-14
            if any(mask) && length(t) == length(y)
                lines!(ax, t[mask], y[mask]; color = col, label = _solver_label(r))
            end
        end
        Legend(fig[1, 2], ax; framevisible = false)
        p = joinpath(out_dir, "$(case_id)_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id === :brio_wu_1d
        fig = Figure(; size = (1100, 700))
        ax_n = Axis(fig[1, 1]; ylabel = "n / n0", title = "Brio–Wu Density")
        ax_u = Axis(fig[1, 2]; ylabel = "u_x / v_A", title = "Bulk Velocity")
        ax_b = Axis(fig[2, 1]; xlabel = "x / d_i", ylabel = "B_y / B0", title = "Transverse B_y")
        ax_p = Axis(fig[2, 2]; xlabel = "x / d_i", ylabel = "p_tot / P0", title = "Total Pressure")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            xr = get(r.coords, "x", Float64[])
            isempty(xr) && continue
            haskey(r.fields, "ni") && lines!(ax_n, xr, vec(r.fields["ni"]); color = col, label = lbl)
            haskey(r.fields, "ux") && lines!(ax_u, xr, vec(r.fields["ux"]); color = col, label = lbl)
            haskey(r.fields, "by") && lines!(ax_b, xr, vec(r.fields["by"]); color = col, label = lbl)
            haskey(r.fields, "p") && lines!(ax_p, xr, vec(r.fields["p"]); color = col, label = lbl)
        end
        Legend(fig[:, 3], ax_n; framevisible = false)
        p = joinpath(out_dir, "brio_wu_1d_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id === :gem_reconnection_2d
        fig = Figure(; size = (1000, 440))
        ax1 = Axis(fig[1, 1]; xlabel = "t (Ω_ci⁻¹)", ylabel = "Δψ", title = "Reconnected Flux")
        ax2 = Axis(fig[1, 2]; xlabel = "t (Ω_ci⁻¹)", ylabel = "E_R", title = "Reconnection Rate")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            t = get(r.timeseries, "t", Float64[])
            dpsi = get(r.timeseries, "delta_psi", Float64[])
            er = get(r.timeseries, "E_R", Float64[])
            length(t) == length(dpsi) && !isempty(t) && lines!(ax1, t, dpsi; color = col, label = lbl)
            length(t) == length(er) && !isempty(t) && lines!(ax2, t, er; color = col, label = lbl)
        end
        Legend(fig[1, 3], ax1; framevisible = false)
        p = joinpath(out_dir, "gem_reconnection_2d_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id === :magnetosphere_2d
        fig = Figure(; size = (1150, 720))
        ax_ni = Axis(fig[1, 1]; ylabel = "n_i / n_0", title = "Subsolar Density (y ≈ 0)")
        ax_b = Axis(fig[1, 2]; ylabel = "|B| / B_0", yscale = log10, title = "Subsolar |B|")
        ax_t1 = Axis(fig[2, 1]; xlabel = "t (Ω_ci⁻¹)", ylabel = "x_mp (d_i)", title = "Magnetopause Standoff")
        ax_t2 = Axis(fig[2, 2]; xlabel = "t (Ω_ci⁻¹)", ylabel = "max(n_i/n_0)", title = "Peak Sheath Density")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            mm = extract_magnetosphere_metrics(r, spec)
            lines!(ax_ni, mm.subsolar.xr, mm.subsolar.ni; color = col, label = lbl)
            bpos = max.(mm.subsolar.bmag, 1.0e-3)
            lines!(ax_b, mm.subsolar.xr, bpos; color = col, label = lbl)
            t = get(r.timeseries, "t", Float64[])
            haskey(r.timeseries, "x_mp") && length(t) == length(r.timeseries["x_mp"]) &&
                lines!(ax_t1, t, r.timeseries["x_mp"]; color = col, label = lbl)
            haskey(r.timeseries, "max_ni_norm") && length(t) == length(r.timeseries["max_ni_norm"]) &&
                lines!(ax_t2, t, r.timeseries["max_ni_norm"]; color = col, label = lbl)
        end
        Legend(fig[:, 3], ax_ni; framevisible = false)
        p1 = joinpath(out_dir, "magnetosphere_2d_subsolar.png")
        save(p1, fig)
        push!(written, p1)

        # 2D density mosaic (up to 6 models)
        nshow = min(length(results), 6)
        ncols = min(3, nshow)
        nrows = cld(nshow, ncols)
        fig2 = Figure(; size = (380 * ncols, 310 * nrows))
        for k in 1:nshow
            r = results[k]
            row = cld(k, ncols)
            col_i = mod1(k, ncols)
            ax = Axis(fig2[row, col_i]; title = _solver_label(r), xlabel = "x (d_i)", ylabel = "y (d_i)", aspect = DataAspect())
            xr = r.coords["x"]
            yr = r.coords["y"]
            heatmap!(ax, xr, yr, log10.(max.(r.fields["ni"], 0.1)); colormap = :viridis, colorrange = (-0.5, 0.7))
        end
        p2 = joinpath(out_dir, "magnetosphere_2d_density_grid.png")
        save(p2, fig2)
        push!(written, p2)

    elseif case_id === :orszag_tang_2d
        fig = Figure(; size = (1080, 460))
        ax1 = Axis(fig[1, 1]; xlabel = "k d_i", ylabel = "P_B(k)", xscale = log10, yscale = log10, title = "Orszag–Tang Magnetic Spectrum")
        ax2 = Axis(fig[1, 2]; xlabel = "x / d_i", ylabel = "B_y(x, L/2)", title = "Midplane B_y Cut")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            om = extract_orszag_tang_metrics(r, spec)
            !isempty(om.k_bins) && any(>(0.0), om.P_B) && lines!(ax1, om.k_bins, max.(om.P_B, 1.0e-12); color = col, label = lbl)
            !isempty(om.midplane_by) && haskey(r.coords, "x") && lines!(ax2, r.coords["x"], om.midplane_by; color = col, label = lbl)
        end
        Legend(fig[1, 3], ax1; framevisible = false)
        p = joinpath(out_dir, "orszag_tang_2d_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id in (:landau_damping_1d, :two_stream_1d)
        fig = Figure(; size = (960, 460))
        ycol = case_id === :landau_damping_1d ? "Ex_k1_re" : "W_E"
        ylbl = case_id === :landau_damping_1d ? "|E_k1|" : "W_E"
        ax = Axis(fig[1, 1]; xlabel = "t (ω_pe⁻¹)", ylabel = ylbl, yscale = log10, title = "$case_id Mode Evolution")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            t = get(r.timeseries, "t", Float64[])
            y = abs.(get(r.timeseries, ycol, Float64[]))
            mask = y .> 1.0e-14
            if any(mask) && length(t) == length(y)
                lines!(ax, t[mask], y[mask]; color = col, label = _solver_label(r))
            end
        end
        Legend(fig[1, 2], ax; framevisible = false)
        p = joinpath(out_dir, "$(case_id)_comparison.png")
        save(p, fig)
        push!(written, p)

    elseif case_id === :lunar_wake_2d
        fig = Figure(; size = (1080, 460))
        ax1 = Axis(fig[1, 1]; xlabel = "x / d_i", ylabel = "n_i / n_0", title = "Wake Centerline Density (y ≈ 0)")
        ax2 = Axis(fig[1, 2]; xlabel = "y / d_i", ylabel = "n_i / n_0", title = "Transverse Wake Profile (x ≈ 2.5 R_body)")
        for (idx, r) in enumerate(results)
            col = _PALETTE[mod1(idx, length(_PALETTE))]
            lbl = _solver_label(r)
            lm = extract_lunar_wake_metrics(r, spec)
            lines!(ax1, lm.axis_x.xr, lm.axis_x.ni; color = col, label = lbl)
            lines!(ax2, lm.wake_y.yr, lm.wake_y.ni; color = col, label = lbl)
        end
        Legend(fig[1, 3], ax1; framevisible = false)
        p = joinpath(out_dir, "lunar_wake_2d_comparison.png")
        save(p, fig)
        push!(written, p)
    end

    return written
end

end # module LingXiaoBenchmarksMakieExt
