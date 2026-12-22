# ==============================================================================
# Declarative Phase 1 Cross-Model Benchmark Registry & Same-Equation Parity Pairs
# ==============================================================================

"""
    BenchmarkEntry

Single registered `(case_id, solver, model)` benchmark configuration.
"""
struct BenchmarkEntry
    case_id::Symbol
    solver::String
    solver_short::Symbol
    model::String
    tier::Symbol
    adapter::String
    parity_group::Symbol
end

const SOLVER_DIRS = Dict{Symbol, String}(
    :fluid => "LingXiaoFluid.jl",
    :lbm => "LingXiaoLBM.jl",
    :pic => "LingXiaoPIC.jl",
    :boltz => "LingXiaoBoltz.jl",
    :boltzx => "LingXiaoBoltzX.jl",
    :hermite => "LingXiaoHermite.jl",
    :coupling => "LingXiaoCoupling.jl",
)

const ADAPTER_FILES = Dict{Symbol, String}(
    :fluid => "fluid_adapter.jl",
    :lbm => "lbm_adapter.jl",
    :pic => "pic_adapter.jl",
    :boltz => "boltz_adapter.jl",
    :boltzx => "boltzx_adapter.jl",
    :hermite => "hermite_adapter.jl",
    :coupling => "coupling_adapter.jl",
)

function _entry(
        case_id::Symbol,
        solver_short::Symbol,
        model::String,
        tier::Symbol,
        parity_group::Symbol = :none,
    )
    return BenchmarkEntry(
        case_id,
        SOLVER_DIRS[solver_short],
        solver_short,
        model,
        tier,
        ADAPTER_FILES[solver_short],
        parity_group,
    )
end

const _WAVE_MODELS = [
    (:fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    (:fluid, "mhd_hall_pe", :HallMHDTier, :hall_mhd),
    (:fluid, "five_moment", :MultiFluid5MTier, :two_fluid),
    (:fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    (:lbm, "vectorial_mhd", :IdealMHDTier, :ideal_mhd),
    (:lbm, "vectorial_hall", :HallMHDTier, :hall_mhd),
    (:pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    (:pic, "implicit", :FullKineticTier, :full_kinetic),
    (:boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    (:boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    (:hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),
]

const BENCHMARK_REGISTRY = BenchmarkEntry[
    # 1. 1D Circularly Polarized Alfvén Wave (MHD limit k*d_i = 0.1)
    (_entry(:alfven_mhd_1d, s, m, t, g) for (s, m, t, g) in _WAVE_MODELS)...,

    # 2. 1D Dispersive Whistler / L-mode (k*d_i = 1.0)
    (_entry(:whistler_dispersive_1d, s, m, t, g) for (s, m, t, g) in _WAVE_MODELS)...,

    # 3. 1D Unmagnetized Ion Acoustic Wave (Landau damping vs undamped fluid)
    _entry(:iaw_landau_1d, :fluid, "mhd_ideal", :IdealMHDTier, :fluid_acoustic),
    _entry(:iaw_landau_1d, :fluid, "five_moment", :MultiFluid5MTier, :fluid_acoustic),
    _entry(:iaw_landau_1d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:iaw_landau_1d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:iaw_landau_1d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:iaw_landau_1d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:iaw_landau_1d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    _entry(:iaw_landau_1d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 4. 1D3V Proton Cyclotron Anisotropy Instability (PCAI)
    _entry(:pcai_1d, :fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    _entry(:pcai_1d, :fluid, "six_moment", :MultiFluid6MTier, :aniso_fluid),
    _entry(:pcai_1d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:pcai_1d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:pcai_1d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:pcai_1d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:pcai_1d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    _entry(:pcai_1d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 5. 1D3V Brio-Wu Magnetized Shock Tube
    _entry(:brio_wu_1d, :fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    _entry(:brio_wu_1d, :fluid, "mhd_hall_pe", :HallMHDTier, :hall_mhd),
    _entry(:brio_wu_1d, :fluid, "five_moment", :MultiFluid5MTier, :two_fluid),
    _entry(:brio_wu_1d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:brio_wu_1d, :lbm, "vectorial_mhd", :IdealMHDTier, :ideal_mhd),
    _entry(:brio_wu_1d, :lbm, "vectorial_hall", :HallMHDTier, :hall_mhd),
    _entry(:brio_wu_1d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:brio_wu_1d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:brio_wu_1d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),

    # 6. 2D3V GEM Magnetic Reconnection
    (_entry(:gem_reconnection_2d, s, m, t, g) for (s, m, t, g) in _WAVE_MODELS)...,

    # 6b. 2D3V Force-Free Current-Sheet Magnetic Reconnection (Le et al. 2016 / FLEKS)
    (_entry(:forcefree_reconnection_2d, s, m, t, g) for (s, m, t, g) in _WAVE_MODELS)...,

    # 7. 2D3V Scaled Global Magnetosphere
    _entry(:magnetosphere_2d, :fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    _entry(:magnetosphere_2d, :fluid, "mhd_hall_pe", :HallMHDTier, :hall_mhd),
    _entry(:magnetosphere_2d, :fluid, "multiion_pe", :HallMHDTier, :none),
    _entry(:magnetosphere_2d, :fluid, "five_moment", :MultiFluid5MTier, :two_fluid),
    _entry(:magnetosphere_2d, :fluid, "six_moment", :MultiFluid6MTier, :aniso_fluid),
    _entry(:magnetosphere_2d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:magnetosphere_2d, :lbm, "vectorial_mhd", :IdealMHDTier, :ideal_mhd),
    _entry(:magnetosphere_2d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:magnetosphere_2d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:magnetosphere_2d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:magnetosphere_2d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    _entry(:magnetosphere_2d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 8. 2D3V Orszag-Tang Vortex Turbulence (Phase 2)
    _entry(:orszag_tang_2d, :fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    _entry(:orszag_tang_2d, :fluid, "mhd_hall_pe", :HallMHDTier, :hall_mhd),
    _entry(:orszag_tang_2d, :fluid, "five_moment", :MultiFluid5MTier, :two_fluid),
    _entry(:orszag_tang_2d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:orszag_tang_2d, :lbm, "vectorial_mhd", :IdealMHDTier, :ideal_mhd),
    _entry(:orszag_tang_2d, :lbm, "vectorial_hall", :HallMHDTier, :hall_mhd),
    _entry(:orszag_tang_2d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:orszag_tang_2d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:orszag_tang_2d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:orszag_tang_2d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    _entry(:orszag_tang_2d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 9. 1D1V Electrostatic Landau Damping (Phase 2)
    _entry(:landau_damping_1d, :fluid, "five_moment", :MultiFluid5MTier, :fluid_acoustic),
    _entry(:landau_damping_1d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:landau_damping_1d, :pic, "explicit", :FullKineticTier, :full_kinetic),
    _entry(:landau_damping_1d, :boltz, "vlasov_poisson", :FullKineticTier, :vlasov_poisson),
    _entry(:landau_damping_1d, :boltzx, "vlasov_poisson_amrex", :FullKineticTier, :vlasov_poisson),
    _entry(:landau_damping_1d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 10. 1D1V Counter-Streaming Two-Stream Instability (Phase 2)
    _entry(:two_stream_1d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:two_stream_1d, :pic, "explicit", :FullKineticTier, :full_kinetic),
    _entry(:two_stream_1d, :boltz, "vlasov_poisson", :FullKineticTier, :vlasov_poisson),
    _entry(:two_stream_1d, :boltzx, "vlasov_poisson_amrex", :FullKineticTier, :vlasov_poisson),
    _entry(:two_stream_1d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 11. 2D Absorbing Obstacle / Lunar Wake (Phase 2)
    _entry(:lunar_wake_2d, :fluid, "mhd_ideal", :IdealMHDTier, :ideal_mhd),
    _entry(:lunar_wake_2d, :fluid, "mhd_hall_pe", :HallMHDTier, :hall_mhd),
    _entry(:lunar_wake_2d, :fluid, "five_moment", :MultiFluid5MTier, :two_fluid),
    _entry(:lunar_wake_2d, :fluid, "ten_moment", :MultiFluid10MTier, :two_fluid_10m),
    _entry(:lunar_wake_2d, :lbm, "vectorial_mhd", :IdealMHDTier, :ideal_mhd),
    _entry(:lunar_wake_2d, :pic, "hybrid", :HybridKineticTier, :hybrid_kinetic),
    _entry(:lunar_wake_2d, :pic, "implicit", :FullKineticTier, :full_kinetic),
    _entry(:lunar_wake_2d, :boltz, "hybrid_vlasov", :HybridKineticTier, :hybrid_kinetic),
    _entry(:lunar_wake_2d, :boltzx, "hybrid_vlasov_amrex", :HybridKineticTier, :hybrid_kinetic),
    _entry(:lunar_wake_2d, :hermite, "full_kinetic_hermite", :FullKineticTier, :full_kinetic),

    # 12. LingXiaoCoupling Embedded Fluid <-> Kinetic Parity (Phase 2)
    _entry(:alfven_mhd_1d, :coupling, "mhd_hybrid_pic", :CoupledTier, :coupled),
    _entry(:alfven_mhd_1d, :coupling, "five_moment_implicit_pic", :CoupledTier, :coupled),
    _entry(:alfven_mhd_1d, :coupling, "mhd_explicit_pic", :CoupledTier, :coupled),
    _entry(:alfven_mhd_1d, :coupling, "mhd_boltzx", :CoupledTier, :coupled),
    _entry(:alfven_mhd_1d, :coupling, "mhd_hermite", :CoupledTier, :coupled),
    _entry(:gem_reconnection_2d, :coupling, "mhd_hybrid_pic", :CoupledTier, :coupled),
    _entry(:gem_reconnection_2d, :coupling, "five_moment_implicit_pic", :CoupledTier, :coupled),
    _entry(:gem_reconnection_2d, :coupling, "mhd_boltzx", :CoupledTier, :coupled),
    _entry(:gem_reconnection_2d, :coupling, "mhd_hermite", :CoupledTier, :coupled),
    _entry(:magnetosphere_2d, :coupling, "mhd_hybrid_pic", :CoupledTier, :coupled),
    _entry(:magnetosphere_2d, :coupling, "mhd_boltzx", :CoupledTier, :coupled),
]

"""
    PARITY_PAIRS

Canonical same-equation `(key_a, key_b)` pairs evaluated with `evaluate_parity`
within each benchmark case, where each key is `(solver_short, model)`.
"""
const PARITY_PAIRS = [
    ((:fluid, "mhd_ideal"), (:lbm, "vectorial_mhd")),
    ((:fluid, "mhd_hall_pe"), (:lbm, "vectorial_hall")),
    ((:pic, "hybrid"), (:boltz, "hybrid_vlasov")),
    ((:boltz, "hybrid_vlasov"), (:boltzx, "hybrid_vlasov_amrex")),
    ((:pic, "hybrid"), (:boltzx, "hybrid_vlasov_amrex")),
    ((:pic, "implicit"), (:hermite, "full_kinetic_hermite")),
    ((:boltz, "vlasov_poisson"), (:boltzx, "vlasov_poisson_amrex")),
    ((:boltzx, "vlasov_poisson_amrex"), (:hermite, "full_kinetic_hermite")),
    ((:pic, "implicit"), (:pic, "explicit")),
    ((:pic, "explicit"), (:hermite, "full_kinetic_hermite")),
    ((:coupling, "mhd_hybrid_pic"), (:fluid, "mhd_ideal")),
    ((:coupling, "mhd_hybrid_pic"), (:pic, "hybrid")),
    ((:coupling, "five_moment_implicit_pic"), (:fluid, "five_moment")),
    ((:coupling, "five_moment_implicit_pic"), (:pic, "implicit")),
    ((:coupling, "mhd_explicit_pic"), (:fluid, "mhd_ideal")),
    ((:coupling, "mhd_boltzx"), (:boltzx, "hybrid_vlasov_amrex")),
    ((:coupling, "mhd_hermite"), (:hermite, "full_kinetic_hermite")),
]

const PHASE1_CASES = (
    :alfven_mhd_1d,
    :whistler_dispersive_1d,
    :iaw_landau_1d,
    :pcai_1d,
    :brio_wu_1d,
    :gem_reconnection_2d,
    :magnetosphere_2d,
)

const PHASE2_CASES = (
    :orszag_tang_2d,
    :landau_damping_1d,
    :two_stream_1d,
    :lunar_wake_2d,
    :forcefree_reconnection_2d,
)

const COUPLING_CASES = (
    :alfven_mhd_1d,
    :gem_reconnection_2d,
    :magnetosphere_2d,
)

const ALL_CASES = (PHASE1_CASES..., PHASE2_CASES...)
