import numpy as np
import pytest

from physics.simulator import DigitalTwinSimulator


def _make_nstar_params(boltzmann_plume: bool, n0_plasma: float = 7e17):
    return {
        "beam_mass_amu": 131.293,
        "beam_charge_state": 1,
        "m_e_ratio": 1000.0,
        "V_plasma_offset": 26.0,
        "enforce_efield_mesh_limit": True,
        "max_efield_jump": 0.1,
        "n0_plasma": n0_plasma,
        "Te_up": 4.3,
        "Ti": 0.75,
        "Tn": 534.0,
        "n0": 1e18,
        "sim_mode": "Thermal",
        "geometry": "half_hole",
        "target_ppc": 40,
        "enable_cex": False,
        "enable_see": False,
        "boltzmann_plume": boltzmann_plume,
        "neut_match_ion": True,
        "neut_rate": 0,
        "Te": 5.0,
        "grids": [
            {"V": 1100.0, "t": 0.38, "gap": 0.661, "r": 0.95, "cham": 0.0},
            {"V": -180.0, "t": 0.51, "gap": 2.5, "r": 0.57, "cham": 0.0},
        ],
    }


def test_boltzmann_plume_clamps_right_boundary_and_neutralizes_virtual_anode():
    params_off = _make_nstar_params(boltzmann_plume=False, n0_plasma=7e17)
    sim_off = DigitalTwinSimulator()
    sim_off.build_domain(params_off)
    for _ in range(150):
        sim_off.step(params_off)

    params_on = _make_nstar_params(boltzmann_plume=True, n0_plasma=7e17)
    sim_on = DigitalTwinSimulator()
    sim_on.build_domain(params_on)
    for _ in range(150):
        sim_on.step(params_on)

    # Right boundary must not be marked as solid grid wall
    assert not np.any(sim_on.isBound[:, -1])
    # Right boundary potential must be anchored at V_plume_ref = 0.0 V
    assert np.allclose(sim_on.V[:, -1], 0.0, atol=1e-6)
    # Kinetic neutralizer injection must be suppressed
    assert sim_on._last_neut_injected == 0

    # Plume potential downstream of accel grid must remain bounded near 0 V (no virtual anode)
    x_exit = float(sim_on.grid_x_ends[-1])
    plume_cols = sim_on.x_coords > x_exit + 0.5
    v_plume_on = float(np.max(sim_on.V[:, plume_cols]))
    v_plume_off = float(np.max(sim_off.V[:, plume_cols]))
    assert abs(v_plume_on) < 25.0
    assert v_plume_off != pytest.approx(v_plume_on, abs=5.0)


def test_boltzmann_plume_newton_fallback_runs_cleanly():
    params = _make_nstar_params(boltzmann_plume=True, n0_plasma=7e17)
    sim = DigitalTwinSimulator()
    sim.build_domain(params)
    for _ in range(40):
        sim.step(params)

    dy_m2 = (sim.dy * 1e-3) ** 2
    coeff = dy_m2 / sim.eps0
    V_plasma = params["grids"][0]["V"] + params["V_plasma_offset"]
    sim._plume_boltz_ctx = sim._prepare_plume_boltzmann_ctx(params)

    V_nr, iters_nr, diff_nr, status_nr = sim._solve_poisson_newton_cpu(
        coeff, V_plasma, params["Te_up"], params["n0_plasma"], tol_V=0.05, max_iters=15
    )
    assert status_nr == "converged_newton"
    assert np.all(np.isfinite(V_nr))
    assert np.allclose(V_nr[:, -1], 0.0, atol=1e-6)
