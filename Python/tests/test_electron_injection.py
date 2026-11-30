"""Tests for geometry-aware neutralizer electron injection in physics/step/electrons.py."""
import numpy as np
from types import SimpleNamespace

from physics.step.context import StepContext
from physics.step.electrons import step_electrons


def _make_dummy_sim(geometry, Ly, hole_centers, is_axisymmetric=False):
    added = {}

    def _add_electrons(ex, ey, evx, evy, evz):
        added["ex"] = ex
        added["ey"] = ey
        added["evx"] = evx
        added["evy"] = evy
        added["evz"] = evz

    sim = SimpleNamespace(
        num_e=0,
        geometry=geometry,
        periodic_y=geometry in ("one_hole", "two_holes"),
        is_axisymmetric=is_axisymmetric,
        Ly=Ly,
        Lx=10.0,
        dy=0.05,
        dx=0.05,
        hole_centers=hole_centers,
        grid_x_ends=[3.0],
        q=1.602176634e-19,
        m_e=9.1093837015e-31,
        transmitted_ions_step=0.0,
        _add_electrons=_add_electrons,
    )
    return sim, added


def _make_ctx(params):
    return StepContext(params=params, sim_mode="Both", t_current=0.0, grids=[])


def test_electron_injection_half_hole_cartesian():
    np.random.seed(123)
    sim, added = _make_dummy_sim("half_hole", Ly=2.0, hole_centers=[0.0])
    ctx = _make_ctx({"neut_rate": 2000, "neut_r": 0.8, "neut_x": 9.0, "Te": 3.0})
    step_electrons(sim, ctx)
    ey = added["ey"]
    assert len(ey) == 2000
    assert np.all((ey >= 0.0) & (ey <= 0.8))
    assert abs(np.mean(ey) - 0.4) < 0.03


def test_electron_injection_one_hole_centered():
    np.random.seed(123)
    sim, added = _make_dummy_sim("one_hole", Ly=4.0, hole_centers=[2.0])
    ctx = _make_ctx({"neut_rate": 4000, "neut_r": 0.8, "neut_x": 9.0, "Te": 3.0})
    step_electrons(sim, ctx)
    ey = added["ey"]
    assert len(ey) == 4000
    assert np.all((ey >= 1.2) & (ey <= 2.8))
    assert abs(np.mean(ey) - 2.0) < 0.03


def test_electron_injection_one_hole_full_cell_clamped():
    np.random.seed(123)
    sim, added = _make_dummy_sim("one_hole", Ly=3.0, hole_centers=[1.5])
    ctx = _make_ctx({"neut_rate": 4000, "neut_r": 5.0, "neut_x": 9.0, "Te": 3.0})
    step_electrons(sim, ctx)
    ey = added["ey"]
    assert len(ey) == 4000
    assert np.all((ey >= 0.0) & (ey <= 3.0))
    assert abs(np.mean(ey) - 1.5) < 0.05


def test_electron_injection_two_holes_symmetric():
    np.random.seed(123)
    sim, added = _make_dummy_sim("two_holes", Ly=8.0, hole_centers=[2.0, 6.0])
    ctx = _make_ctx({"neut_rate": 6000, "neut_r": 0.6, "neut_x": 9.0, "Te": 3.0})
    step_electrons(sim, ctx)
    ey = added["ey"]
    assert len(ey) == 6000
    hole0 = ey[ey < 4.0]
    hole1 = ey[ey >= 4.0]
    assert len(hole0) > 2500 and len(hole1) > 2500
    assert np.all((hole0 >= 1.4) & (hole0 <= 2.6))
    assert np.all((hole1 >= 5.4) & (hole1 <= 6.6))
    assert abs(np.mean(hole0) - 2.0) < 0.03
    assert abs(np.mean(hole1) - 6.0) < 0.03


def test_electron_injection_mid_plume_flag():
    np.random.seed(123)
    sim, added = _make_dummy_sim("half_hole", Ly=2.0, hole_centers=[0.0])
    # sim.grid_x_ends = [3.0], sim.Lx = 10.0 -> mid plume = 0.5 * (3.0 + 10.0) = 6.5
    ctx = _make_ctx({"neut_rate": 500, "neut_r": 0.8, "neut_x": 9.0, "neut_mid_plume": True, "Te": 3.0})
    step_electrons(sim, ctx)
    assert np.allclose(added["ex"], 6.5)

