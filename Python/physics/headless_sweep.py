"""
Headless parametric sweep worker and execution utilities.

Enables running simulation scenarios concurrently across all CPU cores
without GUI dependencies, bypassing Python's GIL.
"""

import os
import sys
import copy
import time
import pickle
import numpy as np

from physics.simulator import DigitalTwinSimulator
from physics.mesh_utils import resolve_swept_upstream_gap
from diagnostics.metrics import compute_rolling_variation


def _is_parent_alive(parent_pid: int) -> bool:
    """Return False if the parent GUI process has terminated."""
    if not parent_pid or parent_pid <= 0:
        return True
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(parent_pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == STILL_ACTIVE)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(parent_pid, 0)
        return True
    except OSError:
        return False


def _save_sim_checkpoint(checkpoint_file, sim, scenario_iters, first_grid_entry_iter,
                         last_valid_div, last_valid_div_mid, comp_time_s, hist_dict):
    """Persist full simulator state to disk so a scenario can resume from its exact iteration."""
    if not checkpoint_file:
        return
    num_p = int(getattr(sim, 'num_p', 0))
    num_e = int(getattr(sim, 'num_e', 0))
    ckpt = {
        "scenario_iters": int(scenario_iters),
        "first_grid_entry_iter": first_grid_entry_iter,
        "last_valid_div": float(last_valid_div) if last_valid_div is not None else None,
        "last_valid_div_mid": float(last_valid_div_mid) if last_valid_div_mid is not None else None,
        "comp_time_s": float(comp_time_s),
        "hist_dict": hist_dict,
        "nx": int(sim.nx),
        "ny": int(sim.ny),
        "Lx": float(sim.Lx),
        "Ly": float(sim.Ly),
        "dx": float(sim.dx),
        "dy": float(sim.dy),
        "x_coords": sim.x_coords.copy(),
        "y_coords": sim.y_coords.copy(),
        "X": sim.X.copy(),
        "Y": sim.Y.copy(),
        "dx_cells": sim.dx_cells.copy(),
        "dy_cells": sim.dy_cells.copy(),
        "dx_min": float(sim.dx_min),
        "dx_max": float(sim.dx_max),
        "hx_cells": sim.hx_cells.copy(),
        "cvol_r_1d": sim.cvol_r_1d.copy(),
        "cvol_x_1d": sim.cvol_x_1d.copy(),
        "cell_vol_1d": sim.cell_vol_1d.copy(),
        "cell_vol_2d": sim.cell_vol_2d.copy(),
        "cell_area_1d": sim.cell_area_1d.copy(),
        "cell_area_2d": sim.cell_area_2d.copy(),
        "zone_configs": copy.deepcopy(getattr(sim, 'zone_configs', None)),
        "zone_boundaries": getattr(sim, 'zone_boundaries', None),
        "zone_dx": getattr(sim, 'zone_dx', None),
        "zone_offsets": getattr(sim, 'zone_offsets', None),
        "isBound": sim.isBound.copy(),
        "V_fixed": sim.V_fixed.copy(),
        "V_dc": getattr(sim, 'V_dc', None).copy() if getattr(sim, 'V_dc', None) is not None else None,
        "Vdc": getattr(sim, 'Vdc', None).copy() if getattr(sim, 'Vdc', None) is not None else None,
        "V": sim.V.copy(),
        "Ex": sim.Ex.copy(),
        "Ey": sim.Ey.copy(),
        "rho": sim.rho.copy(),
        "Tmap": sim.Tmap.copy(),
        "T_grids": [float(t) for t in getattr(sim, 'T_grids', [])],
        "mask_grids": [m.copy() for m in getattr(sim, 'mask_grids', [])],
        "damage_map": sim.damage_map.copy(),
        "eroded_depth": sim.eroded_depth.copy(),
        "accum_ppc_map": sim.accum_ppc_map.copy(),
        "accum_cex_ppc_map": sim.accum_cex_ppc_map.copy(),
        "current_ppc_map": sim.current_ppc_map.copy(),
        "current_cex_ppc_map": sim.current_cex_ppc_map.copy(),
        "current_prim_ppc_map": sim.current_prim_ppc_map.copy(),
        "ppc_steps_count": int(getattr(sim, 'ppc_steps_count', 0)),
        "num_p": num_p,
        "p_x": sim.p_x[:num_p].copy(),
        "p_y": sim.p_y[:num_p].copy(),
        "p_vx": sim.p_vx[:num_p].copy(),
        "p_vy": sim.p_vy[:num_p].copy(),
        "p_vz": sim.p_vz[:num_p].copy(),
        "p_isCEX": sim.p_isCEX[:num_p].copy(),
        "num_e": num_e,
        "e_x": sim.e_x[:num_e].copy(),
        "e_y": sim.e_y[:num_e].copy(),
        "e_vx": sim.e_vx[:num_e].copy(),
        "e_vy": sim.e_vy[:num_e].copy(),
        "e_vz": sim.e_vz[:num_e].copy(),
        "scalars": {
            "iteration": int(getattr(sim, 'iteration', 0)),
            "macro_weight": float(getattr(sim, 'macro_weight', 3e5)),
            "dt": float(getattr(sim, 'dt', 5e-10)),
            "debye_length_mm": float(getattr(sim, 'debye_length_mm', 0.05)),
            "n0_plasma": float(getattr(sim, 'n0_plasma', 1e17)),
            "Te_up": float(getattr(sim, 'Te_up', 3.0)),
            "injected_ions": float(getattr(sim, 'injected_ions', 0.0)),
            "transmitted_ions": float(getattr(sim, 'transmitted_ions', 0.0)),
            "entered_optics": float(getattr(sim, 'entered_optics', 0.0)),
            "first_grid_entry_iter": getattr(sim, 'first_grid_entry_iter', None),
            "exit_ion_current_avg": float(getattr(sim, 'exit_ion_current_avg', 0.0)),
            "exit_ion_current_step": float(getattr(sim, 'exit_ion_current_step', 0.0)),
            "min_pot": float(getattr(sim, 'min_pot', 0.0)),
            "saddle_point_potential": float(getattr(sim, 'saddle_point_potential', getattr(sim, 'min_pot', 0.0))),
            "current_div": float(getattr(sim, 'current_div', np.nan)),
            "current_div_mid": float(getattr(sim, 'current_div_mid', np.nan)),
            "last_n_sub_e": int(getattr(sim, 'last_n_sub_e', 1)),
            "last_n_sub_ion": int(getattr(sim, 'last_n_sub_ion', 1)),
            "transmitted_ions_step": float(getattr(sim, 'transmitted_ions_step', 0.0)),
            "entered_optics_step": float(getattr(sim, 'entered_optics_step', 0.0)),
            "injected_ions_step": float(getattr(sim, 'injected_ions_step', 0.0)),
            "total_active_cells": int(getattr(sim, 'total_active_cells', 0)),
            "low_ppc_cells": int(getattr(sim, 'low_ppc_cells', 0)),
            "_last_neut_injected": int(getattr(sim, '_last_neut_injected', 0)),
            "_last_injection_area": float(getattr(sim, '_last_injection_area', 0.0)),
            "_has_stability_remeshed": bool(getattr(sim, '_has_stability_remeshed', False)),
            "_stability_remesh_iter": getattr(sim, '_stability_remesh_iter', None),
            "_plume_remesh_deferred": bool(getattr(sim, '_plume_remesh_deferred', False)),
            "_current_plume_factor": float(getattr(sim, '_current_plume_factor', 4.0)),
            "_last_remesh_plume_factor": getattr(sim, '_last_remesh_plume_factor', None),
            "_poisson_nr_streak": int(getattr(sim, '_poisson_nr_streak', 0)),
            "_poisson_direct_nr_remaining": int(getattr(sim, '_poisson_direct_nr_remaining', 0)),
            "plume_dirichlet_right": bool(getattr(sim, 'plume_dirichlet_right', False)),
        },
        "sim_histories": {
            k: list(getattr(sim, k, []))
            for k in (
                "energy_history_t", "energy_history_ke_i", "energy_history_ke_e",
                "energy_history_fe", "energy_history_tot",
                "charge_history_t", "charge_history_q_i", "charge_history_q_e",
                "charge_history_q_b", "charge_history_q_free", "charge_history_q_net",
                "potential_history", "ion_current_history",
                "substep_history_iter", "substep_history_ion", "substep_history_e",
                "plume_history_iterations", "plume_history_dx", "plume_dx_history",
            )
        },
        "zone_history_dx": {k: list(v) for k, v in getattr(sim, 'zone_history_dx', {}).items()},
    }
    write_scenario_state(checkpoint_file, ckpt)


def _restore_sim_checkpoint(checkpoint_file, sim):
    """Restore simulator state from checkpoint_file if present. Returns tuple or None."""
    ckpt = read_scenario_state(checkpoint_file)
    if not isinstance(ckpt, dict) or "V" not in ckpt:
        return None

    mesh_changed = (
        ckpt["nx"] != sim.nx
        or ckpt["ny"] != sim.ny
        or not np.array_equal(ckpt["x_coords"], sim.x_coords)
        or not np.array_equal(ckpt["y_coords"], sim.y_coords)
    )
    if mesh_changed:
        sim.nx = ckpt["nx"]
        sim.ny = ckpt["ny"]
        sim.Lx = ckpt["Lx"]
        sim.Ly = ckpt["Ly"]
        sim.dx = ckpt["dx"]
        sim.dy = ckpt["dy"]
        sim.x_coords = ckpt["x_coords"].copy()
        sim.y_coords = ckpt["y_coords"].copy()
        sim.x_pts = sim.x_coords
        sim.y_pts = sim.y_coords
        sim.xpts = sim.x_coords
        sim.ypts = sim.y_coords
        sim.x_coords_m = sim.x_coords * 1e-3
        sim.y_coords_m = sim.y_coords * 1e-3
        sim.X = ckpt["X"].copy()
        sim.Y = ckpt["Y"].copy()
        sim.dx_cells = ckpt["dx_cells"].copy()
        sim.dy_cells = ckpt["dy_cells"].copy()
        sim.dx_min = ckpt["dx_min"]
        sim.dx_max = ckpt["dx_max"]
        sim.hx_cells = ckpt["hx_cells"].copy()
        sim.cvol_r_1d = ckpt["cvol_r_1d"].copy()
        sim.cvol_x_1d = ckpt["cvol_x_1d"].copy()
        sim.cell_vol_1d = ckpt["cell_vol_1d"].copy()
        sim.cell_vol_2d = ckpt["cell_vol_2d"].copy()
        sim.cell_area_1d = ckpt["cell_area_1d"].copy()
        sim.cell_area_2d = ckpt["cell_area_2d"].copy()
        sim.zone_configs = copy.deepcopy(ckpt.get("zone_configs"))
        sim.zone_boundaries = ckpt.get("zone_boundaries")
        sim.zone_dx = ckpt.get("zone_dx")
        sim.zone_offsets = ckpt.get("zone_offsets")
        sim.T_map_new = np.full((sim.ny, sim.nx), 300.0, dtype=sim.Tmap.dtype)
        sim.laplacian_lu = None
        if hasattr(sim, '_recompute_cell_constants'):
            sim._recompute_cell_constants()
        if hasattr(sim, '_update_taichi_mesh_constants'):
            sim._update_taichi_mesh_constants()

    sim.isBound = ckpt["isBound"].copy()
    sim.V_fixed = ckpt["V_fixed"].copy()
    if ckpt.get("V_dc") is not None:
        sim.V_dc = ckpt["V_dc"].copy()
    if ckpt.get("Vdc") is not None:
        sim.Vdc = ckpt["Vdc"].copy()
    sim.plume_dirichlet_right = bool(ckpt.get("scalars", {}).get("plume_dirichlet_right", getattr(sim, 'plume_dirichlet_right', False)))

    if mesh_changed:
        sim.Bx = np.zeros((sim.ny, sim.nx), dtype=sim.Ex.dtype)
        sim.By = np.zeros((sim.ny, sim.nx), dtype=sim.Ex.dtype)
        sim.Bz = np.zeros((sim.ny, sim.nx), dtype=sim.Ex.dtype)
        sim.current_prim_ppc_map = np.zeros((sim.ny, sim.nx), dtype=int)
        if hasattr(sim, 'build_sparse_matrix'):
            sim.build_sparse_matrix()
    elif getattr(sim, 'laplacian_lu', None) is None and hasattr(sim, 'build_sparse_matrix'):
        sim.build_sparse_matrix()
    sim.V = ckpt["V"].copy()
    sim.Ex = ckpt["Ex"].copy()
    sim.Ey = ckpt["Ey"].copy()
    sim.rho = ckpt["rho"].copy()
    sim.Tmap = ckpt["Tmap"].copy()
    sim.T_map = sim.Tmap
    sim.T_grids = list(ckpt.get("T_grids", []))
    sim.mask_grids = [m.copy() for m in ckpt.get("mask_grids", [])]
    sim.damage_map = ckpt["damage_map"].copy()
    sim.eroded_depth = ckpt["eroded_depth"].copy()
    sim.accum_ppc_map = ckpt["accum_ppc_map"].copy()
    sim.accum_cex_ppc_map = ckpt["accum_cex_ppc_map"].copy()
    sim.current_ppc_map = ckpt["current_ppc_map"].copy()
    sim.current_cex_ppc_map = ckpt["current_cex_ppc_map"].copy()
    if ckpt.get("current_prim_ppc_map") is not None:
        sim.current_prim_ppc_map = ckpt["current_prim_ppc_map"].copy()
    sim.ppc_steps_count = int(ckpt.get("ppc_steps_count", 0))

    num_p = int(ckpt["num_p"])
    if num_p > sim.max_p:
        new_cap = max(num_p, int(sim.max_p * 1.5))
        for attr in ("p_x", "p_y", "p_vx", "p_vy", "p_vz"):
            setattr(sim, attr, np.zeros(new_cap, dtype=getattr(sim, attr).dtype))
        sim.p_isCEX = np.zeros(new_cap, dtype=bool)
        sim.max_p = new_cap
    if num_p > 0:
        sim.p_x[:num_p] = ckpt["p_x"]
        sim.p_y[:num_p] = ckpt["p_y"]
        sim.p_vx[:num_p] = ckpt["p_vx"]
        sim.p_vy[:num_p] = ckpt["p_vy"]
        sim.p_vz[:num_p] = ckpt["p_vz"]
        sim.p_isCEX[:num_p] = ckpt["p_isCEX"]
    sim.num_p = num_p

    num_e = int(ckpt["num_e"])
    if num_e > sim.max_e:
        new_cap = max(num_e, int(sim.max_e * 1.5))
        for attr in ("e_x", "e_y", "e_vx", "e_vy", "e_vz"):
            setattr(sim, attr, np.zeros(new_cap, dtype=getattr(sim, attr).dtype))
        sim.max_e = new_cap
    if num_e > 0:
        sim.e_x[:num_e] = ckpt["e_x"]
        sim.e_y[:num_e] = ckpt["e_y"]
        sim.e_vx[:num_e] = ckpt["e_vx"]
        sim.e_vy[:num_e] = ckpt["e_vy"]
        sim.e_vz[:num_e] = ckpt["e_vz"]
    sim.num_e = num_e

    for k, v in ckpt.get("scalars", {}).items():
        setattr(sim, k, v)
    for k, v in ckpt.get("sim_histories", {}).items():
        setattr(sim, k, list(v))
    sim.exit_ion_current_history = sim.ion_current_history
    sim.zone_history_dx = {k: list(v) for k, v in ckpt.get("zone_history_dx", {}).items()}

    return (
        int(ckpt["scenario_iters"]),
        ckpt.get("first_grid_entry_iter"),
        float(ckpt["last_valid_div"]) if ckpt.get("last_valid_div") is not None else None,
        float(ckpt["last_valid_div_mid"]) if ckpt.get("last_valid_div_mid") is not None else None,
        float(ckpt.get("comp_time_s", 0.0)),
        ckpt.get("hist_dict", {}),
    )


def _lower_worker_priority():
    """Lower worker subprocess priority so the GUI event loop stays responsive."""
    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def write_scenario_meta(state_file: str, state_dict: dict):
    """Write lightweight telemetry metadata (<500 B) for fast dropdown & interim results updates."""
    if not state_file or not isinstance(state_dict, dict):
        return
    meta = {
        "status": state_dict.get("status", "running"),
        "iter": int(state_dict.get("iter", 0)),
        "max_iters": state_dict.get("max_iters"),
        "parameter_value": state_dict.get("parameter_value"),
        "steady_state_reached": bool(state_dict.get("steady_state_reached", False)),
        "computation_time_s": float(state_dict.get("computation_time_s", 0.0)),
        "t_sim_us": state_dict.get("t_sim_us"),
        "min_pot": state_dict.get("min_pot"),
        "div": state_dict.get("div"),
        "div_mid": state_dict.get("div_mid"),
        "exit_ion_current_A": state_dict.get("exit_ion_current_A"),
        "perveance_effective": state_dict.get("perveance_effective"),
        "perveance_max": state_dict.get("perveance_max"),
        "perveance_fraction": state_dict.get("perveance_fraction"),
        "transparency": state_dict.get("transparency"),
        "total_energy_J": state_dict.get("total_energy_J"),
        "total_charge_C": state_dict.get("total_charge_C"),
        "field_energy_J": state_dict.get("field_energy_J"),
        "T_grids": state_dict.get("T_grids"),
    }
    write_scenario_state(state_file + ".meta", meta)


def _collect_runtime_metrics(sim, scenario_iters, scenario_params, last_valid_div, last_valid_div_mid):
    """Collect runtime-derived metrics, returning None for quantities not yet available."""
    if scenario_iters <= 0:
        return {
            "t_sim_us": None,
            "min_pot": None,
            "div": None,
            "div_mid": None,
            "exit_ion_current_A": None,
            "perveance_effective": None,
            "perveance_max": None,
            "perveance_fraction": None,
            "transparency": None,
            "total_energy_J": None,
            "total_charge_C": None,
            "field_energy_J": None,
        }

    dt_val = float(getattr(sim, 'dt', 5e-10))
    t_sim_us = float(scenario_iters * dt_val * 1e6)

    min_pot_val = getattr(sim, 'min_pot', getattr(sim, 'saddle_point_potential', np.nan))
    min_pot = float(min_pot_val) if (min_pot_val is not None and np.isfinite(min_pot_val)) else None

    div_val = getattr(sim, 'current_div', np.nan)
    div = float(div_val) if (div_val is not None and np.isfinite(div_val)) else last_valid_div

    div_mid_val = getattr(sim, 'current_div_mid', np.nan)
    div_mid = float(div_mid_val) if (div_mid_val is not None and np.isfinite(div_mid_val)) else last_valid_div_mid

    entered_optics = float(getattr(sim, 'entered_optics', 0.0))
    transmitted_ions = float(getattr(sim, 'transmitted_ions', 0.0))

    if entered_optics <= 0.0:
        trans = None
    else:
        trans_raw = float(sim.get_transparency()) if hasattr(sim, 'get_transparency') else 0.0
        trans = trans_raw if np.isfinite(trans_raw) else None

    if transmitted_ions <= 0.0 and div is None:
        i_exit = None
    else:
        i_raw = float(getattr(sim, 'exit_ion_current_avg', getattr(sim, 'exit_ion_current_step', 0.0)))
        i_exit = i_raw if np.isfinite(i_raw) else None

    p_eff_raw, p_max_raw, perv_frac_raw = compute_perveance_metrics_static(
        grids=scenario_params.get("grids", []),
        i_exit=i_exit if i_exit is not None else 0.0,
        q_ion=getattr(sim, 'q_ion', 1.602e-19),
        m_ion=getattr(sim, 'm_ion', 131.293 * 1.6605e-27),
        is_axisymmetric=getattr(sim, 'is_axisymmetric', False),
        geometry=getattr(sim, 'geometry', 'half_hole'),
    )
    p_max = float(p_max_raw) if np.isfinite(p_max_raw) else None
    if i_exit is None:
        p_eff = None
        perv_frac = None
    else:
        p_eff = float(p_eff_raw) if np.isfinite(p_eff_raw) else None
        perv_frac = float(perv_frac_raw) if np.isfinite(perv_frac_raw) else None

    e_tot_hist = getattr(sim, 'energy_history_tot', None)
    total_energy_J = float(e_tot_hist[-1]) if (e_tot_hist and np.isfinite(e_tot_hist[-1])) else None

    fe_hist = getattr(sim, 'energy_history_fe', None)
    field_energy_J = float(fe_hist[-1]) if (fe_hist and np.isfinite(fe_hist[-1])) else None

    q_net_hist = getattr(sim, 'charge_history_q_net', None)
    total_charge_C = float(q_net_hist[-1]) if (q_net_hist and np.isfinite(q_net_hist[-1])) else None

    return {
        "t_sim_us": t_sim_us,
        "min_pot": min_pot,
        "div": div,
        "div_mid": div_mid,
        "exit_ion_current_A": i_exit,
        "perveance_effective": p_eff,
        "perveance_max": p_max,
        "perveance_fraction": perv_frac,
        "transparency": trans,
        "total_energy_J": total_energy_J,
        "total_charge_C": total_charge_C,
        "field_energy_J": field_energy_J,
    }


def write_scenario_state(state_file: str, data: dict):
    """Atomically write scenario display snapshot to disk for real-time GUI tracking."""
    if not state_file:
        return
    tmp_path = state_file + f".{os.getpid()}.tmp"
    try:
        with open(tmp_path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, state_file)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def read_scenario_state(state_file: str):
    """Read scenario display snapshot from disk."""
    if not state_file or not os.path.exists(state_file):
        return None
    try:
        with open(state_file, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def apply_sweep_param_to_dict(base_params: dict, param_id: str, value: float, sweep_config: dict = None) -> dict:
    """
    Apply a single swept parameter value to a copy of the simulation parameters dict.
    Handles grid voltages, geometry, plasma densities, temperatures, and optional
    coupled upstream_gap_mm updates.
    """
    params = copy.deepcopy(base_params)

    # 1. Direct scalar parameters
    if param_id in ("Te_up", "n0_plasma", "Ti", "n0", "Tn", "Te", "upstream_gap_mm", "neut_x", "neut_r", "target_ppc"):
        params[param_id] = float(value)

    # 2. Grid-specific parameters
    elif param_id.startswith("grid_"):
        parts = param_id.split("_")  # e.g. ["grid", "1", "V"] or ["grid", "2", "gap"]
        if len(parts) >= 3:
            grid_idx = int(parts[1]) - 1
            prop_key = parts[2]
            grids = params.get("grids", [])
            if 0 <= grid_idx < len(grids):
                grids[grid_idx][prop_key] = float(value)
                params["grids"] = grids

    # 2.5 Optional dynamic update of upstream_gap_mm from influencing parameters
    auto_gap_updated = False
    if isinstance(sweep_config, dict) and sweep_config.get("auto_update_upstream_gap", False):
        coupled_gap = resolve_swept_upstream_gap(
            param_id=param_id,
            params=params,
            coupling_meta=sweep_config.get("upstream_gap_coupling"),
        )
        if coupled_gap is not None and coupled_gap > 0.0:
            params["upstream_gap_mm"] = float(coupled_gap)
            auto_gap_updated = True

    # 3. Synchronize auto-computed axial domain length (Lx) and neutralizer position (neut_x)
    #    when an axial geometry parameter is swept so shrinking/growing gaps keep plume length valid.
    grid_parts = param_id.split("_") if param_id.startswith("grid_") else []
    is_axial_geom_param = (
        param_id == "upstream_gap_mm"
        or auto_gap_updated
        or (len(grid_parts) >= 3 and grid_parts[2] in ("t", "gap"))
    )
    grids = params.get("grids", [])
    if is_axial_geom_param and grids:
        total_grid_thickness = sum(float(g["t"]) + float(g["gap"]) for g in grids)
        user_gap = float(params.get("upstream_gap_mm", 0.0))

        if params.get("user_overrode_Lx") is False:
            params["Lx"] = round(user_gap + total_grid_thickness, 3) if user_gap > 0.0 else None

        if params.get("user_overrode_neut_x") is False and user_gap > 0.0 and params.get("Lx"):
            x_exit = user_gap + total_grid_thickness - float(grids[-1]["gap"])
            eff_lx = max(float(params["Lx"]), user_gap + total_grid_thickness)
            plume_span = max(eff_lx - x_exit, 0.0)
            params["neut_x"] = round(x_exit + 0.9 * plume_span, 3)

    return params


def compute_perveance_metrics_static(
    grids: list,
    i_exit: float,
    q_ion: float = 1.602e-19,
    m_ion: float = 131.293 * 1.6605e-27,
    is_axisymmetric: bool = False,
    geometry: str = 'half_hole',
    aperture_area: float = None,
    injection_area: float = None,
) -> tuple:
    """
    Calculates effective perveance, maximum Child-Langmuir perveance (Goebel-Katz),
    and perveance fraction.

    Child-Langmuir space-charge limited current perveance limit (Goebel & Katz)
    MUST evaluate over the physical aperture open area through which ions are extracted (r_s),
    NEVER over the upstream simulation domain radius (R_domain / Ly).
    """
    if not np.isfinite(i_exit) or i_exit < 0.0:
        i_exit = 0.0

    v_screen = 0.0
    v_accel = 0.0
    gap_mm = 1.0
    t_screen_mm = 0.5
    r_screen_mm = 1.0

    if grids and len(grids) > 0:
        v_screen = float(grids[0].get('V', 0.0))
        gap_mm = float(grids[0].get('gap', 1.0))
        t_screen_mm = float(grids[0].get('t', 0.5))
        r_screen_mm = float(grids[0].get('r', 1.0))
        if len(grids) > 1:
            v_accel = float(grids[1].get('V', 0.0))

    v_total = max(v_screen - v_accel, 0.0)

    # Peffective = I_exit / (V_total^1.5)
    if v_total > 0.0 and i_exit > 0.0:
        p_eff = float(i_exit / (v_total ** 1.5))
    else:
        p_eff = 0.0

    eps_0 = 8.8541878128e-12
    if q_ion <= 0.0 or m_ion <= 0.0:
        q_ion = 1.602e-19
        m_ion = 131.293 * 1.6605e-27

    l_g = max(gap_mm * 1e-3, 1e-6)
    t_s = max(t_screen_mm * 1e-3, 0.0)
    r_s = max(r_screen_mm * 1e-3, 1e-6)
    if is_axisymmetric:
        # 3D circular aperture (radial + azimuthal transverse Laplacian): l_e^2 = (l_g + t_s)^2 + r_s^2
        l_e_sq = (l_g + t_s) ** 2 + (r_s ** 2)
    else:
        # 2D planar slit (single transverse dimension y): l_e^2 = (l_g + t_s)^2 + (r_s / 2)^2
        l_e_sq = (l_g + t_s) ** 2 + 0.25 * (r_s ** 2)

    # Physical screen grid extraction aperture open area in m^2:
    if aperture_area is not None and aperture_area > 0.0:
        area = float(aperture_area)
    elif is_axisymmetric:
        # Full 3D circular aperture: A = π * r_s^2
        area = np.pi * (r_s ** 2)
    else:
        # 2D Cartesian slab geometry with 1 mm unit depth (1e-3 m):
        if geometry == 'one_hole':
            slit_width_m = 2.0 * r_s
        elif geometry == 'two_holes':
            slit_width_m = 4.0 * r_s
        else:
            slit_width_m = r_s
        _unit_depth_m = 1e-3
        area = slit_width_m * _unit_depth_m

    p_max = float((4.0 * eps_0 / 9.0) * np.sqrt(2.0 * q_ion / m_ion) * (area / l_e_sq))

    if p_max > 0.0 and np.isfinite(p_eff):
        perv_frac = float(p_eff / p_max)
    else:
        perv_frac = 0.0

    return p_eff, p_max, perv_frac


def sample_indices_spatially_uniform(x: np.ndarray, limit: int, n_bins: int = 20) -> np.ndarray:
    """Select up to `limit` particle indices distributed uniformly across axial coordinate `x`."""
    n = len(x)
    if limit is None or limit <= 0 or n <= limit:
        return np.arange(n, dtype=np.intp)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_max <= x_min + 1e-12:
        step = max(1, n // limit)
        return np.arange(0, n, step, dtype=np.intp)[:limit]

    edges = np.linspace(x_min, x_max, n_bins + 1)
    bin_ids = np.clip(np.searchsorted(edges[1:-1], x, side='right'), 0, n_bins - 1)
    non_empty = [b for b in (np.flatnonzero(bin_ids == i) for i in range(n_bins)) if len(b) > 0]
    if not non_empty:
        step = max(1, n // limit)
        return np.arange(0, n, step, dtype=np.intp)[:limit]

    selected = []
    remaining_quota = limit
    remaining_bins = list(non_empty)
    while remaining_bins and remaining_quota > 0:
        per_bin = max(1, remaining_quota // len(remaining_bins))
        next_bins = []
        progressed = False
        for b_idx in remaining_bins:
            if remaining_quota <= 0:
                break
            if len(b_idx) <= per_bin:
                selected.append(b_idx)
                remaining_quota -= len(b_idx)
                progressed = True
            else:
                next_bins.append(b_idx)
        if not progressed:
            rem_mod = remaining_quota % len(next_bins)
            for i_b, b_idx in enumerate(next_bins):
                take = min(per_bin + (1 if i_b < rem_mod else 0), len(b_idx))
                if take > 0:
                    pick = np.linspace(0, len(b_idx) - 1, take, dtype=np.intp)
                    selected.append(b_idx[pick])
            break
        remaining_bins = next_bins

    if not selected:
        return np.arange(0, n, max(1, n // limit), dtype=np.intp)[:limit]
    out = np.concatenate(selected)
    out.sort()
    return out[:limit]


def extract_display_particles(sim, scatter_limit=1000, return_electron_energy=False):
    """
    Extract particle coordinates and energy arrays for GUI visualization.
    Coordinates (px, py) are in millimeters matching the simulator domain [0, Lx] and [0, Ly].
    """
    num_p = getattr(sim, 'num_p', 0)
    num_e = getattr(sim, 'num_e', 0)
    m_ion = getattr(sim, 'm_ion', 131.293 * 1.6605e-27)
    m_e   = getattr(sim, 'm_e', 9.1093837e-31)
    q     = getattr(sim, 'q_ion', getattr(sim, 'q', 1.602e-19))

    prim_xy = np.empty((0, 2), dtype=np.float32)
    e_prim = np.empty(0, dtype=np.float32)
    cex_xy = np.empty((0, 2), dtype=np.float32)
    e_cex = np.empty(0, dtype=np.float32)
    elec_xy = np.empty((0, 2), dtype=np.float32)
    e_elec = np.empty(0, dtype=np.float32)

    if scatter_limit is None:
        # None - hide all particles
        if return_electron_energy:
            return prim_xy, e_prim, cex_xy, e_cex, elec_xy, e_elec
        return prim_xy, e_prim, cex_xy, e_cex, elec_xy

    # Extract ions
    if num_p > 0 and hasattr(sim, 'p_x') and hasattr(sim, 'p_y'):
        p_isCEX_raw = sim.p_isCEX[:num_p].copy() if hasattr(sim, 'p_isCEX') else np.zeros(num_p, dtype=bool)
        p_x_raw = sim.p_x[:num_p]
        p_y_raw = sim.p_y[:num_p]
        p_vx_raw = sim.p_vx[:num_p] if hasattr(sim, 'p_vx') else np.zeros(num_p)
        p_vy_raw = sim.p_vy[:num_p] if hasattr(sim, 'p_vy') else np.zeros(num_p)
        p_vz_raw = sim.p_vz[:num_p] if hasattr(sim, 'p_vz') else np.zeros(num_p)

        if scatter_limit == 0 or num_p <= scatter_limit:
            p_isCEX = p_isCEX_raw
            px, py = p_x_raw, p_y_raw
            pvx, pvy, pvz = p_vx_raw, p_vy_raw, p_vz_raw
        else:
            ion_idx = sample_indices_spatially_uniform(p_x_raw, int(scatter_limit))
            p_isCEX = p_isCEX_raw[ion_idx]
            px, py = p_x_raw[ion_idx], p_y_raw[ion_idx]
            pvx = p_vx_raw[ion_idx]
            pvy = p_vy_raw[ion_idx]
            pvz = p_vz_raw[ion_idx]

        prim_mask = ~p_isCEX
        cex_mask = p_isCEX

        if np.any(prim_mask):
            prim_xy = np.column_stack((px[prim_mask], py[prim_mask])).astype(np.float32)
            vsq = pvx[prim_mask]**2 + pvy[prim_mask]**2 + pvz[prim_mask]**2
            e_prim = (0.5 * m_ion * vsq / max(q, 1e-25)).astype(np.float32)

        if np.any(cex_mask):
            cex_xy = np.column_stack((px[cex_mask], py[cex_mask])).astype(np.float32)
            vsq = pvx[cex_mask]**2 + pvy[cex_mask]**2 + pvz[cex_mask]**2
            e_cex = (0.5 * m_ion * vsq / max(q, 1e-25)).astype(np.float32)

    # Extract electrons
    if num_e > 0 and hasattr(sim, 'e_x') and hasattr(sim, 'e_y'):
        e_x_raw = sim.e_x[:num_e]
        e_y_raw = sim.e_y[:num_e]
        e_vx_raw = sim.e_vx[:num_e] if hasattr(sim, 'e_vx') else np.zeros(num_e)
        e_vy_raw = sim.e_vy[:num_e] if hasattr(sim, 'e_vy') else np.zeros(num_e)
        e_vz_raw = sim.e_vz[:num_e] if hasattr(sim, 'e_vz') else np.zeros(num_e)
        if scatter_limit == 0 or num_e <= scatter_limit:
            ex, ey = e_x_raw, e_y_raw
            evx, evy, evz = e_vx_raw, e_vy_raw, e_vz_raw
        else:
            e_idx = sample_indices_spatially_uniform(e_x_raw, int(scatter_limit))
            ex, ey = e_x_raw[e_idx], e_y_raw[e_idx]
            evx, evy, evz = e_vx_raw[e_idx], e_vy_raw[e_idx], e_vz_raw[e_idx]
        elec_xy = np.column_stack((ex, ey)).astype(np.float32)
        vsq_e = evx**2 + evy**2 + evz**2
        e_elec = (0.5 * m_e * vsq_e / max(q, 1e-25)).astype(np.float32)

    if return_electron_energy:
        return prim_xy, e_prim, cex_xy, e_cex, elec_xy, e_elec
    return prim_xy, e_prim, cex_xy, e_cex, elec_xy


def run_single_sweep_scenario_worker(payload: dict) -> dict:
    """
    Worker function executed in an isolated OS process.
    Instantiates DigitalTwinSimulator, steps to steady state, and returns full metrics row.
    """
    scenario_idx = payload["scenario_idx"]
    param_id = payload["param_id"]
    parameter_value = payload["parameter_value"]
    base_params = payload["base_params"]
    steady_config = payload["steady_config"]
    cancel_file = payload.get("cancel_file")
    pause_file = payload.get("pause_file")
    active_view_file = payload.get("active_view_file")
    track_ptcls_file = payload.get("track_ptcls_file")
    sim_mode_file = payload.get("sim_mode_file")
    processes_file = payload.get("processes_file")
    trk_file = payload.get("trk_file")
    initial_track_ptcls = bool(payload.get("track_particles", False))
    status_dict = payload.get("status_dict")
    state_file = payload.get("state_file")
    scatter_limit = payload.get("scatter_limit", 1000)

    def _is_tracking_particles() -> bool:
        if track_ptcls_file is not None:
            return os.path.exists(track_ptcls_file)
        return initial_track_ptcls

    def _sync_sim_mode(params_dict: dict) -> str:
        if sim_mode_file is not None and os.path.exists(sim_mode_file):
            try:
                with open(sim_mode_file, "r", encoding="utf-8") as f:
                    m = f.read().strip()
                if m in ("Both", "Thermal", "Erosion", "Trajectories"):
                    params_dict["sim_mode"] = m
            except Exception:
                pass
        if processes_file is not None and os.path.exists(processes_file):
            try:
                with open(processes_file, "r", encoding="utf-8") as f:
                    parts = f.read().strip().split(",")
                if len(parts) == 2:
                    params_dict["enable_see"] = bool(int(parts[0]))
                    params_dict["enable_cex"] = bool(int(parts[1]))
            except Exception:
                pass
        return str(params_dict.get("sim_mode", "Both"))

    from physics.active_clock import ActiveDurationTracker, get_active_clock
    _lower_worker_priority()
    scenario_timer = ActiveDurationTracker(max_gap=None)
    scenario_timer.start()
    t_start = get_active_clock()

    # Apply parameter variation
    scenario_params = apply_sweep_param_to_dict(
        base_params,
        param_id,
        parameter_value,
        sweep_config=payload.get("sweep_config"),
    )
    _sync_sim_mode(scenario_params)

    sim = DigitalTwinSimulator()
    sim.build_domain(scenario_params)
    if hasattr(sim, 'enable_perf_monitor'):
        sim.enable_perf_monitor(log_every=50)

    window = int(steady_config.get("window", 100))
    thresh = float(steady_config.get("threshold", 1.0))
    max_iters = int(steady_config.get("max_iterations", 5000))
    min_iters = int(steady_config.get("min_iterations", 500))
    ignore_convergence = bool(steady_config.get("ignore_convergence", False))

    scenario_iters = 0
    steady_reached = False
    max_hit = False
    first_grid_entry_iter = None

    prim_xy = np.empty((0, 2), dtype=np.float32)
    e_prim = np.empty(0, dtype=np.float32)
    cex_xy = np.empty((0, 2), dtype=np.float32)
    e_cex = np.empty(0, dtype=np.float32)
    elec_xy = np.empty((0, 2), dtype=np.float32)

    n_grids = len(scenario_params.get("grids", []))
    iter_hist = []
    time_hist = []
    div_hist = []
    div_mid_hist = []
    ebs_hist = []
    trans_hist = []
    ion_current_hist = []
    ion_current_avg_hist = []
    trans_ions_hist = []
    active_cells_hist = []
    low_ppc_cells_hist = []
    T_hists = {i: [] for i in range(n_grids)}
    tracking_buffer = []
    gif_frame_history = []
    last_tracked_iter = -1
    last_valid_div = None
    last_valid_div_mid = None
    prev_comp_time_s = 0.0
    eff_extract_limit = 300000

    checkpoint_file = payload.get("checkpoint_file")
    if payload.get("resume_from_checkpoint") and checkpoint_file:
        restored = _restore_sim_checkpoint(checkpoint_file, sim)
        if restored is not None:
            (
                scenario_iters,
                first_grid_entry_iter,
                last_valid_div,
                last_valid_div_mid,
                prev_comp_time_s,
                hd,
            ) = restored
            iter_hist = list(hd.get("iter_hist", iter_hist))
            time_hist = list(hd.get("time_hist", time_hist))
            div_hist = list(hd.get("div_hist", div_hist))
            div_mid_hist = list(hd.get("div_mid_hist", div_mid_hist))
            ebs_hist = list(hd.get("ebs_hist", ebs_hist))
            trans_hist = list(hd.get("trans_hist", trans_hist))
            ion_current_hist = list(hd.get("ion_current_hist", ion_current_hist))
            ion_current_avg_hist = list(hd.get("ion_current_avg_hist", ion_current_avg_hist))
            trans_ions_hist = list(hd.get("trans_ions_hist", trans_ions_hist))
            active_cells_hist = list(hd.get("active_cells_hist", active_cells_hist))
            low_ppc_cells_hist = list(hd.get("low_ppc_cells_hist", low_ppc_cells_hist))
            T_hists = {k: list(v) for k, v in hd.get("T_hists", T_hists).items()}
            gif_frame_history = list(hd.get("gif_frame_history", gif_frame_history))
            tracking_buffer = list(hd.get("tracking_buffer", tracking_buffer))
            last_tracked_iter = int(hd.get("last_tracked_iter", last_tracked_iter))
            try:
                prim_xy, e_prim, cex_xy, e_cex, elec_xy, _ = extract_display_particles(
                    sim, eff_extract_limit, return_electron_energy=True
                )
            except Exception:
                pass

    init_rt = _collect_runtime_metrics(sim, scenario_iters, scenario_params, last_valid_div, last_valid_div_mid)
    init_state = {
        "status": "running",
        "iter": scenario_iters,
        "max_iters": max_iters,
        "parameter_value": parameter_value,
        "steady_state_reached": False,
        "computation_time_s": float(prev_comp_time_s),
        **init_rt,
        "prim_xy": prim_xy,
        "e_prim_eV": e_prim,
        "cex_xy": cex_xy,
        "e_cex_eV": e_cex,
        "elec_xy": elec_xy,
        "iter_history": list(iter_hist),
        "time_history": list(time_hist),
        "div_history": list(div_hist),
        "div_mid_history": list(div_mid_hist),
        "ebs_history": list(ebs_hist),
        "transparency_history": list(trans_hist),
        "ion_current_exit_history": list(ion_current_hist),
        "ion_current_exit_avg_history": list(ion_current_avg_hist),
        "transmitted_ions_history": list(trans_ions_hist),
        "active_cells_history": list(active_cells_hist),
        "low_ppc_cells_history": list(low_ppc_cells_hist),
        "substep_history_iter": list(getattr(sim, 'substep_history_iter', [])),
        "substep_history_ion": list(getattr(sim, 'substep_history_ion', [])),
        "substep_history_e": list(getattr(sim, 'substep_history_e', [])),
        "plume_history_iterations": list(getattr(sim, 'plume_history_iterations', [0])),
        "plume_history_dx": list(getattr(sim, 'plume_history_dx', [float(getattr(sim, 'dx', 0.04))])),
        "plume_dx_history": list(getattr(sim, 'plume_dx_history', [(0, float(getattr(sim, 'dx', 0.04)))])),
        "zone_history_dx": {k: list(v) for k, v in getattr(sim, 'zone_history_dx', {}).items()},
        "zone_configs": getattr(sim, 'zone_configs', None),
        "T_histories": {k: list(v) for k, v in T_hists.items()},
        "T_grids": [float(t) for t in getattr(sim, 'T_grids', [300.0] * n_grids)],
        "Tmap": sim.Tmap.copy() if getattr(sim, 'Tmap', None) is not None else None,
        "mask_grids": [m.copy() for m in getattr(sim, 'mask_grids', [])] if getattr(sim, 'mask_grids', None) else [],
        "isBound": sim.isBound.copy() if getattr(sim, 'isBound', None) is not None else None,
        "X": sim.X.copy() if getattr(sim, 'X', None) is not None else None,
        "Y": sim.Y.copy() if getattr(sim, 'Y', None) is not None else None,
        "x_coords": sim.x_coords.copy() if getattr(sim, 'x_coords', None) is not None else None,
        "y_coords": sim.y_coords.copy() if getattr(sim, 'y_coords', None) is not None else None,
        "V": sim.V.copy() if hasattr(sim, 'V') and sim.V is not None else None,
        "Lx": float(getattr(sim, 'Lx', 3.0)),
        "Ly": float(getattr(sim, 'Ly', 3.0)),
        "truncate_downstream_plume": bool(scenario_params.get("truncate_downstream_plume", getattr(sim, "truncate_downstream_plume", False))),
        "upstream_gap_mm": float(getattr(sim, 'upstream_gap_mm', 0.0)),
        "grids": scenario_params.get("grids", []),
        "sim_mode": str(scenario_params.get("sim_mode", "Both")),
    }
    if status_dict is not None:
        status_dict[scenario_idx] = init_state
    if state_file:
        write_scenario_state(state_file, init_state)
        write_scenario_meta(state_file, init_state)

    parent_pid = os.getppid()

    while True:
        if cancel_file and (scenario_iters % 5 == 0) and os.path.exists(cancel_file):
            break
        if scenario_iters % 20 == 0 and not _is_parent_alive(parent_pid):
            break

        if pause_file and os.path.exists(pause_file):
            scenario_timer.pause()
            t_pause_start = get_active_clock()
            try:
                prim_xy, e_prim, cex_xy, e_cex, elec_xy = extract_display_particles(sim, eff_extract_limit)
            except Exception:
                pass
            if _is_tracking_particles() and last_tracked_iter != scenario_iters:
                try:
                    ptcl_data = sim.get_particle_kinematics()
                    if ptcl_data.size > 0:
                        tracking_buffer.append(ptcl_data)
                        last_tracked_iter = scenario_iters
                        if trk_file:
                            write_scenario_state(trk_file, tracking_buffer)
                except Exception:
                    pass
            paused_state = dict(run_state) if 'run_state' in locals() else dict(init_state)
            paused_rt = _collect_runtime_metrics(sim, scenario_iters, scenario_params, last_valid_div, last_valid_div_mid)
            paused_state["status"] = "paused"
            paused_state["iter"] = scenario_iters
            paused_state["computation_time_s"] = float(prev_comp_time_s + scenario_timer.get_duration())
            paused_state.update(paused_rt)
            paused_state["energy_history_fe"] = list(getattr(sim, 'energy_history_fe', []))
            paused_state["energy_history_tot"] = list(getattr(sim, 'energy_history_tot', []))
            paused_state["charge_history_q_net"] = list(getattr(sim, 'charge_history_q_net', []))
            paused_state["prim_xy"] = prim_xy
            paused_state["e_prim_eV"] = e_prim
            paused_state["cex_xy"] = cex_xy
            paused_state["e_cex_eV"] = e_cex
            paused_state["elec_xy"] = elec_xy
            paused_state["gif_frame_history"] = list(gif_frame_history)
            paused_state["T_grids"] = [float(t) for t in getattr(sim, 'T_grids', [])]
            paused_state["Tmap"] = sim.Tmap.copy() if getattr(sim, 'Tmap', None) is not None else None
            paused_state["mask_grids"] = [m.copy() for m in getattr(sim, 'mask_grids', [])] if getattr(sim, 'mask_grids', None) else []
            paused_state["isBound"] = sim.isBound.copy() if getattr(sim, 'isBound', None) is not None else None
            paused_state["X"] = sim.X.copy() if getattr(sim, 'X', None) is not None else None
            paused_state["Y"] = sim.Y.copy() if getattr(sim, 'Y', None) is not None else None
            paused_state["x_coords"] = sim.x_coords.copy() if getattr(sim, 'x_coords', None) is not None else None
            paused_state["y_coords"] = sim.y_coords.copy() if getattr(sim, 'y_coords', None) is not None else None
            if status_dict is not None and trk_file is None:
                paused_state["tracking_buffer"] = list(tracking_buffer)
            if status_dict is not None:
                status_dict[scenario_idx] = paused_state
            if state_file:
                write_scenario_state(state_file, paused_state)
                write_scenario_meta(state_file, paused_state)

            while os.path.exists(pause_file):
                if cancel_file and os.path.exists(cancel_file):
                    break
                if _is_tracking_particles() and len(tracking_buffer) == 0 and scenario_iters > 0:
                    try:
                        ptcl_data = sim.get_particle_kinematics()
                        if ptcl_data.size > 0:
                            tracking_buffer.append(ptcl_data)
                            last_tracked_iter = scenario_iters
                            if trk_file:
                                write_scenario_state(trk_file, tracking_buffer)
                    except Exception:
                        pass
                time.sleep(0.05)
            scenario_timer.start()
            t_start += (get_active_clock() - t_pause_start)
            resumed_state = dict(paused_state)
            resumed_state["status"] = "running"
            if status_dict is not None:
                status_dict[scenario_idx] = resumed_state
            if state_file:
                write_scenario_state(state_file, resumed_state)
                write_scenario_meta(state_file, resumed_state)

        if scenario_iters % 10 == 0:
            _sync_sim_mode(scenario_params)
        sim.step(scenario_params)
        scenario_timer.tick()
        if hasattr(sim, 'get_total_energy'):
            try:
                sim.get_total_energy()
            except Exception:
                pass
        if hasattr(sim, 'get_total_charge'):
            try:
                sim.get_total_charge()
            except Exception:
                pass
        scenario_iters += 1

        div_val = getattr(sim, 'current_div', np.nan)
        div_c = float(div_val) if (div_val is not None and np.isfinite(div_val)) else np.nan
        div_mid_val = getattr(sim, 'current_div_mid', np.nan)
        div_m = float(div_mid_val) if (div_mid_val is not None and np.isfinite(div_mid_val)) else np.nan
        min_pot_val = getattr(sim, 'min_pot', getattr(sim, 'saddle_point_potential', np.nan))
        min_pot_c = float(min_pot_val) if (min_pot_val is not None and np.isfinite(min_pot_val)) else 0.0

        if np.isfinite(div_c):
            last_valid_div = div_c
        if np.isfinite(div_m):
            last_valid_div_mid = div_m

        dt_val = float(getattr(sim, 'dt', 5e-10))
        t_sim_s = float(scenario_iters * dt_val)
        trans_c = float(sim.get_transparency()) if hasattr(sim, 'get_transparency') else 0.0
        i_inst_c = float(getattr(sim, 'exit_ion_current_step', 0.0))
        i_avg_c = float(getattr(sim, 'exit_ion_current_avg', i_inst_c))
        i_step_c = i_avg_c
        trans_ions_c = int(round(float(getattr(sim, 'transmitted_ions_step', 0.0))))
        act_cells_c = int(getattr(sim, 'total_active_cells', 0))
        low_ppc_c = int(getattr(sim, 'low_ppc_cells', 0))
        t_grids_c = getattr(sim, 'T_grids', [])

        from physics.step.probes import append_despiked_potential
        iter_hist.append(scenario_iters)
        time_hist.append(t_sim_s)
        div_hist.append(div_c)
        div_mid_hist.append(div_m)
        append_despiked_potential(ebs_hist, min_pot_c)
        trans_hist.append(trans_c)
        ion_current_hist.append(i_inst_c)
        ion_current_avg_hist.append(i_avg_c)
        trans_ions_hist.append(trans_ions_c)
        active_cells_hist.append(act_cells_c)
        low_ppc_cells_hist.append(low_ppc_c)
        for g_i, g_T in enumerate(t_grids_c):
            T_hists.setdefault(g_i, []).append(float(g_T))

        if _is_tracking_particles() and (scenario_iters % 10 == 0 or scenario_iters <= 5):
            try:
                ptcl_data = sim.get_particle_kinematics()
                if ptcl_data.size > 0:
                    tracking_buffer.append(ptcl_data)
                    last_tracked_iter = scenario_iters
                    if trk_file:
                        write_scenario_state(trk_file, tracking_buffer)
            except Exception:
                pass

        if (status_dict is not None or state_file is not None) and (scenario_iters % 10 == 0 or scenario_iters <= 5):
            # Check if this scenario is currently being viewed in the GUI
            is_active_view = True
            if active_view_file and os.path.exists(active_view_file):
                try:
                    with open(active_view_file, "r") as f:
                        is_active_view = (f.read().strip() == str(scenario_idx))
                except Exception:
                    is_active_view = False

            gui_scatter_limit = payload.get("scatter_limit")
            if gui_scatter_limit is None:
                gui_scatter_limit = 4000
            else:
                gui_scatter_limit = max(500, int(gui_scatter_limit))

            if scenario_iters % 20 == 0 or scenario_iters <= 5:
                try:
                    prim_xy, e_prim, cex_xy, e_cex, elec_xy, e_elec = extract_display_particles(sim, eff_extract_limit, return_electron_energy=True)
                except Exception:
                    pass
                has_g_ptcls = (len(prim_xy) > 0) or (len(cex_xy) > 0) or (len(elec_xy) > 0)
                gif_frame_history.append({
                    'iteration': scenario_iters,
                    'hist_idx': max(0, len(iter_hist) - 1),
                    'prim_xy': prim_xy.copy(),
                    'cex_xy': cex_xy.copy(),
                    'elec_xy': elec_xy.copy(),
                    'e_prim_eV': e_prim.copy(),
                    'e_cex_eV': e_cex.copy(),
                    'has_particles': has_g_ptcls,
                    'hidden_in_gui': True,
                })
                if len(gif_frame_history) > 100:
                    gif_frame_history[:] = gif_frame_history[::2]
            elif is_active_view:
                try:
                    prim_xy, e_prim, cex_xy, e_cex, elec_xy, e_elec = extract_display_particles(sim, gui_scatter_limit, return_electron_energy=True)
                except Exception:
                    pass

            cur_comp_time = prev_comp_time_s + scenario_timer.get_duration()
            rt_metrics = _collect_runtime_metrics(sim, scenario_iters, scenario_params, last_valid_div, last_valid_div_mid)

            if not is_active_view and state_file and status_dict is None:
                # Non-viewed scenarios only emit lightweight telemetry (<500 B) during live runs
                write_scenario_meta(state_file, {
                    "status": "running",
                    "iter": scenario_iters,
                    "max_iters": max_iters,
                    "parameter_value": parameter_value,
                    "steady_state_reached": False,
                    "computation_time_s": float(cur_comp_time),
                    **rt_metrics,
                    "T_grids": [float(t) for t in t_grids_c],
                })
            else:
                # Subsample particles spatially uniformly for live GUI transfer
                raw_e_elec = locals().get('e_elec', np.empty(0, dtype=np.float32))
                if len(prim_xy) > gui_scatter_limit:
                    p_sel = sample_indices_spatially_uniform(prim_xy[:, 0], gui_scatter_limit)
                    disp_prim_xy, disp_e_prim = prim_xy[p_sel], e_prim[p_sel]
                else:
                    disp_prim_xy, disp_e_prim = prim_xy, e_prim
                if len(cex_xy) > gui_scatter_limit:
                    c_sel = sample_indices_spatially_uniform(cex_xy[:, 0], gui_scatter_limit)
                    disp_cex_xy, disp_e_cex = cex_xy[c_sel], e_cex[c_sel]
                else:
                    disp_cex_xy, disp_e_cex = cex_xy, e_cex
                if len(elec_xy) > gui_scatter_limit:
                    e_sel = sample_indices_spatially_uniform(elec_xy[:, 0], gui_scatter_limit)
                    disp_elec_xy = elec_xy[e_sel]
                    disp_e_elec = raw_e_elec[e_sel] if len(raw_e_elec) == len(elec_xy) else raw_e_elec[:gui_scatter_limit]
                else:
                    disp_elec_xy, disp_e_elec = elec_xy, raw_e_elec

                run_state = {
                    "status": "running",
                    "iter": scenario_iters,
                    "max_iters": max_iters,
                    "parameter_value": parameter_value,
                    "steady_state_reached": False,
                    "computation_time_s": float(cur_comp_time),
                    **rt_metrics,
                    "prim_xy": disp_prim_xy,
                    "e_prim_eV": disp_e_prim,
                    "cex_xy": disp_cex_xy,
                    "e_cex_eV": disp_e_cex,
                    "elec_xy": disp_elec_xy,
                    "e_elec_eV": disp_e_elec,
                    "iter_history": list(iter_hist),
                    "time_history": list(time_hist),
                    "div_history": list(div_hist),
                    "div_mid_history": list(div_mid_hist),
                    "ebs_history": list(ebs_hist),
                    "transparency_history": list(trans_hist),
                    "ion_current_exit_history": list(ion_current_hist),
                    "ion_current_exit_avg_history": list(ion_current_avg_hist),
                    "transmitted_ions_history": list(trans_ions_hist),
                    "active_cells_history": list(active_cells_hist),
                    "low_ppc_cells_history": list(low_ppc_cells_hist),
                    "T_histories": {k: list(v) for k, v in T_hists.items()},
                    "T_grids": [float(t) for t in t_grids_c],
                    "Tmap": sim.Tmap.copy() if getattr(sim, 'Tmap', None) is not None else None,
                    "mask_grids": [m.copy() for m in getattr(sim, 'mask_grids', [])] if getattr(sim, 'mask_grids', None) else [],
                    "isBound": sim.isBound.copy() if getattr(sim, 'isBound', None) is not None else None,
                    "X": sim.X.copy() if getattr(sim, 'X', None) is not None else None,
                    "Y": sim.Y.copy() if getattr(sim, 'Y', None) is not None else None,
                    "x_coords": sim.x_coords.copy() if getattr(sim, 'x_coords', None) is not None else None,
                    "y_coords": sim.y_coords.copy() if getattr(sim, 'y_coords', None) is not None else None,
                    "sim_mode": str(scenario_params.get("sim_mode", "Both")),
                    "energy_history_t": list(getattr(sim, 'energy_history_t', [])),
                    "energy_history_ke_i": list(getattr(sim, 'energy_history_ke_i', [])),
                    "energy_history_ke_e": list(getattr(sim, 'energy_history_ke_e', [])),
                    "energy_history_fe": list(getattr(sim, 'energy_history_fe', [])),
                    "energy_history_tot": list(getattr(sim, 'energy_history_tot', [])),
                    "charge_history_t": list(getattr(sim, 'charge_history_t', [])),
                    "charge_history_q_i": list(getattr(sim, 'charge_history_q_i', [])),
                    "charge_history_q_e": list(getattr(sim, 'charge_history_q_e', [])),
                    "charge_history_q_b": list(getattr(sim, 'charge_history_q_b', [])),
                    "charge_history_q_free": list(getattr(sim, 'charge_history_q_free', [])),
                    "charge_history_q_net": list(getattr(sim, 'charge_history_q_net', [])),
                    "substep_history_iter": list(getattr(sim, 'substep_history_iter', [])),
                    "substep_history_ion": list(getattr(sim, 'substep_history_ion', [])),
                    "substep_history_e": list(getattr(sim, 'substep_history_e', [])),
                    "plume_history_iterations": list(getattr(sim, 'plume_history_iterations', [])),
                    "plume_history_dx": list(getattr(sim, 'plume_history_dx', [])),
                    "plume_dx_history": list(getattr(sim, 'plume_dx_history', [])),
                    "zone_history_dx": {k: list(v) for k, v in getattr(sim, 'zone_history_dx', {}).items()},
                    "zone_configs": getattr(sim, 'zone_configs', None),
                    "Lx": float(getattr(sim, 'Lx', 3.0)),
                    "Ly": float(getattr(sim, 'Ly', 3.0)),
                    "truncate_downstream_plume": bool(scenario_params.get("truncate_downstream_plume", getattr(sim, "truncate_downstream_plume", False))),
                    "nx": int(getattr(sim, 'nx', 0)),
                    "ny": int(getattr(sim, 'ny', 0)),
                    "dx": float(getattr(sim, 'dx', 0.05)),
                    "dy": float(getattr(sim, 'dy', 0.05)),
                    "upstream_gap_mm": float(getattr(sim, 'upstream_gap_mm', 0.0)),
                    "grids": scenario_params.get("grids", []),
                    "current_ppc_map": getattr(sim, 'current_ppc_map', None).copy() if getattr(sim, 'current_ppc_map', None) is not None else None,
                    "accum_ppc_map": getattr(sim, 'accum_ppc_map', None).copy() if getattr(sim, 'accum_ppc_map', None) is not None else None,
                    "current_cex_ppc_map": getattr(sim, 'current_cex_ppc_map', None).copy() if getattr(sim, 'current_cex_ppc_map', None) is not None else None,
                    "accum_cex_ppc_map": getattr(sim, 'accum_cex_ppc_map', None).copy() if getattr(sim, 'accum_cex_ppc_map', None) is not None else None,
                    "cell_vol_2d": getattr(sim, 'cell_vol_2d', None).copy() if getattr(sim, 'cell_vol_2d', None) is not None else None,
                    "n0_plasma": float(getattr(sim, 'n0_plasma', getattr(sim, 'n0', 1e17))),
                    "Te_up": float(getattr(sim, 'Te_up', getattr(sim, 'Te', 3.0))),
                    "ppc_steps_count": int(getattr(sim, 'ppc_steps_count', 0)),
                    "macro_weight": float(getattr(sim, 'macro_weight', 1e8)),
                    "perf_history": list(sim._perf_monitor.history) if getattr(sim, '_perf_monitor', None) and sim._perf_monitor.history else [],
                    "V": sim.V.copy() if hasattr(sim, 'V') and sim.V is not None else None,
                    "damage_map": sim.damage_map.copy() if getattr(sim, 'damage_map', None) is not None else None,
                    "eroded_depth": sim.eroded_depth.copy() if getattr(sim, 'eroded_depth', None) is not None else None,
                    "ion_current_history": list(ion_current_avg_hist if ion_current_avg_hist else ion_current_hist),
                }
                if status_dict is not None and trk_file is None:
                    run_state["tracking_buffer"] = list(tracking_buffer)
                if status_dict is not None:
                    status_dict[scenario_idx] = run_state
                if state_file:
                    write_scenario_state(state_file, run_state)
                    write_scenario_meta(state_file, run_state)

        if not ignore_convergence and scenario_iters >= max_iters:
            max_hit = True
            break

        # Check when particles entered the first grid
        entry_iter = getattr(sim, 'first_grid_entry_iter', first_grid_entry_iter)
        if entry_iter is None and getattr(sim, 'entered_optics', 0.0) > 0:
            entry_iter = scenario_iters
            first_grid_entry_iter = scenario_iters
            sim.first_grid_entry_iter = scenario_iters

        if entry_iter is not None:
            first_grid_entry_iter = entry_iter
            iters_since_entry = scenario_iters - entry_iter
        else:
            iters_since_entry = 0

        # Minimum iterations must be evaluated from when particles entered the first grid
        if not ignore_convergence and iters_since_entry >= min_iters and scenario_iters >= window:
            # Evaluate stationarity every 5 iterations
            if scenario_iters % 5 == 0:
                histories_to_check = []
                if hasattr(sim, 'energy_history_tot') and len(sim.energy_history_tot) >= window:
                    histories_to_check.append(sim.energy_history_tot[-scenario_iters:])
                if hasattr(sim, 'charge_history_q_net') and len(sim.charge_history_q_net) >= window:
                    histories_to_check.append(sim.charge_history_q_net[-scenario_iters:])
                if hasattr(sim, 'potential_history') and len(sim.potential_history) >= window:
                    histories_to_check.append(sim.potential_history[-scenario_iters:])
                if hasattr(sim, 'ion_current_history') and len(sim.ion_current_history) >= window:
                    histories_to_check.append(sim.ion_current_history[-scenario_iters:])
                elif len(ion_current_avg_hist) >= window:
                    histories_to_check.append(ion_current_avg_hist[-scenario_iters:])

                if histories_to_check:
                    all_under = True
                    for h in histories_to_check:
                        _, var = compute_rolling_variation(h, window=window, mode="rel_change")
                        if len(var) == 0 or abs(var[-1]) > thresh:
                            all_under = False
                            break
                    if all_under:
                        steady_reached = True
                        break

    # Extract final particles and metrics
    e_elec = np.empty(0, dtype=np.float32)
    try:
        prim_xy, e_prim, cex_xy, e_cex, elec_xy, e_elec = extract_display_particles(sim, eff_extract_limit, return_electron_energy=True)
    except Exception:
        pass
    has_g_ptcls = (len(prim_xy) > 0) or (len(cex_xy) > 0) or (len(elec_xy) > 0)
    if not gif_frame_history or gif_frame_history[-1].get('iteration') != scenario_iters:
        gif_frame_history.append({
            'iteration': scenario_iters,
            'hist_idx': max(0, len(iter_hist) - 1),
            'prim_xy': prim_xy.copy(),
            'cex_xy': cex_xy.copy(),
            'elec_xy': elec_xy.copy(),
            'e_prim_eV': e_prim.copy(),
            'e_cex_eV': e_cex.copy(),
            'has_particles': has_g_ptcls,
            'hidden_in_gui': True,
        })

    if _is_tracking_particles() and last_tracked_iter != scenario_iters and scenario_iters > 0:
        try:
            ptcl_data = sim.get_particle_kinematics()
            if ptcl_data.size > 0:
                tracking_buffer.append(ptcl_data)
                last_tracked_iter = scenario_iters
        except Exception:
            pass
    if trk_file and len(tracking_buffer) > 0:
        write_scenario_state(trk_file, tracking_buffer)

    comp_time_s = prev_comp_time_s + scenario_timer.get_duration()
    if checkpoint_file:
        _save_sim_checkpoint(
            checkpoint_file,
            sim,
            scenario_iters,
            first_grid_entry_iter,
            last_valid_div,
            last_valid_div_mid,
            comp_time_s,
            {
                "iter_hist": iter_hist,
                "time_hist": time_hist,
                "div_hist": div_hist,
                "div_mid_hist": div_mid_hist,
                "ebs_hist": ebs_hist,
                "trans_hist": trans_hist,
                "ion_current_hist": ion_current_hist,
                "ion_current_avg_hist": ion_current_avg_hist,
                "trans_ions_hist": trans_ions_hist,
                "active_cells_hist": active_cells_hist,
                "low_ppc_cells_hist": low_ppc_cells_hist,
                "T_hists": T_hists,
                "gif_frame_history": gif_frame_history,
                "tracking_buffer": tracking_buffer,
                "last_tracked_iter": last_tracked_iter,
            },
        )
    final_rt = _collect_runtime_metrics(sim, scenario_iters, scenario_params, last_valid_div, last_valid_div_mid)
    t_sim_us = final_rt["t_sim_us"]
    e_tot = final_rt["total_energy_J"]
    q_net = final_rt["total_charge_C"]
    fe = final_rt["field_energy_J"]
    saddle_v = final_rt["min_pot"]
    div = final_rt["div"]
    div_plane2 = final_rt["div_mid"]
    i_exit = final_rt["exit_ion_current_A"]
    trans = final_rt["transparency"]
    p_eff = final_rt["perveance_effective"]
    p_max = final_rt["perveance_max"]
    perv_frac = final_rt["perveance_fraction"]

    t_grids_final_K = [float(t) for t in getattr(sim, 'T_grids', [])]
    if not t_grids_final_K and T_hists:
        t_grids_final_K = [float(T_hists[k][-1]) if T_hists.get(k) else 300.0 for k in sorted(T_hists.keys())]
    t_grids_final_C = [float(t - 273.15) for t in t_grids_final_K]
    grid_temps_dict = {}
    for g_idx, (tk, tc) in enumerate(zip(t_grids_final_K, t_grids_final_C), start=1):
        grid_temps_dict[f"grid_{g_idx}_temp_K"] = tk
        grid_temps_dict[f"grid_{g_idx}_temp_C"] = tc

    res_row = {
        "scenario_idx": scenario_idx,
        "parameter_value": parameter_value,
        "steady_state_reached": bool(steady_reached),
        "max_iters_hit": max_iters if max_hit else None,
        "steady_iterations": int(scenario_iters),
        "computation_time_s": float(comp_time_s),
        "t_sim_us": t_sim_us,
        "saddle_potential_V": saddle_v,
        "divergence_deg": div,
        "divergence_2nd_plane_deg": div_plane2,
        "divergence_plane2_deg": div_plane2,
        "exit_ion_current_A": i_exit,
        "perveance_effective": p_eff,
        "Peffective": p_eff,
        "perveance_max": p_max,
        "Pmax": p_max,
        "perveance_fraction": perv_frac,
        "P_fraction": perv_frac,
        "transparency": trans,
        "total_energy_J": e_tot,
        "total_charge_C": q_net,
        "field_energy_J": fe,
        "T_grids_K": t_grids_final_K,
        "T_grids_C": t_grids_final_C,
        "iter_history": list(iter_hist),
        "time_history": list(time_hist),
        "div_history": list(div_hist),
        "div_mid_history": list(div_mid_hist),
        "ebs_history": list(ebs_hist),
        "transparency_history": list(trans_hist),
        "ion_current_exit_history": list(ion_current_hist),
        "ion_current_exit_avg_history": list(ion_current_avg_hist),
        "transmitted_ions_history": list(trans_ions_hist),
        "active_cells_history": list(active_cells_hist),
        "low_ppc_cells_history": list(low_ppc_cells_hist),
        "T_histories": {k: list(v) for k, v in T_hists.items()},
        "gif_frame_history": list(gif_frame_history),
        **grid_temps_dict,
    }

    done_state = {
        "status": "done",
        "iter": scenario_iters,
        "max_iters": max_iters,
        "parameter_value": parameter_value,
        "steady_state_reached": bool(steady_reached),
        "computation_time_s": float(comp_time_s),
        "t_sim_us": t_sim_us,
        "div": div,
        "div_mid": div_plane2,
        "exit_ion_current_A": i_exit,
        "perveance_effective": p_eff,
        "perveance_max": p_max,
        "perveance_fraction": perv_frac,
        "transparency": trans,
        "prim_xy": prim_xy,
        "e_prim_eV": e_prim,
        "cex_xy": cex_xy,
        "e_cex_eV": e_cex,
        "elec_xy": elec_xy,
        "e_elec_eV": e_elec,
        "iter_history": list(iter_hist),
        "time_history": list(time_hist),
        "div_history": list(div_hist),
        "div_mid_history": list(div_mid_hist),
        "ebs_history": list(ebs_hist),
        "transparency_history": list(trans_hist),
        "ion_current_exit_history": list(ion_current_hist),
        "ion_current_exit_avg_history": list(ion_current_avg_hist),
        "transmitted_ions_history": list(trans_ions_hist),
        "active_cells_history": list(active_cells_hist),
        "low_ppc_cells_history": list(low_ppc_cells_hist),
        "T_histories": {k: list(v) for k, v in T_hists.items()},
        "T_grids": t_grids_final_K,
        "T_grids_K": t_grids_final_K,
        "T_grids_C": t_grids_final_C,
        "Tmap": sim.Tmap.copy() if getattr(sim, 'Tmap', None) is not None else None,
        "mask_grids": [m.copy() for m in getattr(sim, 'mask_grids', [])] if getattr(sim, 'mask_grids', None) else [],
        "isBound": sim.isBound.copy() if getattr(sim, 'isBound', None) is not None else None,
        "X": sim.X.copy() if getattr(sim, 'X', None) is not None else None,
        "Y": sim.Y.copy() if getattr(sim, 'Y', None) is not None else None,
        "x_coords": sim.x_coords.copy() if getattr(sim, 'x_coords', None) is not None else None,
        "y_coords": sim.y_coords.copy() if getattr(sim, 'y_coords', None) is not None else None,
        "sim_mode": str(scenario_params.get("sim_mode", "Both")),
        "energy_history_t": list(getattr(sim, 'energy_history_t', [])),
        "energy_history_ke_i": list(getattr(sim, 'energy_history_ke_i', [])),
        "energy_history_ke_e": list(getattr(sim, 'energy_history_ke_e', [])),
        "energy_history_fe": list(getattr(sim, 'energy_history_fe', [])),
        "energy_history_tot": list(getattr(sim, 'energy_history_tot', [])),
        "charge_history_t": list(getattr(sim, 'charge_history_t', [])),
        "charge_history_q_i": list(getattr(sim, 'charge_history_q_i', [])),
        "charge_history_q_e": list(getattr(sim, 'charge_history_q_e', [])),
        "charge_history_q_b": list(getattr(sim, 'charge_history_q_b', [])),
        "charge_history_q_free": list(getattr(sim, 'charge_history_q_free', [])),
        "charge_history_q_net": list(getattr(sim, 'charge_history_q_net', [])),
        "substep_history_iter": list(getattr(sim, 'substep_history_iter', [])),
        "substep_history_ion": list(getattr(sim, 'substep_history_ion', [])),
        "substep_history_e": list(getattr(sim, 'substep_history_e', [])),
        "plume_history_iterations": list(getattr(sim, 'plume_history_iterations', [])),
        "plume_history_dx": list(getattr(sim, 'plume_history_dx', [])),
        "plume_dx_history": list(getattr(sim, 'plume_dx_history', [])),
        "zone_history_dx": {k: list(v) for k, v in getattr(sim, 'zone_history_dx', {}).items()},
        "zone_configs": getattr(sim, 'zone_configs', None),
        "Lx": float(getattr(sim, 'Lx', 3.0)),
        "Ly": float(getattr(sim, 'Ly', 3.0)),
        "truncate_downstream_plume": bool(scenario_params.get("truncate_downstream_plume", getattr(sim, "truncate_downstream_plume", False))),
        "nx": int(getattr(sim, 'nx', 0)),
        "ny": int(getattr(sim, 'ny', 0)),
        "dx": float(getattr(sim, 'dx', 0.05)),
        "dy": float(getattr(sim, 'dy', 0.05)),
        "upstream_gap_mm": float(getattr(sim, 'upstream_gap_mm', 0.0)),
        "grids": scenario_params.get("grids", []),
        "current_ppc_map": getattr(sim, 'current_ppc_map', None).copy() if getattr(sim, 'current_ppc_map', None) is not None else None,
        "accum_ppc_map": getattr(sim, 'accum_ppc_map', None).copy() if getattr(sim, 'accum_ppc_map', None) is not None else None,
        "current_cex_ppc_map": getattr(sim, 'current_cex_ppc_map', None).copy() if getattr(sim, 'current_cex_ppc_map', None) is not None else None,
        "accum_cex_ppc_map": getattr(sim, 'accum_cex_ppc_map', None).copy() if getattr(sim, 'accum_cex_ppc_map', None) is not None else None,
        "cell_vol_2d": getattr(sim, 'cell_vol_2d', None).copy() if getattr(sim, 'cell_vol_2d', None) is not None else None,
        "n0_plasma": float(getattr(sim, 'n0_plasma', getattr(sim, 'n0', 1e17))),
        "Te_up": float(getattr(sim, 'Te_up', getattr(sim, 'Te', 3.0))),
        "ppc_steps_count": int(getattr(sim, 'ppc_steps_count', 0)),
        "macro_weight": float(getattr(sim, 'macro_weight', 1e8)),
        "perf_history": list(sim._perf_monitor.history) if getattr(sim, '_perf_monitor', None) and sim._perf_monitor.history else [],
        "V": sim.V.copy() if hasattr(sim, 'V') and sim.V is not None else None,
        "damage_map": sim.damage_map.copy() if getattr(sim, 'damage_map', None) is not None else None,
        "eroded_depth": sim.eroded_depth.copy() if getattr(sim, 'eroded_depth', None) is not None else None,
        "ion_current_history": list(ion_current_avg_hist if ion_current_avg_hist else ion_current_hist),
        "gif_frame_history": list(gif_frame_history),
        "result_row": res_row,
    }
    if status_dict is not None and trk_file is None:
        done_state["tracking_buffer"] = list(tracking_buffer)

    if status_dict is not None:
        status_dict[scenario_idx] = done_state
    if state_file:
        write_scenario_state(state_file, done_state)
        write_scenario_meta(state_file, done_state)

    return res_row
