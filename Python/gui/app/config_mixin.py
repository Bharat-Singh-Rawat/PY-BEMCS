"""
Configuration synchronization, Debye length calculations, and domain sizing mixin.
"""
import os
import copy
import numpy as np
from PyQt5.QtWidgets import QMessageBox, QFileDialog

from ..config_io import (
    _config_path,
    load_json_config,
    save_json_config,
    load_cross_sections_from_config
)
from ..bootstrap import _safe_start_dir
from ..dialogs import GridMaterialDialog
from .figure_layout import rebuild_groove_axes
from physics_engine import compute_debye_upstream_gap


class ConfigMixin:
    """Mixin managing configuration loading, defaults, and parameter synchronization."""

    def _apply_defaults(self):
        """Populate the UI with safe hardcoded defaults when no config.json is present."""
        self.beam_mass_amu  = 131.293   # Xenon
        self.beam_charge_state = 1
        self.enable_see = True
        self.enable_cex = True
        if hasattr(self, "action_proc_see"):
            self.action_proc_see.blockSignals(True)
            self.action_proc_see.setChecked(True)
            self.action_proc_see.blockSignals(False)
        if hasattr(self, "action_proc_cex"):
            self.action_proc_cex.blockSignals(True)
            self.action_proc_cex.setChecked(True)
            self.action_proc_cex.blockSignals(False)
        if hasattr(self, "sim") and self.sim is not None:
            self.sim.enable_see = True
            self.sim.enable_cex = True

        self.mat_name  = "Molybdenum"
        self.mat_props = GridMaterialDialog.PRESETS["Molybdenum"].copy()
        if hasattr(self, 'lbl_material'):
            self.lbl_material.setText(f"Grid Material: {self.mat_name}")

        self.adv_params = {
            "V_plasma_offset":  20.0,
            "m_e_ratio":      1000.0,
            "entire_bulk_plasma": False,  # default: presheath mode
            "enforce_efield_mesh_limit": True,
            "max_efield_jump": 0.10,
            "dx_over_debye": 0.8,
            r"\deltax/debye_length": 0.8,
            "dt_ns": 0.50,
            "dt": 5e-10,
            "adaptive_remesh_enabled": True,
            "adaptive_remesh_settings": {
                "enabled": True,
                "interval_iterations": 150,
            },
        }

        self.inputs["n0_plasma"].setValue(1e17)
        self.inputs["Te_up"].setValue(3.0)
        self.inputs["Ti"].setValue(0.5)
        self.inputs["Tn"].setValue(300.0)
        self.inputs["n0"].setValue(1e18)
        self.inputs["Accel"].setValue(1.0)
        self.inputs["Thresh"].setValue(1e6)
        self.inputs["target_ppc"].setValue(40.0)
        self.inputs["inj_time_µs"].setValue(0.0)

        _default_screen_r = 0.80
        _auto_gap = round(0.75 * _default_screen_r, 3)
        self._last_auto_gap = _auto_gap
        self.inputs["upstream_gap_mm"].setValue(_auto_gap)

        _default_pitch = getattr(self, "pitch_mm", 3.0)
        _auto_hdist = round(0.5 * (_default_screen_r + _default_pitch), 3)
        self._last_auto_hole_boundary_dist = _auto_hdist
        if "hole_boundary_dist_mm" in self.inputs:
            self.inputs["hole_boundary_dist_mm"].setValue(_auto_hdist)

        if hasattr(self, 'chk_boltzmann_plume'):
            self.chk_boltzmann_plume.setChecked(False)
        self.chk_neut_match_ion.setChecked(False)
        self.inputs["neut_rate"].setValue(30.0)
        self.inputs["neut_rate"].setEnabled(True)
        self.inputs["Te"].setValue(2.0)
        self.inputs["neut_r"].setValue(1.5)

        self.chk_rf.setChecked(False)
        self.spin_rf_freq.setValue(13.56)
        self.spin_rf_amp.setValue(0.0)

        if hasattr(self, 'combo_coords'):
            self.combo_coords.setCurrentIndex(0)
        self.combo_geometry.setCurrentText("half_hole")
        self.combo_geometry.setEnabled(True)

        if "inj_y_length_mm" in self.inputs:
            self.inputs["inj_y_length_mm"].setValue(0.80)
            self._last_auto_inj_y_length = 0.80

        self._loading_config = True
        try:
            self.clear_grid_ui()
            self.add_grid_ui(1100.0, 0.38, 0.64, 0.80, 0.0)   # Screen grid
            self.add_grid_ui(-200.0, 0.38, 0.64, 0.70, 0.0)   # Accel grid
            self.add_grid_ui(  0.0,  0.38, 2.00, 0.75, 0.0)   # Deccel grid
        finally:
            self._loading_config = False
        self._grid_count_modified_since_build = False

        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        self.adv_params["Lx"] = auto_Lx
        self.adv_params["Ly"] = auto_Ly
        self._user_overrode_Lx = False
        self._user_overrode_Ly = False

        x_exit = _auto_gap + (0.38 + 0.64) + (0.38 + 0.64) + 0.38
        auto_neut_dist = round(0.9 * max(0.0, auto_Lx - x_exit), 3)
        self._last_auto_neut_x = auto_neut_dist
        if hasattr(self, 'chk_neut_mid_plume'):
            self.chk_neut_mid_plume.setChecked(False)
        self.inputs["neut_x"].setEnabled(True)
        self.inputs["neut_x"].setValue(auto_neut_dist)

        self.lbl_status.setText("Status: No config.json found — using default values.")

    def compute_grid_domain_size(self):
        """Compute default Lx and Ly directly from grid geometry and simulation settings."""
        if hasattr(self, 'grid_widgets') and self.grid_widgets:
            grids = [{
                "t": gw["t"].value(),
                "gap": gw["gap"].value(),
                "r": gw["r"].value()
            } for gw in self.grid_widgets]
        elif hasattr(self, 'config') and self.config and "grids" in self.config:
            grids = self.config["grids"]
        else:
            grids = []

        if grids:
            total_grid_thickness = sum(float(g["t"]) + float(g["gap"]) for g in grids)
            screen_r = float(grids[0]["r"])
        else:
            total_grid_thickness = 0.0
            screen_r = 0.80

        upstream_gap = 0.0
        if hasattr(self, 'inputs') and "upstream_gap_mm" in self.inputs:
            upstream_gap = self.inputs["upstream_gap_mm"].value()
        if upstream_gap <= 0.0:
            bulk = self.adv_params.get("entire_bulk_plasma", False) if hasattr(self, 'adv_params') else False
            if bulk and hasattr(self, 'inputs') and "n0_plasma" in self.inputs and "Te_up" in self.inputs:
                upstream_gap = compute_debye_upstream_gap(
                    self.inputs["n0_plasma"].value(),
                    self.inputs["Te_up"].value()
                )
            else:
                upstream_gap = 0.75 * screen_r

        auto_Lx = round(upstream_gap + total_grid_thickness, 3)

        geom = "half_hole"
        if hasattr(self, 'combo_geometry'):
            geom = self.combo_geometry.currentText()
        elif hasattr(self, 'config') and self.config and "simulation" in self.config:
            geom = self.config["simulation"].get("geometry", "half_hole")

        pitch = getattr(self, "pitch_mm", 3.0)

        hdist = 0.0
        if hasattr(self, 'inputs') and "hole_boundary_dist_mm" in self.inputs:
            hdist = self.inputs["hole_boundary_dist_mm"].value()
        if hdist <= 0.0:
            hdist = 0.5 * (screen_r + pitch)

        if geom == "two_holes":
            auto_Ly = 4.0 * hdist
        elif geom == "one_hole":
            auto_Ly = 2.0 * hdist
        else:  # half_hole
            auto_Ly = hdist

        auto_Ly = round(auto_Ly, 3)
        return auto_Lx, auto_Ly

    def _on_hole_boundary_dist_changed(self, val):
        """Update domain size and advanced parameters when Hole-Boundary distance is adjusted."""
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if not getattr(self, '_user_overrode_Ly', False):
            self.adv_params["Ly"] = auto_Ly

    def _on_geometry_changed(self, idx):
        """Update domain size and validate injection parameters when geometry mode is changed."""
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if not getattr(self, '_user_overrode_Ly', False):
            self.adv_params["Ly"] = auto_Ly
        if "inj_y_length_mm" in self.inputs:
            cur_val = float(self.inputs["inj_y_length_mm"].value())
            if cur_val > 0.0:
                self._on_inj_y_length_changed(cur_val)

    def _on_coordinate_system_changed(self, idx):
        """Handle coordinate system switch between Cartesian and Axisymmetric."""
        if hasattr(self, 'combo_coords') and hasattr(self, 'combo_geometry'):
            is_axisym = "axisymmetric" in self.combo_coords.currentText().lower()
            if is_axisym:
                self.combo_geometry.setCurrentText("half_hole")
                self.combo_geometry.setEnabled(False)
            else:
                self.combo_geometry.setEnabled(True)
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if not getattr(self, '_user_overrode_Ly', False):
            self.adv_params["Ly"] = auto_Ly

    def reset_hole_boundary_dist(self):
        """Reset Hole-Boundary distance to default 0.5 * (screen_r + pitch)."""
        screen_r = 0.80
        if hasattr(self, 'grid_widgets') and self.grid_widgets:
            screen_r = self.grid_widgets[0]["r"].value()
        elif hasattr(self, 'config') and self.config and "grids" in self.config and self.config["grids"]:
            screen_r = float(self.config["grids"][0].get("r", 0.80))
        pitch = getattr(self, "pitch_mm", 3.0)
        auto_hdist = round(0.5 * (screen_r + pitch), 3)
        self._last_auto_hole_boundary_dist = auto_hdist
        if "hole_boundary_dist_mm" in self.inputs:
            self.inputs["hole_boundary_dist_mm"].blockSignals(True)
            self.inputs["hole_boundary_dist_mm"].setValue(auto_hdist)
            self.inputs["hole_boundary_dist_mm"].blockSignals(False)
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if not getattr(self, '_user_overrode_Ly', False):
            self.adv_params["Ly"] = auto_Ly

    def _update_hole_boundary_dist(self):
        """Auto-update the Hole-Boundary spinbox when screen grid radius or pitch changes, if not user overridden."""
        if not hasattr(self, '_last_auto_hole_boundary_dist') or "hole_boundary_dist_mm" not in self.inputs:
            return
        current = round(self.inputs["hole_boundary_dist_mm"].value(), 3)
        if abs(current - self._last_auto_hole_boundary_dist) > 0.001:
            return  # user manually edited it
        screen_r = self.grid_widgets[0]["r"].value() if self.grid_widgets else 0.80
        pitch = getattr(self, "pitch_mm", 3.0)
        new_hdist = round(0.5 * (screen_r + pitch), 3)
        self._last_auto_hole_boundary_dist = new_hdist
        self.inputs["hole_boundary_dist_mm"].blockSignals(True)
        self.inputs["hole_boundary_dist_mm"].setValue(new_hdist)
        self.inputs["hole_boundary_dist_mm"].blockSignals(False)
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if not getattr(self, '_user_overrode_Ly', False):
            self.adv_params["Ly"] = auto_Ly

    def reset_inj_y_length(self):
        """Reset injection y-length to default (screen grid aperture radius)."""
        screen_r = 0.80
        if hasattr(self, 'grid_widgets') and self.grid_widgets:
            screen_r = self.grid_widgets[0]["r"].value()
        elif hasattr(self, 'config') and self.config and "grids" in self.config and self.config["grids"]:
            screen_r = float(self.config["grids"][0].get("r", 0.80))
        self._last_auto_inj_y_length = screen_r
        if "inj_y_length_mm" in self.inputs:
            self.inputs["inj_y_length_mm"].blockSignals(True)
            self.inputs["inj_y_length_mm"].setValue(screen_r)
            self.inputs["inj_y_length_mm"].blockSignals(False)

    def _on_inj_y_length_changed(self, val):
        """Validate and clamp injection y-length if user sets it above domain boundary.
        For one_hole geometry, injection is evaluated from the hole center (yc = Ly/2),
        so the maximum span to either boundary is Ly/2 (covering the full [0, Ly] domain).
        For half_hole, it is evaluated from y=0 to Ly.
        """
        if val <= 0.0:
            return
        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        Ly_curr = float(self.adv_params.get("Ly", auto_Ly))
        geom = self.combo_geometry.currentText() if hasattr(self, 'combo_geometry') else "half_hole"
        max_allowed = (Ly_curr / 2.0) if geom == "one_hole" else Ly_curr
        if val > max_allowed:
            if "inj_y_length_mm" in self.inputs:
                self.inputs["inj_y_length_mm"].blockSignals(True)
                self.inputs["inj_y_length_mm"].setValue(max_allowed)
                self.inputs["inj_y_length_mm"].blockSignals(False)
            warn_msg = (
                f"Injection Y-Length clamped to Ly/2 ({max_allowed:.3g} mm) for one-hole geometry "
                f"(evaluated from hole center Ly/2, covering full domain [0, Ly])."
                if geom == "one_hole" else
                f"Injection Y-Length clamped to domain height Ly ({max_allowed:.3g} mm)."
            )
            print(f"[Warning] {warn_msg}")
            if hasattr(self, 'lbl_status'):
                self.lbl_status.setText(f"Status: {warn_msg}")

    def _update_inj_y_length(self):
        """Auto-update injection y-length when screen grid radius changes, if not user overridden."""
        if not hasattr(self, '_last_auto_inj_y_length') or "inj_y_length_mm" not in self.inputs:
            return
        current = round(self.inputs["inj_y_length_mm"].value(), 3)
        if abs(current - self._last_auto_inj_y_length) > 0.001:
            return  # user manually edited it
        screen_r = self.grid_widgets[0]["r"].value() if self.grid_widgets else 0.80
        self._last_auto_inj_y_length = round(screen_r, 3)
        self.inputs["inj_y_length_mm"].blockSignals(True)
        self.inputs["inj_y_length_mm"].setValue(screen_r)
        self.inputs["inj_y_length_mm"].blockSignals(False)

    def _get_current_x_exit_and_Lx(self):
        """Return (x_exit_mm, Lx_mm) from built simulator or current UI inputs."""
        if (
            hasattr(self, 'sim')
            and hasattr(self.sim, 'grid_x_ends')
            and self.sim.grid_x_ends
            and hasattr(self.sim, 'Lx')
            and self.sim.Lx > 0
        ):
            return float(self.sim.grid_x_ends[-1]), float(self.sim.Lx)

        upstream = self.inputs["upstream_gap_mm"].value() if hasattr(self, 'inputs') and "upstream_gap_mm" in self.inputs else 0.0
        grids = getattr(self, 'grid_widgets', [])
        if grids:
            x_exit = upstream + sum(gw["t"].value() + gw["gap"].value() for gw in grids[:-1]) + grids[-1]["t"].value()
        else:
            x_exit = 0.0
        auto_Lx, _ = self.compute_grid_domain_size() if hasattr(self, 'compute_grid_domain_size') else (20.0, 3.0)
        Lx = float(getattr(self, 'adv_params', {}).get('Lx', auto_Lx))
        return float(x_exit), float(Lx)

    def _on_neut_mid_plume_toggled(self, state):
        """Enable/disable manual neutralizer distance and snap to mid-plume when checked."""
        is_mid = bool(state)
        if hasattr(self, 'inputs') and "neut_x" in self.inputs:
            self.inputs["neut_x"].setEnabled(not is_mid)
            if is_mid:
                x_exit, Lx = self._get_current_x_exit_and_Lx()
                mid_dist = round(max(0.0, 0.5 * (Lx - x_exit)), 3)
                self._last_auto_neut_x = mid_dist
                self.inputs["neut_x"].blockSignals(True)
                self.inputs["neut_x"].setValue(mid_dist)
                self.inputs["neut_x"].blockSignals(False)

    def _on_neut_match_toggled(self, state):
        """Enable or disable manual neutralizer injection rate when matched to ion rate."""
        is_matched = bool(state)
        is_boltz = bool(getattr(self, 'chk_boltzmann_plume', None) and self.chk_boltzmann_plume.isChecked())
        self.inputs["neut_rate"].setEnabled((not is_matched) and (not is_boltz))

    def _on_boltzmann_plume_toggled(self, state):
        """Enable/disable kinetic neutralizer controls when Boltzmann plume mode is active."""
        is_boltz = bool(state)
        kinetic_enabled = not is_boltz
        if hasattr(self, 'chk_neut_match_ion'):
            self.chk_neut_match_ion.setEnabled(kinetic_enabled)
        if hasattr(self, 'chk_neut_mid_plume'):
            self.chk_neut_mid_plume.setEnabled(kinetic_enabled)
        if hasattr(self, 'inputs'):
            if "neut_rate" in self.inputs:
                is_matched = bool(getattr(self, 'chk_neut_match_ion', None) and self.chk_neut_match_ion.isChecked())
                self.inputs["neut_rate"].setEnabled(kinetic_enabled and (not is_matched))
            if "neut_x" in self.inputs:
                is_mid = bool(getattr(self, 'chk_neut_mid_plume', None) and self.chk_neut_mid_plume.isChecked())
                self.inputs["neut_x"].setEnabled(kinetic_enabled and (not is_mid))
            if "neut_r" in self.inputs:
                self.inputs["neut_r"].setEnabled(kinetic_enabled)

    def _validate_neut_x(self):
        """Warn and clamp neutralizer distance from last grid exit to [0, Lx - x_exit]."""
        if hasattr(self, 'sim') and hasattr(self.sim, 'Lx') and self.sim.Lx > 0:
            x_exit = float(self.sim.grid_x_ends[-1]) if getattr(self.sim, 'grid_x_ends', None) else 0.0
            max_dist = max(0.0, float(self.sim.Lx) - x_exit)
            val = self.inputs["neut_x"].value()
            if val > max_dist or val < 0.0:
                if getattr(self, 'isVisible', lambda: False)():
                    QMessageBox.warning(
                        self,
                        "Neutralizer Warning",
                        f"Neutralizer distance from last grid exit (Δx = {val:.3f} mm) is outside [0, {max_dist:.3f} mm].\n\n"
                        f"Setting distance to {max_dist:.3f} mm (x = Lx)."
                    )
                self.inputs["neut_x"].blockSignals(True)
                self.inputs["neut_x"].setValue(round(max_dist, 3))
                self.inputs["neut_x"].blockSignals(False)
                self._last_auto_neut_x = -999.0

    def _update_debye_gap(self):
        """Auto-update the Upstream Gap spinbox when n0 or Te_up change."""
        if getattr(self, '_suppress_auto_upstream_gap', False):
            return
        if not hasattr(self, '_last_auto_gap'):
            return
        current = round(self.inputs["upstream_gap_mm"].value(), 3)
        if abs(current - self._last_auto_gap) > 0.001:
            return

        settings = getattr(self, 'upstream_gap_settings', None)
        if settings and settings.get("method") == "custom":
            return

        if settings and settings.get("method") == "ratio":
            ratio = float(settings.get("ratio", 0.75))
            base = settings.get("ratio_base", "screen_r")
            if base == "screen_r":
                screen_r = self.grid_widgets[0]["r"].value() if self.grid_widgets else 0.80
                new_gap = round(ratio * screen_r, 3)
            else:
                n0    = self.inputs["n0_plasma"].value()
                Te_up = self.inputs["Te_up"].value()
                if n0 <= 0 or Te_up <= 0:
                    return
                debye_mm = (8.854e-12 * Te_up / (1.6e-19 * n0 * 0.61))**0.5 * 1e3
                raw_gap = ratio * debye_mm
                if raw_gap > 4.0:
                    print(f"[Warning] Debye-evaluated upstream gap ({raw_gap:.3f} mm) exceeds 4 mm limit. Clamped to 4.0 mm.")
                    new_gap = 4.0
                else:
                    new_gap = raw_gap
                new_gap = round(new_gap, 3)
            self._last_auto_gap = new_gap
            self.inputs["upstream_gap_mm"].blockSignals(True)
            self.inputs["upstream_gap_mm"].setValue(new_gap)
            self.inputs["upstream_gap_mm"].blockSignals(False)
            return

        bulk = self.adv_params.get("entire_bulk_plasma", False) if hasattr(self, 'adv_params') else False
        if bulk:
            n0    = self.inputs["n0_plasma"].value()
            Te_up = self.inputs["Te_up"].value()
            if n0 <= 0 or Te_up <= 0:
                return
            new_gap = round(compute_debye_upstream_gap(n0, Te_up), 3)
        else:
            if self.grid_widgets:
                screen_r = self.grid_widgets[0]["r"].value()
            else:
                screen_r = 0.80
            new_gap = round(0.75 * screen_r, 3)
        self._last_auto_gap = new_gap
        self.inputs["upstream_gap_mm"].blockSignals(True)
        self.inputs["upstream_gap_mm"].setValue(new_gap)
        self.inputs["upstream_gap_mm"].blockSignals(False)

    def apply_config(self, config, config_name=None):
        if config_name:
            self.current_config_name = config_name
        self.update_config_title()

        self.config = config
        discharge_chamber = config.get("discharge_chamber", {})
        self.pitch_mm = discharge_chamber["pitch_mm"]

        beam = config.get("beam_species", {})
        self.beam_mass_amu = beam["mass_amu"]
        self.beam_charge_state = beam["charge_state"]

        mat_cfg = config.get("grid_material", {})
        preset = mat_cfg.get("preset", "Custom")
        if preset in GridMaterialDialog.PRESETS and GridMaterialDialog.PRESETS[preset] is not None:
            self.mat_name = preset
            self.mat_props = GridMaterialDialog.PRESETS[preset].copy()
        else:
            self.mat_name = "Custom"
            self.mat_props = {
                "k": mat_cfg["k"],
                "rho": mat_cfg["rho"],
                "cp": mat_cfg["cp"],
                "emissivity": mat_cfg["emissivity"],
                "alpha": mat_cfg["alpha"],
                "E_mod": mat_cfg["E_mod"],
                "Y_coeff": mat_cfg["Y_coeff"],
                "E_th": mat_cfg["E_th"],
            }

        adv = config.get("advanced_settings", {})
        val_dx_debye = adv.get(r"\deltax/debye_length", adv.get("dx_over_debye", adv.get("deltax_debye_length", 0.8)))
        val_dt_ns = adv.get("dt_ns", adv.get("dt", 5e-10) * 1e9 if "dt" in adv else 0.50)
        remesh_cfg = adv.get("adaptive_remesh_settings", {})
        self.adv_params = {
            "V_plasma_offset": adv.get("V_plasma_offset", 20.0),
            "m_e_ratio": adv.get("m_e_ratio", 1000.0),
            "entire_bulk_plasma": bool(adv.get("entire_bulk_plasma", False)),
            "use_json_mesh_zones": bool(adv.get("use_json_mesh_zones", False)),
            "enforce_efield_mesh_limit": bool(adv.get("enforce_efield_mesh_limit", True)),
            "max_efield_jump": float(adv.get("max_efield_jump", 0.10)),
            "dx_over_debye": float(val_dx_debye),
            r"\deltax/debye_length": float(val_dx_debye),
            "dt_ns": float(val_dt_ns),
            "dt": float(val_dt_ns) * 1e-9,
            "adaptive_remesh_enabled": bool(remesh_cfg.get("enabled", adv.get("adaptive_remesh_enabled", True))),
            "adaptive_remesh_settings": {
                "enabled": bool(remesh_cfg.get("enabled", adv.get("adaptive_remesh_enabled", True))),
                "interval_iterations": int(remesh_cfg.get("interval_iterations", adv.get("remesh_interval_iterations", 150))),
            },
        }

        self.mesh_zones = config.get("mesh_zones", {
            "presheath_factor": 1.0,
            "optics_factor": 1.0,
            "plume_factor": 4.0
        })

        sim = config.get("simulation", {})
        self.enable_see = bool(sim.get("enable_see", True))
        self.enable_cex = bool(sim.get("enable_cex", True))
        if hasattr(self, "action_proc_see"):
            self.action_proc_see.blockSignals(True)
            self.action_proc_see.setChecked(self.enable_see)
            self.action_proc_see.blockSignals(False)
        if hasattr(self, "action_proc_cex"):
            self.action_proc_cex.blockSignals(True)
            self.action_proc_cex.setChecked(self.enable_cex)
            self.action_proc_cex.blockSignals(False)
        if hasattr(self, "sim") and self.sim is not None:
            self.sim.enable_see = self.enable_see
            self.sim.enable_cex = self.enable_cex
        self.inputs["n0_plasma"].blockSignals(True)
        self.inputs["Te_up"].blockSignals(True)
        self.inputs["n0_plasma"].setValue(sim["n0_plasma"])
        self.inputs["Te_up"].setValue(sim["Te_up"])
        self.inputs["n0_plasma"].blockSignals(False)
        self.inputs["Te_up"].blockSignals(False)

        self.inputs["Ti"].setValue(sim["Ti"])
        self.inputs["Tn"].setValue(sim["Tn"])
        self.inputs["n0"].setValue(sim["n0"])
        self.inputs["Accel"].setValue(sim["Accel"])
        self.inputs["Thresh"].setValue(sim["Thresh"])
        self.inputs["target_ppc"].setValue(float(sim.get("target_ppc", 40.0)))
        if "inj_y_length_mm" in self.inputs:
            inj_y = sim.get("inj_y_length_mm", sim.get("inj_y_length", None))
            grids_for_inj = config.get("grids", [])
            if inj_y is not None and float(inj_y) > 0:
                self.inputs["inj_y_length_mm"].setValue(float(inj_y))
                self._last_auto_inj_y_length = float(inj_y)
            else:
                screen_r = float(grids_for_inj[0]["r"]) if grids_for_inj else (
                    self.grid_widgets[0]["r"].value() if self.grid_widgets else 0.80
                )
                self.inputs["inj_y_length_mm"].setValue(screen_r)
                self._last_auto_inj_y_length = screen_r

        mode = sim["sim_mode"]
        idx = self.combo_mode.findText(mode)
        if idx >= 0:
            self.combo_mode.setCurrentIndex(idx)

        geom = sim.get("geometry", "half_hole")
        idx_geom = self.combo_geometry.findText(geom)
        if idx_geom >= 0:
            self.combo_geometry.setCurrentIndex(idx_geom)

        coord_sys = sim.get("coordinate_system", "cartesian")
        if hasattr(self, 'combo_coords'):
            if "axisymmetric" in coord_sys.lower():
                self.combo_coords.setCurrentIndex(1)
                self.combo_geometry.setCurrentText("half_hole")
                self.combo_geometry.setEnabled(False)
            else:
                self.combo_coords.setCurrentIndex(0)
                self.combo_geometry.setEnabled(True)

        if "div_plane_x" in sim and sim["div_plane_x"] is not None:
            self.div_plane_x = float(sim["div_plane_x"])
            if hasattr(self, 'sim'):
                self.sim.div_plane_x = self.div_plane_x
        elif "div_plane_x" in adv and adv["div_plane_x"] is not None:
            self.div_plane_x = float(adv["div_plane_x"])
            if hasattr(self, 'sim'):
                self.sim.div_plane_x = self.div_plane_x
        else:
            self.div_plane_x = None
            if hasattr(self, 'sim'):
                self.sim.div_plane_x = None

        div_method_val = sim.get("div_method", adv.get("div_method", None))
        if div_method_val and hasattr(self, 'set_divergence_method'):
            self.set_divergence_method(str(div_method_val))

        ebs_xaxis_unit_val = sim.get("ebs_xaxis_unit", adv.get("ebs_xaxis_unit", None))
        if ebs_xaxis_unit_val and hasattr(self, 'set_xaxis_unit'):
            self.set_xaxis_unit(str(ebs_xaxis_unit_val), target='ebs')

        div_xaxis_unit_val = sim.get("div_xaxis_unit", adv.get("div_xaxis_unit", None))
        if div_xaxis_unit_val and hasattr(self, 'set_xaxis_unit'):
            self.set_xaxis_unit(str(div_xaxis_unit_val), target='div')
        elif not ebs_xaxis_unit_val:
            xaxis_unit_val = sim.get("xaxis_unit", adv.get("xaxis_unit", None))
            if xaxis_unit_val and hasattr(self, 'set_xaxis_unit'):
                self.set_xaxis_unit(str(xaxis_unit_val), target='both')

        grids_cfg = config.get("grids", [])
        if self.adv_params["entire_bulk_plasma"]:
            _gap_val = round(compute_debye_upstream_gap(sim["n0_plasma"], sim["Te_up"]), 3)
        else:
            _screen_r = grids_cfg[0]["r"] if grids_cfg else 0.80
            _gap_val = round(0.75 * _screen_r, 3)
        self._last_auto_gap = _gap_val
        self.inputs["upstream_gap_mm"].setValue(_gap_val)

        rf = config.get("rf_co_extraction", {})
        self.chk_rf.setChecked(rf["rf_enable"])
        self.spin_rf_freq.setValue(rf["rf_freq"])
        self.spin_rf_amp.setValue(rf["rf_amp"])

        neut = config.get("neutralizer", {})
        boltz_plume = bool(neut.get("boltzmann_plume", False))
        if hasattr(self, 'chk_boltzmann_plume'):
            self.chk_boltzmann_plume.blockSignals(True)
            self.chk_boltzmann_plume.setChecked(boltz_plume)
            self.chk_boltzmann_plume.blockSignals(False)
        neut_matched = bool(neut.get("neut_match_ion", False))
        self.chk_neut_match_ion.setChecked(neut_matched)
        self.inputs["neut_rate"].setValue(neut.get("neut_rate", 30.0))
        self.inputs["neut_rate"].setEnabled((not neut_matched) and (not boltz_plume))
        self.inputs["Te"].setValue(neut.get("Te", 2.0))
        self.inputs["neut_r"].setValue(neut.get("neut_r", adv.get("neut_r", 1.5)))
        if hasattr(self, '_on_boltzmann_plume_toggled'):
            self._on_boltzmann_plume_toggled(boltz_plume)

        had_sweep = getattr(self, "sweep_config", None) is not None or getattr(self, "sweep_mode_armed", False)
        self._loading_config = True
        try:
            self.clear_grid_ui()
            grids = config.get("grids", [])
            if len(grids) == 0:
                self._apply_defaults()
                return

            for g in grids:
                self.add_grid_ui(g["V"], g["t"], g["gap"], g["r"], g["cham"])
        finally:
            self._loading_config = False

        rf_idx = rf["rf_grid_idx"]
        if 0 <= rf_idx < self.combo_rf_grid.count():
            self.combo_rf_grid.setCurrentIndex(rf_idx)

        self.cs_store = load_cross_sections_from_config(config)
        self.pitch_mm = config.get("discharge_chamber", {}).get("pitch_mm", 3.0)

        # Handle hole_boundary_dist_mm:
        _screen_r = grids[0]["r"] if grids else 0.80
        if "hole_boundary_dist_mm" in sim:
            _hdist_val = float(sim["hole_boundary_dist_mm"])
        else:
            _hdist_val = round(0.5 * (_screen_r + self.pitch_mm), 3)
        self._last_auto_hole_boundary_dist = _hdist_val
        if "hole_boundary_dist_mm" in self.inputs:
            self.inputs["hole_boundary_dist_mm"].setValue(_hdist_val)

        if "inj_y_length_mm" in self.inputs:
            inj_y = sim.get("inj_y_length_mm", sim.get("inj_y_length", None))
            target_inj_y = float(inj_y) if (inj_y is not None and float(inj_y) > 0) else float(_screen_r)
            self.inputs["inj_y_length_mm"].setValue(target_inj_y)
            self._last_auto_inj_y_length = target_inj_y

        auto_Lx, auto_Ly = self.compute_grid_domain_size()
        if "Lx" in adv:
            self.adv_params["Lx"] = adv["Lx"]
            self._user_overrode_Lx = True
        else:
            self.adv_params["Lx"] = auto_Lx
            self._user_overrode_Lx = False

        if "Ly" in adv:
            self.adv_params["Ly"] = adv["Ly"]
            self._user_overrode_Ly = True
        else:
            self.adv_params["Ly"] = auto_Ly
            self._user_overrode_Ly = False

        # Neutralizer axial distance from last grid exit:
        neut_mid = bool(neut.get("neut_mid_plume", False))
        if hasattr(self, 'chk_neut_mid_plume'):
            self.chk_neut_mid_plume.blockSignals(True)
            self.chk_neut_mid_plume.setChecked(neut_mid)
            self.chk_neut_mid_plume.blockSignals(False)
        self.inputs["neut_x"].setEnabled((not neut_mid) and (not boltz_plume))

        if grids:
            upstream = self.inputs["upstream_gap_mm"].value()
            x_exit = upstream + sum(g["t"] + g["gap"] for g in grids[:-1]) + grids[-1]["t"]
        else:
            x_exit = 0.0
        plume_len = max(0.0, self.adv_params.get("Lx", auto_Lx) - x_exit)

        if neut_mid:
            mid_dist = round(0.5 * plume_len, 3)
            self.inputs["neut_x"].setValue(mid_dist)
            self._last_auto_neut_x = mid_dist
        elif "neut_dist_from_exit" in neut:
            val_dist = max(0.0, float(neut["neut_dist_from_exit"]))
            self.inputs["neut_x"].setValue(val_dist)
            self._last_auto_neut_x = -999.0
        elif "neut_x" in neut or "neut_x" in adv:
            val_neut_x = float(neut.get("neut_x", adv.get("neut_x")))
            val_dist = round(max(0.0, val_neut_x - x_exit), 3)
            self.inputs["neut_x"].setValue(val_dist)
            self._last_auto_neut_x = -999.0
        else:
            auto_dist = round(0.9 * plume_len, 3) if grids else round(max(0.0, auto_Lx - 0.5), 3)
            self.inputs["neut_x"].setValue(auto_dist)
            self._last_auto_neut_x = auto_dist

        cfg_name = getattr(self, "current_config_name", "config.json")
        self.lbl_status.setText(f"Loaded {cfg_name} | {len(grids)} grids")
        self.lbl_temp.setText("Grid Temps: " + " | ".join([f"G{i+1}: ready" for i in range(len(grids))]))
        if hasattr(self, 'lbl_material'):
            self.lbl_material.setText(f"Grid Material: {self.mat_name}")

        self._grid_count_modified_since_build = False
        if hasattr(self, "fig") and hasattr(self, "_main_grid"):
            rebuild_groove_axes(self, len(getattr(self, "grid_widgets", [])))
            if hasattr(self, "canvas"):
                self.canvas.draw_idle()
        if had_sweep:
            self._sweep_domain_built = False
            if hasattr(self, "_scenario_domain_cache") and isinstance(self._scenario_domain_cache, dict):
                self._scenario_domain_cache.clear()
            self._current_rendered_scenario_grid_idx = None
            if hasattr(self, "on_grid_count_changed"):
                self.on_grid_count_changed()

    def reload_config(self):
        cfg_path = getattr(self, "current_config_path", None) or _config_path()
        cfg_name = getattr(self, "current_config_name", "config.json")
        cfg = load_json_config(cfg_path)
        if cfg is None:
            QMessageBox.warning(self, "No Config Found",
                                f"{cfg_name} not found. Using current defaults.")
            return
        try:
            self.apply_config(cfg, config_name=cfg_name)
            QMessageBox.information(self, "Config Reloaded",
                                    f"{cfg_name} was reloaded successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Config Error", f"Failed to reload config:\n{e}")

    def get_current_config_dict(self):
        """
        Assemble the full JSON configuration dictionary reflecting the current
        application state and GUI inputs.
        """
        if hasattr(self, 'config') and isinstance(self.config, dict):
            cfg = copy.deepcopy(self.config)
        else:
            cfg = {}

        # 1. Beam species
        cfg["beam_species"] = {
            "mass_amu": float(getattr(self, "beam_mass_amu", 131.293)),
            "charge_state": int(getattr(self, "beam_charge_state", 1))
        }

        # 2. Grid material
        mat_name = getattr(self, "mat_name", "Molybdenum")
        mat_props = getattr(self, "mat_props", {})
        if mat_name in GridMaterialDialog.PRESETS and mat_name != "Custom":
            cfg["grid_material"] = {
                "preset": mat_name
            }
        else:
            cfg["grid_material"] = {
                "preset": "Custom",
                "k": float(mat_props.get("k", 138.0)),
                "rho": float(mat_props.get("rho", 10280.0)),
                "cp": float(mat_props.get("cp", 250.0)),
                "emissivity": float(mat_props.get("emissivity", 0.80)),
                "alpha": float(mat_props.get("alpha", 4.8e-6)),
                "E_mod": float(mat_props.get("E_mod", 329e9)),
                "Y_coeff": float(mat_props.get("Y_coeff", 1.05e-4)),
                "E_th": float(mat_props.get("E_th", 30.0))
            }

        # 3. Advanced settings
        adv_cfg = cfg.get("advanced_settings", {})
        adv_params = getattr(self, "adv_params", {})
        adv_cfg["V_plasma_offset"] = float(adv_params.get("V_plasma_offset", 20.0))
        adv_cfg["m_e_ratio"] = float(adv_params.get("m_e_ratio", 1000.0))

        if "entire_bulk_plasma" in adv_params:
            adv_cfg["entire_bulk_plasma"] = bool(adv_params["entire_bulk_plasma"])
        if "use_json_mesh_zones" in adv_params:
            adv_cfg["use_json_mesh_zones"] = bool(adv_params["use_json_mesh_zones"])
        if "enforce_efield_mesh_limit" in adv_params:
            adv_cfg["enforce_efield_mesh_limit"] = bool(adv_params["enforce_efield_mesh_limit"])
        if "max_efield_jump" in adv_params:
            adv_cfg["max_efield_jump"] = float(adv_params["max_efield_jump"])
        if "dx_over_debye" in adv_params:
            adv_cfg["dx_over_debye"] = float(adv_params["dx_over_debye"])
        if "dt_ns" in adv_params:
            adv_cfg["dt_ns"] = float(adv_params["dt_ns"])
        if "adaptive_remesh_settings" in adv_params:
            adv_cfg["adaptive_remesh_settings"] = dict(adv_params["adaptive_remesh_settings"])
        elif "adaptive_remesh_enabled" in adv_params:
            adv_cfg["adaptive_remesh_enabled"] = bool(adv_params["adaptive_remesh_enabled"])

        if getattr(self, "_user_overrode_Lx", False) or "Lx" in adv_cfg:
            adv_cfg["Lx"] = float(adv_params.get("Lx", 20.0))
        if getattr(self, "_user_overrode_Ly", False) or "Ly" in adv_cfg:
            adv_cfg["Ly"] = float(adv_params.get("Ly", 3.0))

        cfg["advanced_settings"] = adv_cfg

        # 4. Mesh zones
        cfg["mesh_zones"] = getattr(self, "mesh_zones", {
            "presheath_factor": 1.0,
            "optics_factor": 2.0,
            "plume_factor": 4.0
        })

        # 5. Simulation
        sim_cfg = cfg.get("simulation", {})
        inputs = getattr(self, "inputs", {})
        sim_cfg["n0_plasma"] = float(inputs["n0_plasma"].value()) if "n0_plasma" in inputs else float(sim_cfg.get("n0_plasma", 1e17))
        sim_cfg["Te_up"] = float(inputs["Te_up"].value()) if "Te_up" in inputs else float(sim_cfg.get("Te_up", 3.0))
        sim_cfg["Ti"] = float(inputs["Ti"].value()) if "Ti" in inputs else float(sim_cfg.get("Ti", 0.5))
        sim_cfg["Tn"] = float(inputs["Tn"].value()) if "Tn" in inputs else float(sim_cfg.get("Tn", 300.0))
        sim_cfg["n0"] = float(inputs["n0"].value()) if "n0" in inputs else float(sim_cfg.get("n0", 1e18))
        sim_cfg["Accel"] = float(inputs["Accel"].value()) if "Accel" in inputs else float(sim_cfg.get("Accel", 1.0))
        sim_cfg["Thresh"] = float(inputs["Thresh"].value()) if "Thresh" in inputs else float(sim_cfg.get("Thresh", 1e6))
        sim_cfg["sim_mode"] = str(self.combo_mode.currentText()) if hasattr(self, "combo_mode") else str(sim_cfg.get("sim_mode", "Thermal"))
        sim_cfg["geometry"] = str(self.combo_geometry.currentText()) if hasattr(self, "combo_geometry") else str(sim_cfg.get("geometry", "half_hole"))
        if hasattr(self, "combo_coords"):
            sim_cfg["coordinate_system"] = "axisymmetric" if "axisymmetric" in self.combo_coords.currentText().lower() else "cartesian"
        else:
            sim_cfg["coordinate_system"] = str(sim_cfg.get("coordinate_system", "cartesian"))
        if "hole_boundary_dist_mm" in inputs and inputs["hole_boundary_dist_mm"].value() > 0:
            sim_cfg["hole_boundary_dist_mm"] = float(inputs["hole_boundary_dist_mm"].value())
        if "inj_y_length_mm" in inputs and inputs["inj_y_length_mm"].value() > 0:
            sim_cfg["inj_y_length_mm"] = float(inputs["inj_y_length_mm"].value())
        if "target_ppc" in inputs:
            sim_cfg["target_ppc"] = float(inputs["target_ppc"].value())
        if "inj_time_µs" in inputs and inputs["inj_time_µs"].value() > 0:
            sim_cfg["inj_time_µs"] = float(inputs["inj_time_µs"].value())
        if getattr(self, "div_plane_x", None) is not None:
            sim_cfg["div_plane_x"] = float(self.div_plane_x)
        if getattr(self, "div_method", None) is not None:
            sim_cfg["div_method"] = str(self.div_method)
        if getattr(self, "ebs_xaxis_unit", None) is not None:
            sim_cfg["ebs_xaxis_unit"] = str(self.ebs_xaxis_unit)
        if getattr(self, "div_xaxis_unit", None) is not None:
            sim_cfg["div_xaxis_unit"] = str(self.div_xaxis_unit)
        if getattr(self, "xaxis_unit", None) is not None:
            sim_cfg["xaxis_unit"] = str(self.xaxis_unit)
        sim_cfg["enable_see"] = bool(getattr(self, "enable_see", True))
        sim_cfg["enable_cex"] = bool(getattr(self, "enable_cex", True))

        cfg["simulation"] = sim_cfg

        # 6. RF co-extraction
        cfg["rf_co_extraction"] = {
            "rf_enable": bool(self.chk_rf.isChecked()) if hasattr(self, "chk_rf") else False,
            "rf_grid_idx": int(self.combo_rf_grid.currentIndex()) if hasattr(self, "combo_rf_grid") else 0,
            "rf_freq": float(self.spin_rf_freq.value()) if hasattr(self, "spin_rf_freq") else 13.56,
            "rf_amp": float(self.spin_rf_amp.value()) if hasattr(self, "spin_rf_amp") else 0.0
        }

        # 7. Neutralizer
        neut_rate_val = inputs["neut_rate"].value() if "neut_rate" in inputs else 30.0
        neut_rate_num = int(neut_rate_val) if neut_rate_val == int(neut_rate_val) else float(neut_rate_val)
        x_exit, _ = self._get_current_x_exit_and_Lx() if hasattr(self, '_get_current_x_exit_and_Lx') else (0.0, 20.0)
        neut_dist_val = float(inputs["neut_x"].value()) if "neut_x" in inputs else 0.0
        cfg["neutralizer"] = {
            "boltzmann_plume": bool(self.chk_boltzmann_plume.isChecked()) if hasattr(self, "chk_boltzmann_plume") else False,
            "neut_rate": neut_rate_num,
            "neut_match_ion": bool(self.chk_neut_match_ion.isChecked()) if hasattr(self, "chk_neut_match_ion") else False,
            "neut_mid_plume": bool(self.chk_neut_mid_plume.isChecked()) if hasattr(self, "chk_neut_mid_plume") else False,
            "Te": float(inputs["Te"].value()) if "Te" in inputs else 2.0,
            "neut_dist_from_exit": neut_dist_val,
            "neut_x": round(x_exit + neut_dist_val, 3),
            "neut_r": float(inputs["neut_r"].value()) if "neut_r" in inputs else 1.5
        }

        # 8. Grids
        grids_data = []
        if hasattr(self, "grid_widgets"):
            for gw in self.grid_widgets:
                grids_data.append({
                    "V": float(gw["V"].value()),
                    "t": float(gw["t"].value()),
                    "gap": float(gw["gap"].value()),
                    "r": float(gw["r"].value()),
                    "cham": float(gw["cham"].value()),
                })
        cfg["grids"] = grids_data

        # 9. Additional sections preserved or defaulted
        if "cross_sections" not in cfg:
            cfg["cross_sections"] = {
                "cx_file": "",
                "see_file": "",
                "custom_file": "",
                "spline_smoothing": 0.0
            }

        if "terminal_output" not in cfg:
            cfg["terminal_output"] = {
                "grid_temperatures": True,
                "beam_divergence": True,
                "saddle_point_potential": True,
                "mean_particle_energy": True,
                "iteration_time": True
            }

        if "discharge_chamber" not in cfg:
            cfg["discharge_chamber"] = {
                "radius_m": 0.02,
                "length_m": 0.10,
                "n_cusp": 4,
                "pitch_mm": float(getattr(self, "pitch_mm", 3.0))
            }
        else:
            cfg["discharge_chamber"]["pitch_mm"] = float(getattr(self, "pitch_mm", cfg["discharge_chamber"].get("pitch_mm", 3.0)))

        if "grid_transparency" not in cfg:
            cfg["grid_transparency"] = {
                "beta_i": 0.7,
                "beta_g": 0.5
            }

        if "power_and_flow" not in cfg:
            cfg["power_and_flow"] = {
                "B": 0.05,
                "massflow_in": 2.18e-7,
                "Pw": 45.0,
                "Te_0": 3.0
            }

        return cfg

    def save_config(self):
        """Save the current configuration to the active .json file after confirmation."""
        reply = QMessageBox.question(
            self,
            "Save Configuration",
            "Are you sure you want to save this configuration?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        if reply != QMessageBox.Yes:
            return

        target_path = getattr(self, "current_config_path", None)
        if not target_path:
            target_path = _config_path()

        try:
            cfg_dict = self.get_current_config_dict()
            save_json_config(cfg_dict, target_path)
            self.config = cfg_dict
            self.current_config_path = target_path
            self.current_config_name = os.path.basename(target_path)
            self.update_config_title()
            if hasattr(self, 'lbl_status'):
                self.lbl_status.setText(f"Configuration saved to {self.current_config_name}")
            QMessageBox.information(
                self,
                "Configuration Saved",
                f"Configuration successfully saved to:\n{target_path}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save configuration:\n{e}")

    def save_as_config(self):
        """Save the current configuration to a user-selected .json file."""
        start_dir = (
            os.path.dirname(self.current_config_path)
            if getattr(self, "current_config_path", None) and os.path.dirname(self.current_config_path)
            else os.path.dirname(_config_path())
        )
        suggested_name = getattr(self, "current_config_name", "config.json")
        default_save_path = os.path.join(start_dir, suggested_name)

        file_name, _ = QFileDialog.getSaveFileName(
            self,
            "Save Configuration As",
            default_save_path,
            "JSON Files (*.json);;All Files (*)"
        )
        if not file_name:
            return

        if not file_name.lower().endswith(".json"):
            file_name += ".json"

        try:
            cfg_dict = self.get_current_config_dict()
            save_json_config(cfg_dict, file_name)
            self.config = cfg_dict
            self.current_config_path = file_name
            self.current_config_name = os.path.basename(file_name)
            self.update_config_title()
            if hasattr(self, 'lbl_status'):
                self.lbl_status.setText(f"Configuration saved to {self.current_config_name}")
            QMessageBox.information(
                self,
                "Configuration Saved",
                f"Configuration successfully saved to:\n{file_name}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save configuration:\n{e}")

    def apply_advanced_settings_to_sim(self):
        self.sim.Lx = self.adv_params["Lx"]
        self.sim.Ly = self.adv_params["Ly"]
        self.sim.nx = int(self.sim.Lx / self.sim.dx) + 1
        self.sim.ny = int(self.sim.Ly / self.sim.dy) + 1

        self.sim.m_ion = self.beam_mass_amu * 1.6605e-27
        self.sim.m_XE = self.sim.m_ion
        self.sim.Z_ion = self.beam_charge_state
        self.sim.q_ion = self.beam_charge_state * self.sim.q
        self.sim.m_e = self.sim.m_ion / self.adv_params["m_e_ratio"]
        if "dt" in self.adv_params and self.adv_params["dt"] > 0:
            self.sim.dt = float(self.adv_params["dt"])

        remesh_cfg = self.adv_params.get("adaptive_remesh_settings", {})
        self.sim.adaptive_remesh_enabled = bool(remesh_cfg.get("enabled", self.adv_params.get("adaptive_remesh_enabled", True)))
        self.sim.remesh_interval_iterations = int(remesh_cfg.get("interval_iterations", self.adv_params.get("remesh_interval_iterations", 150)))
        self.sim.adaptive_remesh_settings = dict(remesh_cfg)

        self.sim.set_material(props=self.mat_props)
        self.sim.enable_see = bool(getattr(self, "enable_see", True))
        self.sim.enable_cex = bool(getattr(self, "enable_cex", True))

        self.sim.user_cs = {}
        for label, ds in self.cs_store.items():
            if ds.get("spline") is not None:
                self.sim.user_cs[label] = ds

        self.sim.x_pts = np.linspace(0, self.sim.Lx, self.sim.nx)
        self.sim.y_pts = np.linspace(0, self.sim.Ly, self.sim.ny)
        self.sim.X, self.sim.Y = np.meshgrid(self.sim.x_pts, self.sim.y_pts)

    def get_params(self):
        params = {k: v.value() for k, v in self.inputs.items()}
        params.update(self.adv_params)
        params["sim_mode"] = self.combo_mode.currentText()
        params["geometry"] = self.combo_geometry.currentText()
        if hasattr(self, "combo_coords"):
            params["coordinate_system"] = "axisymmetric" if "axisymmetric" in self.combo_coords.currentText().lower() else "cartesian"
        else:
            params["coordinate_system"] = "cartesian"
        params["rf_enable"] = self.chk_rf.isChecked()
        params["rf_grid_idx"] = self.combo_rf_grid.currentIndex()
        params["rf_freq"] = self.spin_rf_freq.value()
        params["rf_amp"] = self.spin_rf_amp.value()
        params["boltzmann_plume"] = bool(getattr(self, "chk_boltzmann_plume", None) and self.chk_boltzmann_plume.isChecked())
        params["neut_match_ion"] = self.chk_neut_match_ion.isChecked()
        params["neut_mid_plume"] = bool(getattr(self, "chk_neut_mid_plume", None) and self.chk_neut_mid_plume.isChecked())
        x_exit_cur, Lx_cur = self._get_current_x_exit_and_Lx() if hasattr(self, '_get_current_x_exit_and_Lx') else (0.0, 20.0)
        if params["neut_mid_plume"]:
            params["neut_x"] = 0.5 * (x_exit_cur + Lx_cur)
        elif 'neut_x' in self.inputs:
            params["neut_x"] = x_exit_cur + float(self.inputs["neut_x"].value())
        params["pitch_mm"] = getattr(self, "pitch_mm", 0.0)

        grids = []
        for gw in self.grid_widgets:
            grids.append({
                "V": gw["V"].value(),
                "t": gw["t"].value(),
                "gap": gw["gap"].value(),
                "r": gw["r"].value(),
                "cham": gw["cham"].value(),
            })
        params["grids"] = grids
        params["truncate_downstream_plume"] = bool(
            getattr(self, 'truncate_downstream_plume', getattr(getattr(self, 'sim', None), 'truncate_downstream_plume', False))
        )

        inj_time_µs = self.inputs.get("inj_time_µs", None)
        if inj_time_µs is not None:
            params["inj_time"] = inj_time_µs.value() * 1e-6
        else:
            params["inj_time"] = 0.0

        params['macro_weight'] = self.sim.macro_weight
        params['use_json_mesh_zones'] = self.adv_params.get('use_json_mesh_zones', False)
        params['mesh_zones'] = getattr(self, 'mesh_zones', {
            "presheath_factor": 1.0,
            "optics_factor": 1.0,
            "plume_factor": 4.0
        })
        params['div_percentile'] = getattr(self, 'div_percentile', 95.0)
        params['div_method'] = getattr(self, 'div_method', '95%')
        params['ebs_xaxis_unit'] = getattr(self, 'ebs_xaxis_unit', 'iterations')
        params['div_xaxis_unit'] = getattr(self, 'div_xaxis_unit', 'iterations')
        params['xaxis_unit'] = getattr(self, 'xaxis_unit', 'iterations')
        params['div_plane_x'] = getattr(self, 'div_plane_x', None)
        params['user_overrode_Lx'] = bool(getattr(self, '_user_overrode_Lx', False))
        _last_neut = getattr(self, '_last_auto_neut_x', None)
        if 'neut_x' in self.inputs:
            _cur_neut = round(float(self.inputs['neut_x'].value()), 3)
            params['user_overrode_neut_x'] = (
                _last_neut is not None and (_last_neut < 0 or abs(_cur_neut - _last_neut) > 0.001)
            )
        else:
            params['user_overrode_neut_x'] = False
        params['twiss_n_sigma'] = getattr(self, 'twiss_n_sigma', 1.0)
        params['iedf_visible'] = bool(getattr(self, 'iedf_window', None) and self.iedf_window.isVisible())
        params['record_frames'] = bool(getattr(self, 'chk_record', None) and self.chk_record.isChecked())
        params['scatter_limit'] = getattr(self, 'scatter_limit', getattr(getattr(self, '_sim_worker', None), '_scatter_limit', 2000))
        up_settings = getattr(self, 'upstream_gap_settings', None)
        params['upstream_gap_settings'] = copy.deepcopy(up_settings) if isinstance(up_settings, dict) else None
        if getattr(self, 'mat_props', None):
            params['mat_props'] = copy.deepcopy(self.mat_props)
        if getattr(self, 'mat_name', None):
            params['mat_name'] = str(self.mat_name)
        if getattr(self, 'beam_mass_amu', None) is not None:
            params['beam_mass_amu'] = float(self.beam_mass_amu)
        if getattr(self, 'beam_charge_state', None) is not None:
            params['beam_charge_state'] = int(self.beam_charge_state)
        params['enable_see'] = bool(getattr(self, 'enable_see', True))
        params['enable_cex'] = bool(getattr(self, 'enable_cex', True))
        return params
