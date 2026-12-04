"""
Canvas rendering, snapshot processing, and live plot update mixin.
"""
import time
import math
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PyQt5.QtCore import QTimer
from .figure_layout import rebuild_groove_axes


class RenderingMixin:
    """Mixin managing canvas plotting, static domain rendering, and live snapshot consumption."""

    def draw_static_domain(self, redraw=True, preserve_history=False):
        self.tempmesh = None
        self.dmg_mesh = None

        self.ax_live.clear()
        self.ax_live.set_title("Ion Beam Extraction & Particle Tracking", fontsize=10)
        self.ax_live.set_xlabel("Axial Position [mm]")
        self.ax_live.set_ylabel("Radial Position [mm]")
        self.contour_live = self.ax_live.contourf(self.sim.X, self.sim.Y, self.sim.V, 20, cmap="viridis", alpha=0.4, zorder=0)

        gy, gx = np.where(self.sim.isBound)
        x_pts = getattr(self.sim, 'x_coords', getattr(self.sim, 'xpts', None))
        y_pts = getattr(self.sim, 'y_coords', getattr(self.sim, 'ypts', None))
        if x_pts is not None and y_pts is not None:
            self.scat_bound = self.ax_live.scatter(x_pts[gx], y_pts[gy], s=4, c="k", alpha=0.8, zorder=2)
        else:
            self.scat_bound = self.ax_live.scatter(gx * self.sim.dx, gy * self.sim.dy, s=4, c="k", alpha=0.8, zorder=2)

        max_v = max(gw['V'].value() for gw in self.grid_widgets) if self.grid_widgets else 1000.0
        self.scat_prim = self.ax_live.scatter([], [], c=[], s=2, cmap='turbo', vmin=0, vmax=max_v+300, alpha=0.8, zorder=3, animated=True)
        self.scat_cex = self.ax_live.scatter([], [], c=[], s=3, cmap='turbo', vmin=0, vmax=max_v+300, alpha=1.0, zorder=4, animated=True)
        self.scat_elec = self.ax_live.scatter([], [], s=1, c='#00FF00', alpha=0.8, zorder=5, animated=True)
        self._bg_live = None
        if not hasattr(self, '_resize_cid'):
            self._resize_cid = self.canvas.mpl_connect('resize_event', lambda ev: setattr(self, '_bg_live', None))

        if hasattr(self, 'cax_live') and self.cax_live in self.fig.axes:
            self.cax_live.set_axes_locator(None)
            self.fig.delaxes(self.cax_live)
        divider = make_axes_locatable(self.ax_live)
        self.cax_live = divider.append_axes("right", size="2.5%", pad=0.08)
        self.cax_live.tick_params(labelsize=7, pad=2)

        self.cbar_energy = self.fig.colorbar(self.scat_prim, cax=self.cax_live)
        self.cbar_energy.ax.set_title("[eV]", fontsize=8, pad=3)

        self.ax_live.set_xlim(0, self.sim.Lx)
        self.ax_live.set_ylim(0, self.sim.Ly)
        self.ax_live.set_title("Beam Extraction & Tracking")
        self._update_div_plane_line()

        if self.sim.Tmap is not None and len(self.sim.mask_grids) > 0:
            grid_mask = np.zeros_like(self.sim.isBound, dtype=bool)
            for mg in self.sim.mask_grids:
                if mg.shape == grid_mask.shape:
                    grid_mask |= mg
            TdisplayC = np.where(grid_mask, self.sim.Tmap - 273.15, np.nan)

            self.ax_temp.clear()
            self.ax_temp.set_title("Grid Temp Map (°C)", fontsize=9, pad=3)
            self.ax_temp.set_ylabel("r [mm]", fontsize=8, labelpad=2)
            self.ax_temp.tick_params(axis="y", labelsize=7, pad=2)
            self.ax_temp.set_facecolor("black")

            finite_vals = TdisplayC[np.isfinite(TdisplayC)]
            if finite_vals.size > 0:
                vmin = float(np.min(finite_vals))
                vmax = float(np.max(finite_vals))
                vmin_plot = float(math.floor(vmin))
                vmax_plot = max(vmin_plot + 5.0, float(math.ceil(vmax)))
            else:
                vmin_plot, vmax_plot = 20.0, 35.0

            self.tempmesh = self.ax_temp.pcolormesh(
                self.sim.X, self.sim.Y, TdisplayC,
                cmap="inferno", shading="nearest"
            )
            self.tempmesh.set_clim(vmin_plot, vmax_plot)

            if hasattr(self, 'cax_temp') and self.cax_temp in self.fig.axes:
                self.cax_temp.set_axes_locator(None)
                self.fig.delaxes(self.cax_temp)
            dividert = make_axes_locatable(self.ax_temp)
            self.cax_temp = dividert.append_axes("right", size="5%", pad=0.1)
            self.cbar_temp = self.fig.colorbar(self.tempmesh, cax=self.cax_temp)
            self.cbar_temp.set_label("Temperature (°C)")
            self.cbar_temp.formatter.set_useOffset(False)
            self.cbar_temp.formatter.set_scientific(False)
            self.cbar_temp.update_ticks()
            self.ax_temp.set_xlim(0, self.sim.Lx)
            self.ax_temp.set_ylim(0, self.sim.Ly)

        if self.ppc_window and self.ppc_window.isVisible():
            self.ppc_window.update_plot(self.sim)
        if getattr(self, 'density_window', None) and self.density_window.isVisible():
            self.density_window.update_plot(self.sim)
        if self.phys_window and self.phys_window.isVisible():
            self.phys_window.update_plot(self.sim)
        if self.charge_window and self.charge_window.isVisible():
            self.charge_window.update_plot(self.sim)
        if self.perf_window and self.perf_window.isVisible():
            self.perf_window.update_plot(self.sim)
        if getattr(self, 'field_window', None) and self.field_window.isVisible():
            self.field_window.update_plot(self.sim)
        if getattr(self, 'mesh_window', None) and self.mesh_window.isVisible():
            self.mesh_window.update_plot(self.sim, params=self.get_params())
        if getattr(self, 'substep_window', None) and self.substep_window.isVisible():
            self.substep_window.update_plot(self.sim)
        if getattr(self, 'steady_state_window', None) and self.steady_state_window.isVisible():
            self.steady_state_window.update_plot(self.sim, self)

        if not preserve_history:
            self.iter_history = []
            self.ebs_history = []
            self.div_history = []
            self.div_mid_history = []
            self.line_ebs.set_data([], [])
            self.line_div.set_data([], [])
            if hasattr(self, 'line_div_mid'):
                self.line_div_mid.set_data([], [])

            dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
            is_ebs_us = getattr(self, 'ebs_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds'
            init_ebs_x_max = max(0.05, 100 * dt_us) if is_ebs_us else 100

            is_div_us = getattr(self, 'div_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds'
            init_div_x_max = max(0.05, 100 * dt_us) if is_div_us else 100

            v_init_saddle = getattr(self.sim, 'saddle_point_potential', getattr(self.sim, 'min_pot', None))
            if v_init_saddle is not None:
                pad = max(20.0, abs(v_init_saddle) * 0.1)
                self.ax_ebs.set_xlim(0, init_ebs_x_max)
                self.ax_ebs.set_ylim(v_init_saddle - pad, v_init_saddle + pad)
            else:
                self.ax_ebs.set_xlim(0, init_ebs_x_max)
                self.ax_ebs.set_ylim(-100, 100)
            self.ax_div.set_xlim(0, init_div_x_max)
            self.ax_div.set_ylim(0, 45)
            self._update_div_plot_visibility()

            n_grids = len(getattr(self.sim, 'mask_grids', [])) or len(getattr(self, 'grid_widgets', [])) or 1
            if len(getattr(self, 'ax_grooves', [])) != n_grids and hasattr(self, '_main_grid'):
                rebuild_groove_axes(self, n_grids)
            title_fs = 8.5 if n_grids > 2 else 10
            ly_lim = max(1.0, float(getattr(self.sim, 'Ly', 1.0)))
            for i, (ax_g, line_g) in enumerate(zip(getattr(self, 'ax_grooves', []), getattr(self, 'line_grooves', []))):
                line_g.set_data([], [])
                ax_g.set_xlim(0, ly_lim)
                ax_g.set_ylim(1.0, 0.0)
                ax_g.set_title(f"Grid {i + 1} Erosion Profile — Ready", fontsize=title_fs, pad=3)

        self.ax_dmg.clear()
        self.ax_dmg.set_title("Sputter Damage Map", fontsize=10)
        self.ax_dmg.set_xlabel("Axial Position [mm]", fontsize=8)
        self.ax_dmg.set_ylabel("Radial Position [mm]", fontsize=8)
        gy, gx = np.where(self.sim.isBound)
        x_pts = getattr(self.sim, 'x_coords', getattr(self.sim, 'xpts', None))
        y_pts = getattr(self.sim, 'y_coords', getattr(self.sim, 'ypts', None))
        if x_pts is not None and y_pts is not None:
            self.scat_dmg_bound = self.ax_dmg.scatter(x_pts[gx], y_pts[gy], s=2, c="grey", alpha=0.5)
        else:
            self.scat_dmg_bound = self.ax_dmg.scatter(gx * self.sim.dx, gy * self.sim.dy, s=2, c="grey", alpha=0.5)
        self.ax_dmg.set_xlim(0, self.sim.Lx)
        self.ax_dmg.set_ylim(0, self.sim.Ly)

        self._reposition_div_menu_btn()
        self._reposition_xaxis_menu_btns()
        self._reposition_div_scrollbar()
        self._reposition_ebs_scrollbar()
        if redraw:
            self.canvas.draw_idle()

    def _on_step_result(self, snap):
        """Process a single simulation step result on the GUI thread."""
        expected_run_id = getattr(self, '_sim_run_id', 0)
        if snap.get('run_id', expected_run_id) != expected_run_id:
            # Discard stale snapshot emitted from a previous simulation run / prior to build_domain
            return

        if self._gui_busy:
            self._pending_snap = snap
            return

        if self._pending_snap is not None and snap is not self._pending_snap:
            snap = self._pending_snap
        self._pending_snap = None
        self._gui_busy = True

        _t0 = time.perf_counter()
        try:
            self._process_snap(snap)
        finally:
            self._last_gui_ms = (time.perf_counter() - _t0) * 1000.0
            self._gui_busy = False

            if self._pending_snap is not None:
                # If simulation stopped, ensure the very last pending frame is displayed after a brief yield
                if not getattr(self, 'sim_isRunning', False):
                    if self._pending_snap.get('run_id', expected_run_id) == expected_run_id:
                        QTimer.singleShot(25, lambda: self._on_step_result(self._pending_snap))
                self._pending_snap = None

    def _process_snap(self, snap):
        """Inner body of _on_step_result."""
        params           = snap['params']
        remeshed         = snap['remeshed']
        min_pot          = snap['min_pot']
        current_div      = snap['current_div']
        current_div_mid  = snap.get('current_div_mid', np.nan)
        T_grids          = snap['T_grids']
        trans_last_frame = snap['trans_last_frame']
        transparency     = snap['transparency']

        inj_time    = params.get("inj_time", 0.0)
        inj_limited = inj_time > 0.0

        if inj_limited and (not snap['injection_enabled']) and (not snap['has_active_particles']):
            self._sim_worker.pause()
            self._pause_simulation_timer()
            self.sim_isRunning = False
            self.btn_toggle.setText("2. START BEAM")
            self.update_sim_status_badge("STOPPED")
            self.lbl_status.setText("Status: Injection completed and all particles removed. Simulation stopped.")
            self.update_simulation_timer()
            return

        t_sim = snap['iteration'] * snap['dt']

        self.lblTime.setText(f"t_sim: {t_sim * 1e6:.2f} us")
        self.lblTransparency.setText(
            f"Transparency tot: {transparency:.3f}\n"
            f"Transparency frame: {trans_last_frame:.3f}\n"
            f"Exit vx mean: {snap['exit_vx_mean']: .2e} m/s\n"
            f"Exit |v| mean: {snap['exit_v_mean']: .2e} m/s\n"
            f"Exit E mean: {snap['exit_energy_mean_eV']: .1f} eV\n"
            f"Exit count step: {snap['exit_count_step']}\n"
            f"Exit I_ion step: {snap['exit_ion_current_step'] * 1e3:.3f} mA"
        )
        pm = snap['perf_monitor']
        if pm and pm.history:
            last_diag = pm.history[-1]
            self.lblPerfPtcls.setText(f"Ptcls (i/e):  {last_diag.num_ions:,} / {last_diag.num_electrons:,}")
            self.lblPerfStep.setText(f"Step / RAM:   {last_diag.wall_time_ms:.0f} ms / {last_diag.memory_rss_mb:.0f} MB")
        else:
            self.lblPerfPtcls.setText(f"Ptcls (i/e):  {snap['num_p']:,} / {snap['num_e']:,}")
            self.lblPerfStep.setText("Step / RAM:   —")

        if remeshed:
            self.lbl_status.setText("Domain Remeshed (Adaptive Plume / Thermal / Erosion)!")
            self.draw_static_domain(redraw=False, preserve_history=True)
            if getattr(self, 'mesh_window', None) is not None and self.mesh_window.isVisible():
                self.mesh_window.update_plot(self.sim, params=params)
            if getattr(self, 'plume_mesh_window', None) is not None and self.plume_mesh_window.isVisible():
                self.plume_mesh_window.update_plot(self.sim)

        if self.scat_prim is not None and self.scat_cex is not None:
            hide_live_ptcls = getattr(self, 'scatter_limit', 2000) is None
            live_prim_xy = np.empty((0, 2)) if hide_live_ptcls else snap['prim_xy']
            live_cex_xy  = np.empty((0, 2)) if hide_live_ptcls else snap['cex_xy']
            live_elec_xy = np.empty((0, 2)) if hide_live_ptcls else snap['elec_xy']
            e_prim_eV = np.empty(0) if hide_live_ptcls else snap['e_prim_eV']
            e_cex_eV  = np.empty(0) if hide_live_ptcls else snap['e_cex_eV']

            self.scat_prim.set_offsets(live_prim_xy)
            self.scat_cex.set_offsets(live_cex_xy)
            self.scat_elec.set_offsets(live_elec_xy)
            self._last_prim_xy = live_prim_xy
            self._last_cex_xy = live_cex_xy
            self._last_elec_xy = live_elec_xy
            self._last_e_prim_eV = e_prim_eV
            self._last_e_cex_eV = e_cex_eV
            self._last_e_elec_eV = np.empty(0) if hide_live_ptcls else snap.get('e_elec_eV', np.empty(0))

            energy_min = float('inf')
            energy_max = float('-inf')

            if len(e_prim_eV) > 0:
                self.scat_prim.set_array(e_prim_eV)
                energy_min = min(energy_min, float(np.min(e_prim_eV)))
                energy_max = max(energy_max, float(np.max(e_prim_eV)))
            else:
                self.scat_prim.set_array(np.empty(0))

            if len(e_cex_eV) > 0:
                self.scat_cex.set_array(e_cex_eV)
                energy_min = min(energy_min, float(np.min(e_cex_eV)))
                energy_max = max(energy_max, float(np.max(e_cex_eV)))
            else:
                self.scat_cex.set_array(np.empty(0))

            if energy_min != float('inf'):
                if energy_max <= energy_min:
                    energy_max = energy_min + 1.0
                self.scat_prim.set_clim(energy_min, energy_max)
                self.scat_cex.set_clim(energy_min, energy_max)

            if self.iedf_window and self.iedf_window.isVisible():
                max_v = max([g["V"].value() for g in self.grid_widgets]) if self.grid_widgets else 1000.0
                self.iedf_window.update_histogram(
                    snap['p_vx'], snap['p_vy'], snap['p_isCEX'],
                    snap['e_x'],  snap['e_vx'], snap['e_vy'],
                    snap['m_ion'], snap['m_e'], snap['q'], max_v
                )

        now = time.perf_counter()
        diag_due = (now - self._last_diag_t) * 1000.0 >= self._DIAG_MIN_INTERVAL_MS
        if diag_due:
            self._last_diag_t = now
            if self.ppc_window and self.ppc_window.isVisible():
                self.ppc_window.update_plot(self.sim)
            if getattr(self, 'density_window', None) and self.density_window.isVisible():
                self.density_window.update_plot(self.sim)
            if self.phys_window and self.phys_window.isVisible():
                self.phys_window.update_plot(self.sim)
            if self.charge_window and self.charge_window.isVisible():
                self.charge_window.update_plot(self.sim)
            if self.perf_window and self.perf_window.isVisible():
                self.perf_window.update_plot(self.sim)
            if getattr(self, 'field_window', None) and self.field_window.isVisible():
                self.field_window.update_plot(self.sim)
            if getattr(self, 'mesh_window', None) and self.mesh_window.isVisible():
                self.mesh_window.update_plot(self.sim, params=self.get_params())
            if getattr(self, 'substep_window', None) and self.substep_window.isVisible():
                self.substep_window.update_plot(self.sim)
            if getattr(self, 'steady_state_window', None) and self.steady_state_window.isVisible():
                self.steady_state_window.update_plot(self.sim, self)

        ptcl_data = None
        if self.chk_track_ptcls.isChecked():
            ptcl_data = self.sim.get_particle_kinematics()

        is_in_sweep = hasattr(self, '_is_in_sweep_mode') and self._is_in_sweep_mode()
        if is_in_sweep and hasattr(self, '_record_seq_scenario_step'):
            self._record_seq_scenario_step(
                snap=snap,
                t_sim=t_sim,
                min_pot=min_pot,
                current_div=current_div,
                current_div_mid=current_div_mid,
                transparency=transparency,
                trans_last_frame=trans_last_frame,
                T_grids=T_grids,
                ptcl_data=ptcl_data,
            )
            running_scen = getattr(self, 'sweep_current_idx', 0) + 1
            if (
                hasattr(self, 'combo_sweep_scenario')
                and self.combo_sweep_scenario is not None
                and self.combo_sweep_scenario.isVisible()
                and self.combo_sweep_scenario.count() > 0
                and self.combo_sweep_scenario.currentIndex() >= 0
            ):
                viewed_scen = self.combo_sweep_scenario.currentIndex() + 1
                if viewed_scen != running_scen:
                    if self.sim_isRunning:
                        p = self.get_params()
                        p['_last_gui_ms'] = self._last_gui_ms
                        p['iedf_visible'] = bool(self.iedf_window and self.iedf_window.isVisible())
                        self._sim_worker.update_params(p)
                    if getattr(self, 'is_sweep_active', False):
                        self.check_sweep_steady_state()
                    if hasattr(self, '_update_sweep_scenario_combo_items'):
                        self._update_sweep_scenario_combo_items()
                    return

        if ptcl_data is not None and ptcl_data.size > 0:
            self.tracking_buffer.append(ptcl_data)

        # Safeguard against non-monotonic step indices across scenario transitions:
        # If iteration resets or jumps backwards, clear all histories immediately
        if self.iter_history and snap['iteration'] <= self.iter_history[-1]:
            self.iter_history.clear()
            self.ebs_history.clear()
            self.div_history.clear()
            self.div_mid_history.clear()
            self.time_history.clear()
            self.transparency_history.clear()
            self.transparency3_history.clear()
            self.ion_current_exit_history.clear()
            self.ion_current_exit_avg_history.clear()
            self.transmitted_ions_history.clear()
            self.active_cells_history.clear()
            self.low_ppc_cells_history.clear()
            for i in self.T_histories:
                self.T_histories[i].clear()
            if hasattr(self, 'substep_history_iter'):
                self.substep_history_iter.clear()
                self.substep_history_ion.clear()
                self.substep_history_e.clear()
            if hasattr(self, '_gif_frame_history'):
                self._gif_frame_history.clear()
            if getattr(self, 'density_window', None):
                self.density_window.reset_accumulator()

        self.iter_history.append(snap['iteration'])
        if not hasattr(self, 'substep_history_iter'):
            self.substep_history_iter = []
            self.substep_history_ion = []
            self.substep_history_e = []
        self.substep_history_iter.append(snap['iteration'])
        self.substep_history_ion.append(snap.get('n_sub_ion', 1))
        self.substep_history_e.append(snap.get('n_sub_e', 1))
        from physics.step.probes import append_despiked_potential
        append_despiked_potential(self.ebs_history, float(min_pot))
        self.div_history.append(current_div)
        self.div_mid_history.append(current_div_mid)
        self.time_history.append(t_sim)
        self.transparency_history.append(transparency)
        self.transparency3_history.append(trans_last_frame)
        self.ion_current_exit_history.append(snap['exit_ion_current_step'])
        self.ion_current_exit_avg_history.append(snap['exit_ion_current_avg'])
        self.transmitted_ions_history.append(int(round(snap['transmitted_ions_step'])))
        self.active_cells_history.append(snap['total_active_cells'])
        self.low_ppc_cells_history.append(snap['low_ppc_cells'])

        for i, T in enumerate(T_grids):
            self.T_histories[i].append(T)

        x_data_ebs = self._get_plot_x_data('ebs')
        x_data_div = self._get_plot_x_data('div')
        self.line_ebs.set_data(x_data_ebs, self.ebs_history)
        self.line_div.set_data(x_data_div, self.div_history)
        if hasattr(self, 'line_div_mid'):
            self.line_div_mid.set_data(x_data_div, self.div_mid_history)

        self._update_ebs_scroll_range(snap['iteration'])
        self._update_div_scroll_range(snap['iteration'])

        self._update_ebs_ylim()

        self._update_div_plot_visibility()

        groove_face = "downstream"
        n_grooves = len(getattr(self, 'ax_grooves', []))
        title_fs = 8.5 if n_grooves > 2 else 10
        for groove_idx in range(len(snap['mask_grids'])):
            if groove_idx >= n_grooves:
                break
            y_mm, depth_um = self.sim.get_groove_profile(
                groove_idx,
                thresh=self.inputs["Thresh"].value(),
                face=groove_face
            )
            if y_mm.size > 0:
                self.line_grooves[groove_idx].set_data(y_mm, depth_um)
                ax_g = self.ax_grooves[groove_idx]
                ax_g.set_xlim(0, float(y_mm.max()))
                dmax = float(depth_um.max()) if depth_um.size > 0 else 0.0
                ax_g.set_ylim(max(dmax * 1.1, 1.0), 0.0)
                ax_g.set_title(
                    f"Grid {groove_idx + 1} Erosion Profile — {groove_face} face",
                    fontsize=title_fs,
                    pad=3,
                )

        Tmap = snap['Tmap']
        mask_grids = snap['mask_grids']
        if Tmap is not None and len(mask_grids) > 0 and Tmap.shape == snap['X'].shape:
            grid_mask = np.zeros_like(snap['isBound'], dtype=bool)
            for mg in mask_grids:
                if mg.shape == grid_mask.shape:
                    grid_mask |= mg

            T_display_C = np.where(grid_mask, Tmap - 273.15, np.nan)

            if getattr(self, "tempmesh", None) is None or self.tempmesh.get_array().size != T_display_C.size:
                self.ax_temp.clear()
                self.ax_temp.set_title("Grid Temp Map (°C)", fontsize=9, pad=3)
                self.ax_temp.set_ylabel("r [mm]", fontsize=8, labelpad=2)
                self.ax_temp.tick_params(axis="y", labelsize=7, pad=2)
                self.ax_temp.set_facecolor("black")

                self.tempmesh = self.ax_temp.pcolormesh(
                    snap['X'], snap['Y'], T_display_C,
                    cmap="inferno", shading="nearest"
                )

                if hasattr(self, 'cax_temp') and self.cax_temp in self.fig.axes:
                    self.cax_temp.set_axes_locator(None)
                    self.fig.delaxes(self.cax_temp)

                divider_t = make_axes_locatable(self.ax_temp)
                self.cax_temp = divider_t.append_axes("right", size="5%", pad=0.1)

                self.cbar_temp = self.fig.colorbar(self.tempmesh, cax=self.cax_temp)
                self.cbar_temp.set_label("Temperature (°C)")
                self.cbar_temp.formatter.set_useOffset(False)
                self.cbar_temp.formatter.set_scientific(False)
                self.cbar_temp.update_ticks()
            else:
                self.tempmesh.set_array(T_display_C.ravel())

            finite_vals = T_display_C[np.isfinite(T_display_C)]
            if finite_vals.size > 0:
                vmin = float(np.min(finite_vals))
                vmax = float(np.max(finite_vals))
                vmin_plot = float(math.floor(vmin))
                vmax_plot = max(vmin_plot + 5.0, float(math.ceil(vmax)))
                self.tempmesh.set_clim(vmin_plot, vmax_plot)
                if hasattr(self, "cbar_temp") and self.cbar_temp is not None:
                    self.cbar_temp.formatter.set_useOffset(False)
                    self.cbar_temp.formatter.set_scientific(False)
                    self.cbar_temp.update_ticks()

            self.ax_temp.set_xlim(0, snap['Lx'])
            self.ax_temp.set_ylim(0, snap['Ly'])

        if hasattr(self, 'ax_live') and 'Lx' in snap and 'Ly' in snap:
            cur_xlim = self.ax_live.get_xlim()
            cur_ylim = self.ax_live.get_ylim()
            if abs(cur_xlim[1] - snap['Lx']) > 0.01 or abs(cur_ylim[1] - snap['Ly']) > 0.01:
                self.ax_live.set_xlim(0, snap['Lx'])
                self.ax_live.set_ylim(0, snap['Ly'])
                if hasattr(self, 'sim') and self.sim is not None:
                    self.sim.Lx = snap['Lx']
                    self.sim.Ly = snap['Ly']
                    if 'X' in snap and 'Y' in snap:
                        self.sim.X = snap['X']
                        self.sim.Y = snap['Y']
                        self.sim.nx = snap['X'].shape[1]
                        self.sim.ny = snap['X'].shape[0]
                    if 'V' in snap and snap['V'] is not None:
                        self.sim.V = snap['V']
                    if 'isBound' in snap and snap['isBound'] is not None:
                        self.sim.isBound = snap['isBound']
                self.draw_static_domain(redraw=False, preserve_history=True)

        damage_map = snap['damage_map']
        if damage_map is not None and damage_map.shape == snap['X'].shape:
            if getattr(self, "dmg_mesh", None) is None or self.dmg_mesh.get_array().size != damage_map.size:
                self.ax_dmg.clear()
                self.ax_dmg.set_title("Sputter Damage Map", fontsize=10)
                self.ax_dmg.set_xlabel("Axial Position [mm]", fontsize=8)
                self.ax_dmg.set_ylabel("r [mm]", fontsize=8)
                self.dmg_mesh = self.ax_dmg.pcolormesh(
                    snap['X'], snap['Y'], damage_map,
                    cmap="hot", shading="nearest"
                )
                gy, gx = np.where(snap['isBound'])
                x_pts = snap['x_coords']
                y_pts = snap['y_coords']
                if x_pts is not None and y_pts is not None:
                    self.ax_dmg.scatter(x_pts[gx], y_pts[gy], s=2, c="grey", alpha=0.5)
                else:
                    self.ax_dmg.scatter(gx * snap['dx'], gy * snap['dy'], s=2, c="grey", alpha=0.5)
                self.ax_dmg.set_xlim(0, snap['Lx'])
                self.ax_dmg.set_ylim(0, snap['Ly'])
            else:
                self.dmg_mesh.set_array(damage_map.ravel())
                dmg_max = float(np.max(damage_map))
                if dmg_max > 0:
                    self.dmg_mesh.set_clim(0, dmg_max)

        self.lbl_status.setText(
            f"Ions {snap['num_p']} e- {snap['num_e']} Iter {snap['iteration']}"
        )

        t_str = " | ".join([f"G{i+1}: {T - 273.15:.1f}°C" for i, T in enumerate(T_grids)])
        self.lbl_temp.setText("Grid Temps: " + t_str)

        now = time.perf_counter()
        if not hasattr(self, '_last_full_redraw_t'):
            self._last_full_redraw_t = 0.0
            self._bg_live = None

        is_minimized = getattr(self, 'isMinimized', lambda: False)()
        if not is_minimized:
            full_redraw_due = (
                (now - self._last_full_redraw_t >= 0.33)
                or (not self.sim_isRunning)
                or remeshed
                or (self._bg_live is None)
            )

            if full_redraw_due:
                self.canvas.draw()
                if getattr(self, '_bg_live', None) is None:
                    try:
                        self._bg_live = self.canvas.copy_from_bbox(self.ax_live.bbox)
                    except Exception:
                        self._bg_live = None
                self._last_full_redraw_t = now

            # High-performance blit of moving particle scatter on top of cached domain background
            if self._bg_live is not None and self.scat_prim is not None:
                try:
                    self.canvas.restore_region(self._bg_live)
                    self.ax_live.draw_artist(self.scat_prim)
                    self.ax_live.draw_artist(self.scat_cex)
                    self.ax_live.draw_artist(self.scat_elec)
                    self.canvas.blit(self.ax_live.bbox)
                except Exception:
                    self._bg_live = None
                    self.canvas.draw_idle()
            else:
                self.canvas.draw_idle()

        gif_ptcls = self._extract_gif_particles_from_snap(snap)
        self._last_gif_ptcls = gif_ptcls
        if not hasattr(self, '_gif_frame_history'):
            self._gif_frame_history = []
        if len(self._gif_frame_history) == 0:
            self._gif_iter_stride = 1
        iter_stride = max(1, int(getattr(self, '_gif_iter_stride', 1)))
        cur_it = int(snap['iteration'])
        last_rec_it = self._gif_frame_history[-1].get('iteration', -999999) if self._gif_frame_history else -999999
        entry = {
            'iteration': cur_it,
            'hist_idx': max(0, len(self.iter_history) - 1),
            **gif_ptcls,
        }
        if (cur_it - last_rec_it) >= iter_stride or not self.sim_isRunning:
            if not self._gif_frame_history or last_rec_it != cur_it:
                self._gif_frame_history.append(entry)
                if len(self._gif_frame_history) > 120:
                    self._gif_frame_history[:] = self._gif_frame_history[::2]
                    first_it = self._gif_frame_history[0].get('iteration', 0)
                    self._gif_iter_stride = max(iter_stride * 2, (cur_it - first_it) // max(1, len(self._gif_frame_history)))
            else:
                self._gif_frame_history[-1] = entry

        if self.chk_record.isChecked():
            qpix = self.canvas.grab()
            if not hasattr(self, '_recorded_frame_particles'):
                self._recorded_frame_particles = []
            if len(self._recorded_frame_particles) != len(self.recorded_frames):
                self._recorded_frame_particles = [
                    getattr(f, '_gif_particle_data', None) for f in self.recorded_frames
                ]
            frame_meta = {
                **gif_ptcls,
                'bg_live': getattr(self, '_bg_live', None),
            }
            try:
                qpix._gif_particle_data = frame_meta
            except Exception:
                pass
            self.recorded_frames.append(qpix)
            self._recorded_frame_particles.append(frame_meta)
            if is_in_sweep:
                scen_idx_rec = getattr(self, 'sweep_current_idx', 0) + 1
                if not hasattr(self, '_sweep_recorded_frames') or not isinstance(self._sweep_recorded_frames, dict):
                    self._sweep_recorded_frames = {}
                if not hasattr(self, '_sweep_recorded_particles') or not isinstance(self._sweep_recorded_particles, dict):
                    self._sweep_recorded_particles = {}
                self._sweep_recorded_frames[scen_idx_rec] = list(self.recorded_frames)
                self._sweep_recorded_particles[scen_idx_rec] = list(self._recorded_frame_particles)
            self.chk_record.setText(f"Record Frames ({len(self.recorded_frames)})")

        if self.sim_isRunning:
            p = self.get_params()
            p['_last_gui_ms'] = self._last_gui_ms
            p['iedf_visible'] = bool(self.iedf_window and self.iedf_window.isVisible())
            self._sim_worker.update_params(p)

        if getattr(self, 'is_sweep_active', False):
            self.check_sweep_steady_state()

        if getattr(self, 'sweep_mode_armed', False) or getattr(self, 'is_sweep_active', False):
            if hasattr(self, '_update_sweep_scenario_combo_items'):
                self._update_sweep_scenario_combo_items()

    def _extract_gif_particles_from_snap(self, snap=None, max_pts=300000):
        """Return a dict with full particle positions and energies (up to 300k) for GIF reconstruction even when particles are hidden or subsampled in the GUI."""
        prim_xy = np.empty((0, 2))
        cex_xy = np.empty((0, 2))
        elec_xy = np.empty((0, 2))
        e_prim_eV = np.empty(0)
        e_cex_eV = np.empty(0)

        if isinstance(snap, dict):
            p_cand = snap.get('gif_prim_xy')
            if p_cand is None or len(p_cand) == 0:
                p_cand = snap.get('prim_xy')
            c_cand = snap.get('gif_cex_xy')
            if c_cand is None or len(c_cand) == 0:
                c_cand = snap.get('cex_xy')
            e_cand = snap.get('gif_elec_xy')
            if e_cand is None or len(e_cand) == 0:
                e_cand = snap.get('elec_xy')
            ep_cand = snap.get('gif_e_prim_eV')
            if ep_cand is None or len(ep_cand) == 0:
                ep_cand = snap.get('e_prim_eV')
            ec_cand = snap.get('gif_e_cex_eV')
            if ec_cand is None or len(ec_cand) == 0:
                ec_cand = snap.get('e_cex_eV')

            if p_cand is not None and len(p_cand) > 0:
                prim_xy = p_cand
            if c_cand is not None and len(c_cand) > 0:
                cex_xy = c_cand
            if e_cand is not None and len(e_cand) > 0:
                elec_xy = e_cand
            if ep_cand is not None and len(ep_cand) > 0:
                e_prim_eV = ep_cand
            if ec_cand is not None and len(ec_cand) > 0:
                e_cex_eV = ec_cand

        # Fallback: extract directly from self.sim if snap did not contain particles
        has_ptcls = (len(prim_xy) > 0) or (len(cex_xy) > 0) or (len(elec_xy) > 0)
        sim = getattr(self, 'sim', None)
        if not has_ptcls and sim is not None:
            num_p = int(getattr(sim, 'num_p', 0) or 0)
            num_e = int(getattr(sim, 'num_e', 0) or 0)
            m_ion = float(getattr(sim, 'm_ion', 2.18e-25) or 2.18e-25)
            q = float(getattr(sim, 'q', 1.602e-19) or 1.602e-19)
            if num_p > 0 and hasattr(sim, 'p_x') and hasattr(sim, 'p_y'):
                stride_p = max(1, math.ceil(num_p / max_pts))
                sl_p = slice(0, num_p, stride_p)
                p_isCEX = sim.p_isCEX[sl_p].copy() if hasattr(sim, 'p_isCEX') else np.zeros(len(sim.p_x[sl_p]), dtype=bool)
                px = sim.p_x[sl_p].copy()
                py = sim.p_y[sl_p].copy()
                pvx = sim.p_vx[sl_p].copy() if hasattr(sim, 'p_vx') else np.zeros_like(px)
                pvy = sim.p_vy[sl_p].copy() if hasattr(sim, 'p_vy') else np.zeros_like(px)
                pvz = sim.p_vz[sl_p].copy() if hasattr(sim, 'p_vz') else np.zeros_like(px)
                prim_m = ~p_isCEX
                cex_m = p_isCEX
                if np.any(prim_m):
                    prim_xy = np.column_stack((px[prim_m], py[prim_m]))
                    e_prim_eV = (0.5 * m_ion * (pvx[prim_m]**2 + pvy[prim_m]**2 + pvz[prim_m]**2)) / q
                if np.any(cex_m):
                    cex_xy = np.column_stack((px[cex_m], py[cex_m]))
                    e_cex_eV = (0.5 * m_ion * (pvx[cex_m]**2 + pvy[cex_m]**2 + pvz[cex_m]**2)) / q
            if num_e > 0 and hasattr(sim, 'e_x') and hasattr(sim, 'e_y'):
                stride_e = max(1, math.ceil(num_e / max_pts))
                sl_e = slice(0, num_e, stride_e)
                elec_xy = np.column_stack((sim.e_x[sl_e].copy(), sim.e_y[sl_e].copy()))
            has_ptcls = (len(prim_xy) > 0) or (len(cex_xy) > 0) or (len(elec_xy) > 0)

        live_hidden = getattr(self, 'scatter_limit', 2000) is None
        if not live_hidden and isinstance(snap, dict):
            live_p = snap.get('prim_xy', [])
            live_c = snap.get('cex_xy', [])
            live_e = snap.get('elec_xy', [])
            if (
                (len(live_p) == 0 and len(live_c) == 0 and len(live_e) == 0 and has_ptcls)
                or len(prim_xy) > len(live_p)
                or len(cex_xy) > len(live_c)
                or len(elec_xy) > len(live_e)
            ):
                live_hidden = True

        return {
            'prim_xy': prim_xy,
            'cex_xy': cex_xy,
            'elec_xy': elec_xy,
            'e_prim_eV': e_prim_eV,
            'e_cex_eV': e_cex_eV,
            'has_particles': has_ptcls,
            'hidden_in_gui': live_hidden,
        }

    def _on_canvas_draw(self, event=None):
        """Post-draw hook: capture background and draw animated particle scatter artists so ax_live is never empty."""
        if not hasattr(self, 'ax_live') or not hasattr(self, 'canvas'):
            return

        try:
            bbox = self.ax_live.bbox
            if bbox.width > 0 and bbox.height > 0:
                self._bg_live = self.canvas.copy_from_bbox(bbox)
        except Exception:
            self._bg_live = None

        try:
            if getattr(self, 'scat_prim', None) is not None:
                self.ax_live.draw_artist(self.scat_prim)
            if getattr(self, 'scat_cex', None) is not None:
                self.ax_live.draw_artist(self.scat_cex)
            if getattr(self, 'scat_elec', None) is not None:
                self.ax_live.draw_artist(self.scat_elec)
        except Exception:
            pass

    def _update_div_legend(self):
        """Build/update interactive clickable legend with [x] / [ ] checkmarks for ax_div."""
        if not hasattr(self, 'ax_div'):
            return
        if not hasattr(self, '_div_legend_map'):
            self._div_legend_map = {}
        if not hasattr(self, '_div_curve_visible'):
            self._div_curve_visible = {'grid': True, 'mid': True}

        self._div_legend_map.clear()
        method_str = getattr(self, 'div_method', '95%')
        tag_map = {
            "95%": "θ95",
            "90%": "θ90",
            "RMS (Twiss)": "θ_Twiss",
            "RMS (twiss)": "θ_Twiss",
            "Direct RMS": "θ_RMS",
            "FWHM": "θ_FWHM/2",
        }
        tag = tag_map.get(method_str, f"θ{method_str.replace('%', '')}")
        plane_x = getattr(self, 'div_plane_x', None)
        if plane_x is not None:
            plane_label = f"Plane x={plane_x:.2f}mm ({tag})"
        else:
            plane_label = f"Mid Plume ({tag})"

        quantities = [
            ('grid', f"Grid Exit ({tag})", '#1f77b4', '-', 1.8),
            ('mid', plane_label, '#e67e22', '-', 1.8),
        ]
        legend_handles = []
        legend_labels = []

        for key, name, color, ls, lw in quantities:
            active = self._div_curve_visible.get(key, True)
            marker_str = "[x]" if active else "[ ]"
            alpha = 1.0 if active else 0.3
            label = f"{marker_str} {name}"

            handle = Line2D(
                [0], [0], color=color, linestyle=ls, lw=lw,
                alpha=alpha
            )
            legend_handles.append(handle)
            legend_labels.append(label)

        leg = self.ax_div.legend(
            legend_handles, legend_labels,
            fontsize=7.5, loc='upper right', framealpha=0.85, labelspacing=0.25
        )

        if leg is not None:
            for leg_line, leg_text, (key, _, _, _, _) in zip(leg.get_lines(), leg.get_texts(), quantities):
                if not self._div_curve_visible.get(key, True):
                    leg_text.set_alpha(0.35)
                leg_line.set_picker(True)
                leg_line.set_pickradius(6)
                leg_text.set_picker(True)

                self._div_legend_map[leg_line] = key
                self._div_legend_map[leg_text] = key

    def _on_legend_pick(self, event):
        """Handle click on divergence graph legend items to toggle curve visibility."""
        artist = event.artist
        key = getattr(self, '_div_legend_map', {}).get(artist)
        if key is not None and key in getattr(self, '_div_curve_visible', {}):
            self._div_curve_visible[key] = not self._div_curve_visible[key]
            self._update_div_plot_visibility()
            if hasattr(self, 'canvas'):
                self.canvas.draw_idle()

    def _update_div_plot_visibility(self):
        """Apply visibility states and recompute y-limits for ax_div."""
        if not hasattr(self, '_div_curve_visible'):
            self._div_curve_visible = {'grid': True, 'mid': True}

        show_grid = self._div_curve_visible.get('grid', True)
        show_mid = self._div_curve_visible.get('mid', True)

        if hasattr(self, 'line_div'):
            self.line_div.set_visible(show_grid)
        if hasattr(self, 'line_div_mid'):
            self.line_div_mid.set_visible(show_mid)
        if hasattr(self, 'line_div_plane') and self.line_div_plane is not None:
            self.line_div_plane.set_visible(show_mid)

        visible_divs = []
        if show_grid and hasattr(self, 'div_history') and len(self.div_history) > 0:
            visible_divs.extend([d for d in self.div_history if np.isfinite(d)])
        if show_mid and hasattr(self, 'div_mid_history') and len(self.div_mid_history) > 0:
            visible_divs.extend([d for d in self.div_mid_history if np.isfinite(d)])

        if hasattr(self, 'ax_div'):
            if len(visible_divs) > 0:
                div_max = max(visible_divs)
                self.ax_div.set_ylim(0, max(45, div_max * 1.1))
            else:
                self.ax_div.set_ylim(0, 45)

            self._update_div_legend()

    def set_divergence_method(self, method_name: str):
        """Set the active divergence evaluation method (e.g. '95%', '90%', 'RMS (Twiss)', 'Direct RMS', 'FWHM')."""
        self.div_method = method_name
        methods = getattr(self, 'DIVERGENCE_METHODS', {
            "95%": 95.0,
            "90%": 90.0,
            "RMS (Twiss)": "RMS (Twiss)",
            "Direct RMS": "Direct RMS",
            "FWHM": "FWHM",
        })
        val = methods.get(method_name)
        if isinstance(val, (int, float)):
            self.div_percentile = float(val)
        elif method_name == "90%":
            self.div_percentile = 90.0
        elif method_name == "95%":
            self.div_percentile = 95.0

        if hasattr(self, 'sim'):
            self.sim.div_method = self.div_method
            self.sim.div_percentile = getattr(self, 'div_percentile', 95.0)

        # Update action checkmarks in menu
        if hasattr(self, '_div_method_actions'):
            for name, act in self._div_method_actions.items():
                act.setChecked(name.strip().lower() == method_name.strip().lower())

        # Notify active simulation worker if running
        if getattr(self, 'sim_isRunning', False) and hasattr(self, '_sim_worker'):
            p = self.get_params()
            self._sim_worker.update_params(p)

        # Re-render legend to update label tag (e.g. θ95 vs θ90 vs θ_Twiss)
        self._update_div_legend()
        if hasattr(self, 'canvas'):
            self.canvas.draw_idle()

        if hasattr(self, 'lbl_status'):
            self.lbl_status.setText(f"Divergence evaluation method set to {method_name}")

    def set_divergence_plane(self, plane_x: float):
        """Set the axial position (x) in mm for beam divergence evaluation."""
        self.div_plane_x = float(plane_x)
        if hasattr(self, 'sim'):
            self.sim.div_plane_x = self.div_plane_x

        # Notify active simulation worker if running
        if getattr(self, 'sim_isRunning', False) and hasattr(self, '_sim_worker'):
            p = self.get_params()
            self._sim_worker.update_params(p)

        # Update dotted plane indicator in ax_live
        self._update_div_plane_line()

        # Re-render legend to update label with new plane position
        self._update_div_legend()
        if hasattr(self, 'canvas'):
            self.canvas.draw_idle()

        if hasattr(self, 'lbl_status'):
            self.lbl_status.setText(f"Divergence evaluation plane set to x = {self.div_plane_x:.3f} mm")

    def _update_div_plane_line(self):
        """Draw or update the dotted vertical line showing the divergence evaluation plane in ax_live."""
        if not hasattr(self, 'ax_live'):
            return

        plane_x = getattr(self, 'div_plane_x', None)
        if plane_x is None:
            if hasattr(self, 'get_divergence_plane_limits'):
                x_min, x_max = self.get_divergence_plane_limits()
                plane_x = round(x_min + 0.5 * (x_max - x_min), 3)
            elif hasattr(self, 'sim') and hasattr(self.sim, 'Lx') and self.sim.Lx > 0:
                plane_x = self.sim.Lx * 0.75
            else:
                plane_x = None

        if plane_x is None:
            return

        show_plane = True
        if hasattr(self, '_div_curve_visible'):
            show_plane = self._div_curve_visible.get('mid', True)

        if getattr(self, 'line_div_plane', None) is not None and self.line_div_plane in self.ax_live.lines:
            self.line_div_plane.set_xdata([plane_x, plane_x])
            self.line_div_plane.set_visible(show_plane)
        else:
            self.line_div_plane = self.ax_live.axvline(
                x=plane_x,
                color="#e67e22",
                linestyle=":",
                linewidth=1.8,
                alpha=0.85,
                zorder=6
            )
            self.line_div_plane.set_visible(show_plane)

    def _reposition_div_menu_btn(self):
        """Position the dropdown arrow button immediately aside the 'Beam Divergence' title."""
        if not hasattr(self, 'btn_div_menu') or not hasattr(self, 'ax_div'):
            return

        try:
            renderer = self.canvas.get_renderer()
            bbox = self.ax_div.title.get_window_extent(renderer)
            if bbox.width > 0 and bbox.height > 0:
                canvas_h = self.canvas.height()
                btn_w = self.btn_div_menu.width()
                btn_h = self.btn_div_menu.height()
                x = int(bbox.x1 + 6)
                y = int(canvas_h - bbox.y1 + (bbox.height - btn_h) / 2)
                x = max(0, min(x, self.canvas.width() - btn_w - 2))
                y = max(0, min(y, canvas_h - btn_h - 2))
                self.btn_div_menu.move(x, y)
                self.btn_div_menu.show()
                self.btn_div_menu.raise_()
                return
        except Exception:
            pass

        # Fallback using normalized axes position
        try:
            pos = self.ax_div.get_position()
            canvas_w = self.canvas.width()
            canvas_h = self.canvas.height()
            center_x = (pos.x0 + pos.x1) * 0.5 * canvas_w
            x = int(center_x + 55)
            y = int((1.0 - pos.y1) * canvas_h - 18)
            self.btn_div_menu.move(x, y)
            self.btn_div_menu.show()
            self.btn_div_menu.raise_()
        except Exception:
            pass

    def _get_plot_x_data(self, target: str = 'div'):
        """Return the x-axis coordinates for telemetry graphs in current units (iterations or microseconds)."""
        unit = getattr(self, f"{target}_xaxis_unit", getattr(self, 'xaxis_unit', 'iterations'))
        if unit == 'microseconds':
            if hasattr(self, 'time_history') and len(self.time_history) == len(self.iter_history) and len(self.time_history) > 0:
                return [t * 1e6 for t in self.time_history]
            dt = getattr(self.sim, 'dt', 5e-10) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-10
            return [it * dt * 1e6 for it in getattr(self, 'iter_history', [])]
        return list(getattr(self, 'iter_history', []))

    def _update_ebs_xlim(self, current_iter: int):
        """Update x-limits for ax_ebs matching current x-axis unit."""
        if hasattr(self, '_update_ebs_scroll_range'):
            self._update_ebs_scroll_range(current_iter)
            return

        if not hasattr(self, 'ax_ebs'):
            return

        if getattr(self, 'ebs_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds':
            dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
            window_us = 400 * dt_us
            cur_t_us = current_iter * dt_us
            x_end = max(100 * dt_us, cur_t_us)
            x_start = max(0.0, x_end - window_us)
            self.ax_ebs.set_xlim(x_start, x_end)
        else:
            self.ax_ebs.set_xlim(max(0, current_iter - 400), max(100, current_iter))

    def _update_ebs_ylim(self):
        """Autoscale Y-limits for ax_ebs based on recent/visible midline potential history."""
        if not hasattr(self, 'ax_ebs') or not hasattr(self, 'ebs_history'):
            return
        valid_ebs = [v for v in self.ebs_history if v is not None and np.isfinite(v)]
        if not valid_ebs:
            self.ax_ebs.set_ylim(-100, 100)
            return

        live_mode = getattr(self, '_ebs_live_mode', True)
        if live_mode or not hasattr(self, 'ebs_scrollbar'):
            visible = valid_ebs[-400:] if len(valid_ebs) > 400 else valid_ebs
        else:
            val = self.ebs_scrollbar.value()
            idx_end = min(len(valid_ebs), val + getattr(self, '_EBS_WINDOW', 400))
            visible = valid_ebs[val:idx_end] if val < len(valid_ebs) else valid_ebs[-400:]

        if not visible:
            visible = valid_ebs
        min_v = float(min(visible))
        max_v = float(max(visible))
        if max_v <= min_v:
            max_v = min_v + 1.0
        pad = max(15.0, abs(max_v - min_v) * 0.15)
        self.ax_ebs.set_ylim(min_v - pad, max_v + pad)

    def set_ebs_xaxis_unit(self, unit: str):
        """Set the active x-axis unit specifically for midline potential ('iterations' or 'microseconds')."""
        return self.set_xaxis_unit(unit, target='ebs')

    def set_div_xaxis_unit(self, unit: str):
        """Set the active x-axis unit specifically for beam divergence ('iterations' or 'microseconds')."""
        return self.set_xaxis_unit(unit, target='div')

    def set_xaxis_unit(self, unit: str, target: str = 'both'):
        """Set the active x-axis unit ('iterations' or 'microseconds') for beam divergence, midline potential, or both."""
        if str(unit).lower() in ('us', 'µs', 'microsecond', 'microseconds', 'microseconds (µs)'):
            normalized_unit = 'microseconds'
        else:
            normalized_unit = 'iterations'

        target = (target or 'both').lower()
        targets = ['ebs', 'div'] if target == 'both' else [target]

        cur_iter = self.iter_history[-1] if hasattr(self, 'iter_history') and len(self.iter_history) > 0 else 0
        dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4

        if 'ebs' in targets:
            self.ebs_xaxis_unit = normalized_unit
            if hasattr(self, '_ebs_xaxis_actions'):
                for name, act in self._ebs_xaxis_actions.items():
                    act.setChecked(name == normalized_unit)

            label_text = "Time [µs]" if normalized_unit == 'microseconds' else "Iteration"
            if hasattr(self, 'ax_ebs'):
                self.ax_ebs.set_xlabel(label_text, fontsize=8)

            x_data_ebs = self._get_plot_x_data('ebs')
            if hasattr(self, 'line_ebs') and hasattr(self, 'ebs_history'):
                self.line_ebs.set_data(x_data_ebs, self.ebs_history)
            if hasattr(self, '_update_ebs_ylim'):
                self._update_ebs_ylim()

            if cur_iter > 0:
                if hasattr(self, '_update_ebs_xlim'):
                    self._update_ebs_xlim(cur_iter)
            else:
                init_x_max = max(0.05, 100 * dt_us) if normalized_unit == 'microseconds' else 100
                if hasattr(self, 'ax_ebs'):
                    self.ax_ebs.set_xlim(0, init_x_max)

        if 'div' in targets:
            self.div_xaxis_unit = normalized_unit
            self.xaxis_unit = normalized_unit
            if hasattr(self, '_div_xaxis_actions'):
                for name, act in self._div_xaxis_actions.items():
                    act.setChecked(name == normalized_unit)
            if hasattr(self, '_div_xaxis_unit_actions'):
                for name, act in self._div_xaxis_unit_actions.items():
                    act.setChecked(name == normalized_unit)
            if hasattr(self, '_xaxis_unit_actions'):
                for name, act in self._xaxis_unit_actions.items():
                    act.setChecked(name == normalized_unit)

            label_text = "Time [µs]" if normalized_unit == 'microseconds' else "Iteration"
            if hasattr(self, 'ax_div'):
                self.ax_div.set_xlabel(label_text, fontsize=8)

            x_data_div = self._get_plot_x_data('div')
            if hasattr(self, 'line_div') and hasattr(self, 'div_history'):
                self.line_div.set_data(x_data_div, self.div_history)
            if hasattr(self, 'line_div_mid') and hasattr(self, 'div_mid_history'):
                self.line_div_mid.set_data(x_data_div, self.div_mid_history)

            if cur_iter > 0:
                if hasattr(self, '_update_div_scroll_range'):
                    self._update_div_scroll_range(cur_iter)
            else:
                init_x_max = max(0.05, 100 * dt_us) if normalized_unit == 'microseconds' else 100
                if hasattr(self, 'ax_div'):
                    self.ax_div.set_xlim(0, init_x_max)

        unit_display = "Microseconds (µs)" if normalized_unit == 'microseconds' else "Iterations"
        if hasattr(self, 'lbl_status'):
            if target == 'ebs':
                self.lbl_status.setText(f"Midline potential X-axis unit set to {unit_display}")
            elif target == 'div':
                self.lbl_status.setText(f"Beam divergence X-axis unit set to {unit_display}")
            else:
                self.lbl_status.setText(f"Plot X-axis unit set to {unit_display}")

        if hasattr(self, '_reposition_xaxis_menu_btns'):
            self._reposition_xaxis_menu_btns()
        if hasattr(self, '_reposition_div_scrollbar'):
            self._reposition_div_scrollbar()
        if hasattr(self, '_reposition_ebs_scrollbar'):
            self._reposition_ebs_scrollbar()

        if hasattr(self, 'canvas'):
            self.canvas.draw_idle()

    def _reposition_xaxis_menu_btns(self):
        """Position the dropdown arrow buttons immediately aside the x-axis label of ax_ebs and ax_div."""
        if not hasattr(self, 'canvas'):
            return

        renderer = None
        try:
            renderer = self.canvas.get_renderer()
        except Exception:
            pass

        canvas_h = self.canvas.height()
        canvas_w = self.canvas.width()

        for btn, ax in [
            (getattr(self, 'btn_ebs_x_menu', None), getattr(self, 'ax_ebs', None)),
            (getattr(self, 'btn_div_x_menu', None), getattr(self, 'ax_div', None)),
        ]:
            if btn is None or ax is None:
                continue

            btn_w = btn.width()
            btn_h = btn.height()
            positioned = False

            if renderer is not None:
                try:
                    bbox = ax.xaxis.label.get_window_extent(renderer)
                    if bbox.width > 0 and bbox.height > 0:
                        x = int(bbox.x1 + 4)
                        y = int(canvas_h - bbox.y1 + (bbox.height - btn_h) / 2)
                        x = max(0, min(x, canvas_w - btn_w - 2))
                        y = max(0, min(y, canvas_h - btn_h - 2))
                        btn.move(x, y)
                        btn.show()
                        btn.raise_()
                        positioned = True
                except Exception:
                    positioned = False

            if not positioned:
                try:
                    pos = ax.get_position()
                    center_x = (pos.x0 + pos.x1) * 0.5 * canvas_w
                    x = int(center_x + 28)
                    y = int((1.0 - pos.y0) * canvas_h + 8)
                    x = max(0, min(x, canvas_w - btn_w - 2))
                    y = max(0, min(y, canvas_h - btn_h - 2))
                    btn.move(x, y)
                    btn.show()
                    btn.raise_()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Divergence history scrollbar helpers
    # ------------------------------------------------------------------

    def _reposition_div_scrollbar(self):
        """Position the floating scrollbar and Live button below the 'Iteration' / 'Time [µs]' xlabel of ax_div."""
        if not hasattr(self, 'div_scrollbar') or not hasattr(self, 'ax_div'):
            return

        try:
            renderer = self.canvas.get_renderer()
            ax_bbox = self.ax_div.get_window_extent(renderer)   # in display pixels (y from bottom)

            canvas_h = self.canvas.height()
            canvas_w = self.canvas.width()

            # ax_div left/right edges in Qt coords (y flipped: Qt y=0 is top)
            x_left  = int(ax_bbox.x0)
            x_right = int(ax_bbox.x1)

            # Find the bottom of the xlabel in display coordinates (so we don't cover tick values)
            y_bottom_disp = None
            try:
                xlabel_bbox = self.ax_div.xaxis.label.get_window_extent(renderer)
                if xlabel_bbox is not None and xlabel_bbox.height > 0:
                    y_bottom_disp = xlabel_bbox.y0
            except Exception:
                pass

            if y_bottom_disp is None:
                try:
                    tight_bbox = self.ax_div.get_tightbbox(renderer)
                    if tight_bbox is not None:
                        y_bottom_disp = tight_bbox.y0
                except Exception:
                    pass

            if y_bottom_disp is None:
                # Fallback: estimate 25px below ax_div bottom to clear tick values and xlabel
                y_bottom_disp = ax_bbox.y0 - 25

            # Bottom of xlabel in Qt coords (Qt y=0 is top)
            y_bottom_qt = int(canvas_h - y_bottom_disp)

            # If btn_div_x_menu is visible, ensure scrollbar is placed below the button
            btn_div_x = getattr(self, 'btn_div_x_menu', None)
            if btn_div_x is not None and btn_div_x.isVisible():
                btn_bottom_qt = btn_div_x.y() + btn_div_x.height()
                if btn_bottom_qt > y_bottom_qt:
                    y_bottom_qt = btn_bottom_qt

            bar_h   = self.div_scrollbar.height()   # 12 px fixed
            btn_w   = self.btn_div_live.width()      # 48 px fixed
            gap     = 3                              # px gap below xlabel / button

            total_w = x_right - x_left
            scroll_w = max(20, total_w - btn_w - gap)

            y_pos = y_bottom_qt + gap

            # Clamp to canvas bounds
            y_pos  = max(0, min(y_pos, canvas_h - bar_h))
            x_left = max(0, min(x_left, canvas_w - total_w))

            self.div_scrollbar.setGeometry(x_left, y_pos, scroll_w, bar_h)
            self.btn_div_live.setGeometry(x_left + scroll_w + gap, y_pos, btn_w, bar_h)

            self.div_scrollbar.show()
            self.btn_div_live.show()
            self.div_scrollbar.raise_()
            self.btn_div_live.raise_()
        except Exception:
            pass


    _DIV_WINDOW = 400   # number of iterations visible in the plot window

    def _update_div_scroll_range(self, current_iter: int):
        """Update scrollbar range and, if in live mode, auto-follow the latest data."""
        if not hasattr(self, 'div_scrollbar'):
            return

        n = len(self.iter_history)
        window = self._DIV_WINDOW

        # Maximum value the scrollbar can reach: the leftmost start of the live window
        # Each unit of scroll corresponds to 1 iteration offset from the beginning.
        max_scroll = max(0, n - window)

        # Block signals to prevent recursive _on_div_scroll while we update the range
        self.div_scrollbar.blockSignals(True)
        self.div_scrollbar.setMaximum(max_scroll)
        self.div_scrollbar.setPageStep(max(1, window // 4))

        live_mode = getattr(self, '_div_live_mode', True)
        if live_mode:
            # Snap to rightmost (latest) position
            self.div_scrollbar.setValue(max_scroll)
            if getattr(self, 'div_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds':
                dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
                window_us = window * dt_us
                cur_t_us = current_iter * dt_us
                x_end = max(100 * dt_us, cur_t_us)
                x_start = max(0.0, x_end - window_us)
                self.ax_div.set_xlim(x_start, x_end)
            else:
                x_end = max(100, current_iter)
                x_start = max(0, x_end - window)
                self.ax_div.set_xlim(x_start, x_end)
        # else: leave xlim as-is (user is scrolling)

        self.div_scrollbar.blockSignals(False)

    def _on_div_scroll(self, value: int):
        """Called when the user drags the history scrollbar."""
        if not hasattr(self, 'iter_history') or len(self.iter_history) == 0:
            return

        # Moving away from the rightmost position disables live mode
        live_mode = getattr(self, '_div_live_mode', True)
        max_val = self.div_scrollbar.maximum()

        if value < max_val:
            # User scrolled back in history — switch to history mode
            self._div_live_mode = False
            if hasattr(self, 'btn_div_live'):
                self.btn_div_live.blockSignals(True)
                self.btn_div_live.setChecked(False)
                self.btn_div_live.setText("▶ Live")
                self.btn_div_live.blockSignals(False)
        else:
            # Scrolled back to the end — restore live mode
            self._div_live_mode = True
            if hasattr(self, 'btn_div_live'):
                self.btn_div_live.blockSignals(True)
                self.btn_div_live.setChecked(True)
                self.btn_div_live.setText("📌 Live")
                self.btn_div_live.blockSignals(False)

        window = self._DIV_WINDOW
        x_data = self._get_plot_x_data('div')

        if len(x_data) == 0:
            return

        # Map scroll position to data range
        # value = index of the first data-point visible (0-based)
        idx_start = value
        idx_end = min(len(x_data) - 1, idx_start + window)

        x_start = x_data[idx_start] if idx_start < len(x_data) else 0
        x_end = x_data[idx_end] if idx_end < len(x_data) else x_data[-1]
        if x_end <= x_start:
            if getattr(self, 'div_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds':
                dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
                x_end = x_start + window * dt_us
            else:
                x_end = x_start + window

        self.ax_div.set_xlim(x_start, x_end)
        if hasattr(self, 'canvas'):
            self.canvas.draw_idle()

    def _on_div_live_toggled(self, checked: bool):
        """Called when the user clicks the Live/History toggle button."""
        self._div_live_mode = checked
        if hasattr(self, 'btn_div_live'):
            if checked:
                self.btn_div_live.setText("📌 Live")
                # Jump scrollbar to the end immediately
                if hasattr(self, 'div_scrollbar'):
                    self.div_scrollbar.setValue(self.div_scrollbar.maximum())
                    cur_iter = self.iter_history[-1] if hasattr(self, 'iter_history') and len(self.iter_history) > 0 else 0
                    self._update_div_scroll_range(cur_iter)
            else:
                self.btn_div_live.setText("▶ Live")

    # ------------------------------------------------------------------
    # Midline / saddle-point potential history scrollbar helpers
    # ------------------------------------------------------------------

    def _reposition_ebs_scrollbar(self):
        """Position the floating scrollbar and Live button below the 'Iteration' / 'Time [µs]' xlabel of ax_ebs."""
        if not hasattr(self, 'ebs_scrollbar') or not hasattr(self, 'ax_ebs'):
            return

        try:
            renderer = self.canvas.get_renderer()
            ax_bbox = self.ax_ebs.get_window_extent(renderer)

            canvas_h = self.canvas.height()
            canvas_w = self.canvas.width()

            x_left  = int(ax_bbox.x0)
            x_right = int(ax_bbox.x1)

            y_bottom_disp = None
            try:
                xlabel_bbox = self.ax_ebs.xaxis.label.get_window_extent(renderer)
                if xlabel_bbox is not None and xlabel_bbox.height > 0:
                    y_bottom_disp = xlabel_bbox.y0
            except Exception:
                pass

            if y_bottom_disp is None:
                try:
                    tight_bbox = self.ax_ebs.get_tightbbox(renderer)
                    if tight_bbox is not None:
                        y_bottom_disp = tight_bbox.y0
                except Exception:
                    pass

            if y_bottom_disp is None:
                y_bottom_disp = ax_bbox.y0 - 25

            y_bottom_qt = int(canvas_h - y_bottom_disp)

            btn_ebs_x = getattr(self, 'btn_ebs_x_menu', None)
            if btn_ebs_x is not None and btn_ebs_x.isVisible():
                btn_bottom_qt = btn_ebs_x.y() + btn_ebs_x.height()
                if btn_bottom_qt > y_bottom_qt:
                    y_bottom_qt = btn_bottom_qt

            bar_h   = self.ebs_scrollbar.height()
            btn_w   = self.btn_ebs_live.width()
            gap     = 3

            total_w = x_right - x_left
            scroll_w = max(20, total_w - btn_w - gap)

            y_pos = y_bottom_qt + gap

            y_pos  = max(0, min(y_pos, canvas_h - bar_h))
            x_left = max(0, min(x_left, canvas_w - total_w))

            self.ebs_scrollbar.setGeometry(x_left, y_pos, scroll_w, bar_h)
            self.btn_ebs_live.setGeometry(x_left + scroll_w + gap, y_pos, btn_w, bar_h)

            self.ebs_scrollbar.show()
            self.btn_ebs_live.show()
            self.ebs_scrollbar.raise_()
            self.btn_ebs_live.raise_()
        except Exception:
            pass

    _EBS_WINDOW = 400

    def _update_ebs_scroll_range(self, current_iter: int):
        """Update ebs scrollbar range and, if in live mode, auto-follow the latest data."""
        if not hasattr(self, 'ebs_scrollbar'):
            return

        n = len(self.iter_history)
        window = self._EBS_WINDOW

        max_scroll = max(0, n - window)

        self.ebs_scrollbar.blockSignals(True)
        self.ebs_scrollbar.setMaximum(max_scroll)
        self.ebs_scrollbar.setPageStep(max(1, window // 4))

        live_mode = getattr(self, '_ebs_live_mode', True)
        if live_mode:
            self.ebs_scrollbar.setValue(max_scroll)
            if getattr(self, 'ebs_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds':
                dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
                window_us = window * dt_us
                cur_t_us = current_iter * dt_us
                x_end = max(100 * dt_us, cur_t_us)
                x_start = max(0.0, x_end - window_us)
                self.ax_ebs.set_xlim(x_start, x_end)
            else:
                x_end = max(100, current_iter)
                x_start = max(0, x_end - window)
                self.ax_ebs.set_xlim(x_start, x_end)

        self.ebs_scrollbar.blockSignals(False)

    def _on_ebs_scroll(self, value: int):
        """Called when the user drags the saddle-point potential history scrollbar."""
        if not hasattr(self, 'iter_history') or len(self.iter_history) == 0:
            return

        live_mode = getattr(self, '_ebs_live_mode', True)
        max_val = self.ebs_scrollbar.maximum()

        if value < max_val:
            self._ebs_live_mode = False
            if hasattr(self, 'btn_ebs_live'):
                self.btn_ebs_live.blockSignals(True)
                self.btn_ebs_live.setChecked(False)
                self.btn_ebs_live.setText("▶ Live")
                self.btn_ebs_live.blockSignals(False)
        else:
            self._ebs_live_mode = True
            if hasattr(self, 'btn_ebs_live'):
                self.btn_ebs_live.blockSignals(True)
                self.btn_ebs_live.setChecked(True)
                self.btn_ebs_live.setText("📌 Live")
                self.btn_ebs_live.blockSignals(False)

        window = self._EBS_WINDOW
        x_data = self._get_plot_x_data('ebs')

        if len(x_data) == 0:
            return

        idx_start = value
        idx_end = min(len(x_data) - 1, idx_start + window)

        x_start = x_data[idx_start] if idx_start < len(x_data) else 0
        x_end = x_data[idx_end] if idx_end < len(x_data) else x_data[-1]
        if x_end <= x_start:
            if getattr(self, 'ebs_xaxis_unit', getattr(self, 'xaxis_unit', 'iterations')) == 'microseconds':
                dt_us = (self.sim.dt * 1e6) if hasattr(self, 'sim') and hasattr(self.sim, 'dt') and self.sim.dt > 0 else 5e-4
                x_end = x_start + window * dt_us
            else:
                x_end = x_start + window

        self.ax_ebs.set_xlim(x_start, x_end)
        if hasattr(self, '_update_ebs_ylim'):
            self._update_ebs_ylim()
        if hasattr(self, 'canvas'):
            self.canvas.draw_idle()

    def _on_ebs_live_toggled(self, checked: bool):
        """Called when the user clicks the Live/History toggle button for ax_ebs."""
        self._ebs_live_mode = checked
        if hasattr(self, 'btn_ebs_live'):
            if checked:
                self.btn_ebs_live.setText("📌 Live")
                if hasattr(self, 'ebs_scrollbar'):
                    self.ebs_scrollbar.setValue(self.ebs_scrollbar.maximum())
                    cur_iter = self.iter_history[-1] if hasattr(self, 'iter_history') and len(self.iter_history) > 0 else 0
                    self._update_ebs_scroll_range(cur_iter)
            else:
                self.btn_ebs_live.setText("▶ Live")
