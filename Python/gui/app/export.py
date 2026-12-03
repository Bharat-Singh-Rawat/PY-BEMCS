"""
Export mixin for CSV telemetry, particle kinetics, GIF recording, and PyInstaller exe generation.
"""
import os
import time
import csv
import numpy as np
from PyQt5.QtWidgets import QProgressDialog, QMessageBox, QFileDialog, QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage

from ..bootstrap import _safe_start_dir
from ..workers.pyinstaller_worker import PyInstallerWorker
from ..dialogs import EXPORT_PARAMETER_DEFS, EXPORT_PARTICLE_PARAMETER_DEFS


class ExportMixin:
    """Mixin managing file exports and binary compilation."""

    def _create_progress_dialog(self, title, label, total):
        progress = QProgressDialog(label, "Cancel", 0, max(1, total), self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()
        return progress

    def export_csv(self):
        if hasattr(self, '_sync_selected_sweep_scenario_for_export'):
            self._sync_selected_sweep_scenario_for_export()
        n = len(self.iter_history)
        if n == 0:
            QMessageBox.warning(self, "No Data", "No simulation history data to export.")
            return False

        # Determine active export columns from user selection
        selected = getattr(self, 'export_selected_params', None)
        if selected is None:
            selected = {p['id']: True for p in EXPORT_PARAMETER_DEFS}

        header = []
        active_defs = []
        for pdef in EXPORT_PARAMETER_DEFS:
            pid = pdef['id']
            if selected.get(pid, True):
                active_defs.append(pdef)
                if pdef.get('is_multi', False):
                    for i in range(len(self.T_histories)):
                        header.append(f"grid_{i+1}_temp_K")
                elif 'header_fn' in pdef:
                    header.append(pdef['header_fn'](self))
                else:
                    header.append(pdef['header'])

        if not header:
            QMessageBox.warning(
                self,
                "No Parameters Selected",
                "No data parameters are currently selected for export.\n\nPlease click 'Parameters' to select at least one parameter."
            )
            return False

        startdir = _safe_start_dir()
        if not os.access(startdir, os.W_OK):
            startdir = os.path.expanduser("~")
        suggested = os.path.join(startdir, time.strftime("pybemcs_%Y%m%d%H%M%S.csv"))

        file_name, selected_filter = QFileDialog.getSaveFileName(
            self, "Export Data", suggested, "CSV Files (*.csv);;Text Files (*.txt);;All Files (*.*)"
        )
        if not file_name:
            return False

        if "(*.txt)" in selected_filter and file_name.lower().endswith(".csv"):
            file_name = file_name[:-4] + ".txt"
        elif not os.path.splitext(file_name)[1]:
            if "(*.txt)" in selected_filter:
                file_name += ".txt"
            else:
                file_name += ".csv"

        was_running = self.sim_isRunning
        self.sim_isRunning = False

        progress = self._create_progress_dialog("Exporting Data", "Preparing export...", n)
        cancelled = False

        try:
            with open(file_name, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)

                chunk_size = max(1, n // 100)
                for j in range(n):
                    if progress.wasCanceled():
                        cancelled = True
                        break

                    row = []
                    for pdef in active_defs:
                        if pdef.get('is_multi', False):
                            for i in range(len(self.T_histories)):
                                row.append(self.T_histories[i][j] if j < len(self.T_histories[i]) else "")
                        else:
                            row.append(pdef['getter'](self, j))
                    writer.writerow(row)

                    if (j + 1) % chunk_size == 0 or j == n - 1:
                        pct = int(((j + 1) / n) * 100)
                        progress.setValue(j + 1)
                        progress.setLabelText(f"Writing row {j+1} of {n} ({pct}%)...")
                        self.lbl_status.setText(f"Exporting data: {j+1}/{n} ({pct}%)...")
                        QApplication.processEvents()

            if cancelled:
                if os.path.exists(file_name):
                    try:
                        os.remove(file_name)
                    except Exception:
                        pass
                self.lbl_status.setText("Data export cancelled.")
                QMessageBox.information(self, "Cancelled", "Data export was cancelled.")
                return False
            else:
                progress.setValue(n)
                self.lbl_status.setText(f"Data saved: {file_name}")
                self._data_saved = True
                QMessageBox.information(self, "Success", f"Data exported:\n{file_name}")
                return True
        except Exception as e:
            self.lbl_status.setText("Data export failed.")
            QMessageBox.critical(self, "Export Error", f"Failed to export data:\n{e}")
            return False
        finally:
            progress.close()
            self.sim_isRunning = was_running

    def exporttrackingdata(self):
        if hasattr(self, '_sync_selected_sweep_scenario_for_export'):
            self._sync_selected_sweep_scenario_for_export()
        if len(self.tracking_buffer) == 0:
            QMessageBox.warning(self, "No Data", "No particle tracking data recorded.")
            return

        startdir = _safe_start_dir()
        if not os.access(startdir, os.W_OK):
            startdir = os.path.expanduser("~")

        suggested = os.path.join(startdir, time.strftime("pybemcs_particles_%Y%m%d%H%M%S.csv"))
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Export Particle Data", suggested, "CSV Files (*.csv);;Text Files (*.txt);;All Files (*.*)"
        )
        if not filename:
            return

        if "(*.txt)" in selected_filter and filename.lower().endswith(".csv"):
            filename = filename[:-4] + ".txt"
        elif not os.path.splitext(filename)[1]:
            if "(*.txt)" in selected_filter:
                filename += ".txt"
            else:
                filename += ".csv"

        was_running = self.sim_isRunning
        self.sim_isRunning = False

        try:
            data = np.vstack(self.tracking_buffer)
            n_rows = len(data)
            ncols = data.shape[1] if data.ndim > 1 else 0

            # Filter columns based on user parameter selection
            selected = getattr(self, 'export_selected_particle_params', None)
            if selected is None:
                selected = {p['id']: True for p in EXPORT_PARTICLE_PARAMETER_DEFS}

            if ncols == 8:
                active_indices = []
                header = []
                for pdef in EXPORT_PARTICLE_PARAMETER_DEFS:
                    idx = pdef.get('index_8')
                    if idx is not None and idx < ncols and selected.get(pdef['id'], True):
                        active_indices.append(idx)
                        header.append(pdef['header'])
            elif ncols == 6:
                active_indices = []
                header = []
                for pdef in EXPORT_PARTICLE_PARAMETER_DEFS:
                    idx = pdef.get('index_6')
                    if idx is not None and idx < ncols and selected.get(pdef['id'], True):
                        active_indices.append(idx)
                        header.append(pdef['header'] if pdef['id'] != 'type' else 'isCEX')
            else:
                active_indices = list(range(ncols))
                header = [f"col_{c}" for c in range(ncols)]

            if not header:
                QMessageBox.warning(
                    self,
                    "No Parameters Selected",
                    "No particle parameters are currently selected for export.\n\nPlease click 'Parameters' next to Export Particle Data."
                )
                return

            if len(active_indices) < ncols:
                data = data[:, active_indices]

            progress = self._create_progress_dialog("Exporting Particle Data", "Writing particle tracking data...", n_rows)
            cancelled = False

            chunk_size = max(500, n_rows // 100)
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header)

                for idx in range(0, n_rows, chunk_size):
                    if progress.wasCanceled():
                        cancelled = True
                        break

                    chunk = data[idx:idx + chunk_size]
                    writer.writerows(chunk.tolist())

                    written = min(idx + chunk_size, n_rows)
                    pct = int((written / n_rows) * 100)
                    progress.setValue(written)
                    progress.setLabelText(f"Writing particle {written} of {n_rows} ({pct}%)...")
                    self.lbl_status.setText(f"Exporting particles: {written}/{n_rows} ({pct}%)...")
                    QApplication.processEvents()

            if cancelled:
                if os.path.exists(filename):
                    try:
                        os.remove(filename)
                    except Exception:
                        pass
                self.lbl_status.setText("Particle export cancelled.")
                QMessageBox.information(self, "Cancelled", "Particle data export was cancelled.")
            else:
                progress.setValue(n_rows)
                self.lbl_status.setText(f"Particle data exported: {filename}")
                QMessageBox.information(self, "Success", f"Particle data exported:\n{filename}")
        except PermissionError:
            alt = os.path.join(os.path.expanduser("~"), os.path.basename(filename))
            try:
                data = np.vstack(self.tracking_buffer)
                with open(alt, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(data.tolist())
                QMessageBox.information(self, "Saved to Home",
                    f"Permission denied at original path.\nSaved to:\n{alt}")
            except Exception as e2:
                QMessageBox.critical(self, "Export Error", f"Failed to export particle data:\n{e2}")
        except Exception as e:
            self.lbl_status.setText("Particle export failed.")
            QMessageBox.critical(self, "Export Error", f"Failed to export particle data:\n{e}")
        finally:
            if 'progress' in locals():
                progress.close()
            self.sim_isRunning = was_running

    @staticmethod
    def _qpixmap_to_rgba(qpix):
        qimg = qpix.toImage().convertToFormat(QImage.Format_RGBA8888)
        width = qimg.width()
        height = qimg.height()
        ptr = qimg.bits()
        ptr.setsize(qimg.byteCount())
        return np.array(ptr, dtype=np.uint8).reshape(height, width, 4).copy()

    def _extract_particles_from_tracking_entry(self, arr, max_pts=300000):
        """Convert a single tracking_buffer numpy array into a GIF particle dict."""
        import math
        prim_xy = np.empty((0, 2))
        cex_xy = np.empty((0, 2))
        elec_xy = np.empty((0, 2))
        e_prim_eV = np.empty(0)
        e_cex_eV = np.empty(0)

        if arr is not None and isinstance(arr, np.ndarray) and arr.ndim == 2 and len(arr) > 0:
            ncols = arr.shape[1]
            if ncols >= 8:
                ptypes = arr[:, 7].astype(int)
                prim_m = (ptypes == 0)
                cex_m = (ptypes == 1)
                elec_m = (ptypes >= 2)

                if np.any(prim_m):
                    p_rows = arr[prim_m]
                    st = max(1, math.ceil(len(p_rows) / max_pts))
                    p_rows = p_rows[::st]
                    prim_xy = p_rows[:, 1:3].copy()
                    e_prim_eV = p_rows[:, 6].copy()
                if np.any(cex_m):
                    c_rows = arr[cex_m]
                    st = max(1, math.ceil(len(c_rows) / max_pts))
                    c_rows = c_rows[::st]
                    cex_xy = c_rows[:, 1:3].copy()
                    e_cex_eV = c_rows[:, 6].copy()
                if np.any(elec_m):
                    e_rows = arr[elec_m]
                    st = max(1, math.ceil(len(e_rows) / max_pts))
                    e_rows = e_rows[::st]
                    elec_xy = e_rows[:, 1:3].copy()
            elif ncols >= 6:
                is_cex = arr[:, 5].astype(bool)
                m_ion = float(getattr(getattr(self, 'sim', None), 'm_ion', 2.18e-25) or 2.18e-25)
                q = float(getattr(getattr(self, 'sim', None), 'q', 1.602e-19) or 1.602e-19)
                prim_m = ~is_cex
                if np.any(prim_m):
                    p_rows = arr[prim_m]
                    st = max(1, math.ceil(len(p_rows) / max_pts))
                    p_rows = p_rows[::st]
                    prim_xy = p_rows[:, 1:3].copy()
                    e_prim_eV = (0.5 * m_ion * (p_rows[:, 3]**2 + p_rows[:, 4]**2)) / q
                if np.any(is_cex):
                    c_rows = arr[is_cex]
                    st = max(1, math.ceil(len(c_rows) / max_pts))
                    c_rows = c_rows[::st]
                    cex_xy = c_rows[:, 1:3].copy()
                    e_cex_eV = (0.5 * m_ion * (c_rows[:, 3]**2 + c_rows[:, 4]**2)) / q

        has_ptcls = (len(prim_xy) > 0) or (len(cex_xy) > 0) or (len(elec_xy) > 0)
        return {
            'prim_xy': prim_xy,
            'cex_xy': cex_xy,
            'elec_xy': elec_xy,
            'e_prim_eV': e_prim_eV,
            'e_cex_eV': e_cex_eV,
            'has_particles': has_ptcls,
            'hidden_in_gui': True,
        }

    def _get_reconstructable_history_frames(self):
        """Return a list of frame metadata dicts to reconstruct a GIF when recorded_frames is empty."""
        if hasattr(self, '_sync_selected_sweep_scenario_for_export'):
            self._sync_selected_sweep_scenario_for_export()

        gif_hist = getattr(self, '_gif_frame_history', None)
        if gif_hist and len(gif_hist) > 0:
            return list(gif_hist)

        trk_buf = getattr(self, 'tracking_buffer', None)
        n_iter = len(getattr(self, 'iter_history', []))
        if trk_buf and len(trk_buf) > 0:
            frames = []
            for k, entry in enumerate(trk_buf):
                ptcls = self._extract_particles_from_tracking_entry(entry)
                h_idx = min(k, max(0, n_iter - 1)) if n_iter > 0 else 0
                frames.append({
                    'hist_idx': h_idx,
                    **ptcls,
                })
            return frames

        # Fallback: check if current simulation or active sweep scenario has particles/history
        ptcls = getattr(self, '_last_gif_ptcls', None)
        if (not ptcls or not ptcls.get('has_particles', False)) and hasattr(self, '_extract_gif_particles_from_snap'):
            ptcls = self._extract_gif_particles_from_snap(None)

        if (not ptcls or not ptcls.get('has_particles', False)) and hasattr(self, '_get_merged_sweep_status_dict'):
            try:
                status_dict = self._get_merged_sweep_status_dict()
                scen_idx = (
                    self.combo_sweep_scenario.currentIndex() + 1
                    if hasattr(self, 'combo_sweep_scenario') and self.combo_sweep_scenario.count() > 0
                    else getattr(self, 'sweep_current_idx', 0) + 1
                )
                info = status_dict.get(scen_idx, {})
                if info:
                    ptcls = self._extract_gif_particles_from_snap(info)
            except Exception:
                pass

        if ptcls is None:
            ptcls = {
                'prim_xy': np.empty((0, 2)),
                'cex_xy': np.empty((0, 2)),
                'elec_xy': np.empty((0, 2)),
                'e_prim_eV': np.empty(0),
                'e_cex_eV': np.empty(0),
                'has_particles': False,
                'hidden_in_gui': True,
            }

        if n_iter > 0:
            max_reconstruct = 60
            stride = max(1, len(self.iter_history) // max_reconstruct)
            indices = list(range(0, n_iter, stride))
            if indices[-1] != n_iter - 1:
                indices.append(n_iter - 1)
            return [{'hist_idx': idx, **ptcls} for idx in indices]

        if ptcls.get('has_particles', False):
            return [{'hist_idx': 0, **ptcls}]

        return []

    def _apply_scatter_particles_for_gif(self, frame_meta):
        """Temporarily populate scatter artists with frame_meta particles for offscreen GIF rendering."""
        if getattr(self, 'scat_prim', None) is None or getattr(self, 'scat_cex', None) is None:
            return
        prim_xy = frame_meta.get('prim_xy', np.empty((0, 2)))
        cex_xy = frame_meta.get('cex_xy', np.empty((0, 2)))
        elec_xy = frame_meta.get('elec_xy', np.empty((0, 2)))
        e_prim_eV = frame_meta.get('e_prim_eV', np.empty(0))
        e_cex_eV = frame_meta.get('e_cex_eV', np.empty(0))

        self.scat_prim.set_offsets(prim_xy if len(prim_xy) > 0 else np.empty((0, 2)))
        self.scat_cex.set_offsets(cex_xy if len(cex_xy) > 0 else np.empty((0, 2)))
        if getattr(self, 'scat_elec', None) is not None:
            self.scat_elec.set_offsets(elec_xy if len(elec_xy) > 0 else np.empty((0, 2)))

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

    def _get_canvas_rgba(self):
        """Return current Matplotlib canvas buffer as an (H, W, 4) uint8 RGBA array."""
        try:
            buf = np.asarray(self.canvas.buffer_rgba(), dtype=np.uint8)
            if buf.ndim == 3 and buf.shape[2] == 4:
                return buf.copy()
        except Exception:
            pass
        return self._qpixmap_to_rgba(self.canvas.grab())

    def _composite_live_particles_into_rgba(self, base_arr, frame_meta):
        """Render hidden particles onto ax_live and composite the ax_live region into base_arr."""
        if not frame_meta or not frame_meta.get('has_particles', False):
            return base_arr
        if not hasattr(self, 'ax_live') or not hasattr(self, 'canvas') or not hasattr(self, 'fig'):
            return base_arr

        self._apply_scatter_particles_for_gif(frame_meta)
        bg = frame_meta.get('bg_live') or getattr(self, '_bg_live', None)
        drew_fast = False
        if bg is not None:
            try:
                self.canvas.restore_region(bg)
                if getattr(self, 'scat_prim', None) is not None:
                    self.ax_live.draw_artist(self.scat_prim)
                if getattr(self, 'scat_cex', None) is not None:
                    self.ax_live.draw_artist(self.scat_cex)
                if getattr(self, 'scat_elec', None) is not None:
                    self.ax_live.draw_artist(self.scat_elec)
                drew_fast = True
            except Exception:
                drew_fast = False

        if not drew_fast:
            self.canvas.draw()

        live_arr = self._get_canvas_rgba()
        height, width = base_arr.shape[:2]
        lh, lw = live_arr.shape[:2]
        fig_w, fig_h = self.fig.bbox.width, self.fig.bbox.height
        if fig_w <= 0 or fig_h <= 0:
            return base_arr

        bbox = self.ax_live.bbox
        if hasattr(self, 'cax_live') and self.cax_live in self.fig.axes:
            cb_box = self.cax_live.bbox
            bx0 = min(bbox.x0, cb_box.x0)
            by0 = min(bbox.y0, cb_box.y0)
            bx1 = max(bbox.x1, cb_box.x1)
            by1 = max(bbox.y1, cb_box.y1)
        else:
            bx0, by0, bx1, by1 = bbox.x0, bbox.y0, bbox.x1, bbox.y1

        if (lh, lw) == (height, width):
            scale_x = width / fig_w
            scale_y = height / fig_h
            x0 = max(0, int(round(bx0 * scale_x)))
            x1 = min(width, int(round(bx1 * scale_x)))
            y0 = max(0, int(round((fig_h - by1) * scale_y)))
            y1 = min(height, int(round((fig_h - by0) * scale_y)))
            if x1 > x0 and y1 > y0:
                base_arr[y0:y1, x0:x1, :3] = live_arr[y0:y1, x0:x1, :3]
        return base_arr

    def save_gif(self):
        if hasattr(self, '_sync_selected_sweep_scenario_for_export'):
            self._sync_selected_sweep_scenario_for_export()
        has_recorded = len(self.recorded_frames) > 0
        reconstruct_frames = [] if has_recorded else self._get_reconstructable_history_frames()

        if not has_recorded and not reconstruct_frames:
            QMessageBox.warning(self, "No Frames", "No recorded frames or simulation history available to reconstruct a GIF.")
            return

        suggested = os.path.join(_safe_start_dir(), time.strftime("pybemcs_%Y%m%d_%H%M%S.gif"))
        file_name, _ = QFileDialog.getSaveFileName(self, "Save Animation", suggested, "GIF Files (*.gif)")
        if not file_name:
            return

        was_running = self.sim_isRunning
        self.sim_isRunning = False

        total = len(self.recorded_frames) if has_recorded else len(reconstruct_frames)
        progress = self._create_progress_dialog("Saving GIF Animation", "Preparing GIF export...", total + 1)
        cancelled = False

        # Snapshot current GUI scatter & history plot state so we can restore it cleanly after reconstruction
        saved_prim_off = self.scat_prim.get_offsets().copy() if getattr(self, 'scat_prim', None) is not None else np.empty((0, 2))
        saved_cex_off = self.scat_cex.get_offsets().copy() if getattr(self, 'scat_cex', None) is not None else np.empty((0, 2))
        saved_elec_off = self.scat_elec.get_offsets().copy() if getattr(self, 'scat_elec', None) is not None else np.empty((0, 2))
        saved_prim_arr = (
            self.scat_prim.get_array().copy()
            if getattr(self, 'scat_prim', None) is not None and self.scat_prim.get_array() is not None
            else np.empty(0)
        )
        saved_cex_arr = (
            self.scat_cex.get_array().copy()
            if getattr(self, 'scat_cex', None) is not None and self.scat_cex.get_array() is not None
            else np.empty(0)
        )
        saved_ebs_data = self.line_ebs.get_data() if hasattr(self, 'line_ebs') else None
        saved_div_data = self.line_div.get_data() if hasattr(self, 'line_div') else None
        saved_div_mid_data = self.line_div_mid.get_data() if hasattr(self, 'line_div_mid') else None
        saved_ebs_xlim = self.ax_ebs.get_xlim() if hasattr(self, 'ax_ebs') else None
        saved_ebs_ylim = self.ax_ebs.get_ylim() if hasattr(self, 'ax_ebs') else None
        saved_div_xlim = self.ax_div.get_xlim() if hasattr(self, 'ax_div') else None
        saved_div_ylim = self.ax_div.get_ylim() if hasattr(self, 'ax_div') else None
        modified_canvas = False

        try:
            try:
                from PIL import Image
            except ImportError:
                progress.close()
                QMessageBox.warning(self, "Error", "Install Pillow: pip install Pillow")
                return

            palettized_frames = []

            if has_recorded:
                rec_meta_list = getattr(self, '_recorded_frame_particles', [])
                gif_hist_list = getattr(self, '_gif_frame_history', [])
                trk_buf_list = getattr(self, 'tracking_buffer', [])

                for i, qpix in enumerate(self.recorded_frames):
                    if progress.wasCanceled():
                        cancelled = True
                        break

                    arr = self._qpixmap_to_rgba(qpix)

                    # Resolve particle metadata for this recorded frame
                    frame_meta = getattr(qpix, '_gif_particle_data', None)
                    if frame_meta is None and i < len(rec_meta_list):
                        frame_meta = rec_meta_list[i]
                    if (frame_meta is None or not frame_meta.get('has_particles', False)):
                        if i < len(gif_hist_list):
                            frame_meta = gif_hist_list[i]
                        elif i < len(trk_buf_list):
                            frame_meta = self._extract_particles_from_tracking_entry(trk_buf_list[i])
                        elif getattr(self, 'scatter_limit', 2000) is None and hasattr(self, '_extract_gif_particles_from_snap'):
                            frame_meta = getattr(self, '_last_gif_ptcls', None) or self._extract_gif_particles_from_snap(None)

                    needs_reconstruct = (
                        frame_meta is not None
                        and frame_meta.get('has_particles', False)
                        and (frame_meta.get('hidden_in_gui', False) or getattr(self, 'scatter_limit', 2000) is None)
                    )
                    if needs_reconstruct:
                        if not modified_canvas and getattr(self, '_bg_live', None) is None and hasattr(self, 'canvas'):
                            self.canvas.draw()
                        modified_canvas = True
                        arr = self._composite_live_particles_into_rgba(arr, frame_meta)

                    im = Image.fromarray(arr[:, :, :3])
                    palettized_frames.append(im.quantize(colors=256, method=Image.Quantize.FASTOCTREE))

                    pct = int(((i + 1) / (total + 1)) * 100)
                    progress.setValue(i + 1)
                    progress.setLabelText(f"Processing frame {i+1} of {total} ({pct}%)...")
                    self.lbl_status.setText(f"Saving GIF: {i+1}/{total} ({pct}%)...")
                    QApplication.processEvents()
            else:
                # Full GIF reconstruction from simulation / particle history when Record Frames was not checked
                modified_canvas = True
                if hasattr(self, '_is_in_sweep_mode') and self._is_in_sweep_mode() and hasattr(self, '_render_sweep_scenario_snapshot'):
                    scen_idx = (
                        self.combo_sweep_scenario.currentIndex() + 1
                        if hasattr(self, 'combo_sweep_scenario') and self.combo_sweep_scenario is not None and self.combo_sweep_scenario.count() > 0
                        else getattr(self, 'sweep_current_idx', 0) + 1
                    )
                    self._render_sweep_scenario_snapshot(scen_idx)
                x_data_ebs = self._get_plot_x_data('ebs') if hasattr(self, '_get_plot_x_data') else list(getattr(self, 'iter_history', []))
                x_data_div = self._get_plot_x_data('div') if hasattr(self, '_get_plot_x_data') else list(getattr(self, 'iter_history', []))
                n_hist = len(getattr(self, 'iter_history', []))

                for i, frame_meta in enumerate(reconstruct_frames):
                    if progress.wasCanceled():
                        cancelled = True
                        break

                    h_idx = min(int(frame_meta.get('hist_idx', i)), max(0, n_hist - 1)) if n_hist > 0 else -1
                    if h_idx >= 0:
                        if hasattr(self, 'line_ebs') and len(x_data_ebs) > h_idx and len(self.ebs_history) > h_idx:
                            self.line_ebs.set_data(x_data_ebs[:h_idx + 1], self.ebs_history[:h_idx + 1])
                        if hasattr(self, 'line_div') and len(x_data_div) > h_idx and len(self.div_history) > h_idx:
                            self.line_div.set_data(x_data_div[:h_idx + 1], self.div_history[:h_idx + 1])
                        if hasattr(self, 'line_div_mid') and len(x_data_div) > h_idx and len(self.div_mid_history) > h_idx:
                            self.line_div_mid.set_data(x_data_div[:h_idx + 1], self.div_mid_history[:h_idx + 1])
                        cur_it = self.iter_history[h_idx]
                        if hasattr(self, '_update_ebs_scroll_range'):
                            self._update_ebs_scroll_range(cur_it)
                        if hasattr(self, '_update_div_scroll_range'):
                            self._update_div_scroll_range(cur_it)
                        if hasattr(self, 'ax_ebs') and hasattr(self, 'ebs_history'):
                            ebs_slice = [v for v in self.ebs_history[:h_idx + 1] if v is not None and np.isfinite(v)]
                            if ebs_slice:
                                ebs_win = ebs_slice[-getattr(self, '_EBS_WINDOW', 400):]
                                min_v = float(min(ebs_win))
                                max_v = float(max(ebs_win))
                                if max_v <= min_v:
                                    max_v = min_v + 1.0
                                pad = max(15.0, abs(max_v - min_v) * 0.15)
                                self.ax_ebs.set_ylim(min_v - pad, max_v + pad)
                            else:
                                self.ax_ebs.set_ylim(-100, 100)
                        if hasattr(self, 'ax_div'):
                            vis_cfg = getattr(self, '_div_curve_visible', {'grid': True, 'mid': True})
                            vis_divs = []
                            if vis_cfg.get('grid', True) and hasattr(self, 'div_history'):
                                vis_divs.extend([d for d in self.div_history[:h_idx + 1] if d is not None and np.isfinite(d)])
                            if vis_cfg.get('mid', True) and hasattr(self, 'div_mid_history'):
                                vis_divs.extend([d for d in self.div_mid_history[:h_idx + 1] if d is not None and np.isfinite(d)])
                            if vis_divs:
                                self.ax_div.set_ylim(0, max(45, float(max(vis_divs)) * 1.1))
                            else:
                                self.ax_div.set_ylim(0, 45)

                    self._apply_scatter_particles_for_gif(frame_meta)
                    self.canvas.draw()
                    arr = self._get_canvas_rgba()
                    im = Image.fromarray(arr[:, :, :3])
                    palettized_frames.append(im.quantize(colors=256, method=Image.Quantize.FASTOCTREE))

                    pct = int(((i + 1) / (total + 1)) * 100)
                    progress.setValue(i + 1)
                    progress.setLabelText(f"Reconstructing frame {i+1} of {total} ({pct}%)...")
                    self.lbl_status.setText(f"Reconstructing GIF: {i+1}/{total} ({pct}%)...")
                    QApplication.processEvents()

            if not cancelled and palettized_frames:
                progress.setLabelText("Finalizing & writing GIF to disk (98%)...")
                QApplication.processEvents()

                palettized_frames[0].save(
                    file_name,
                    save_all=True,
                    append_images=palettized_frames[1:],
                    duration=50,
                    loop=0,
                    optimize=False,
                )

                progress.setValue(total + 1)
                progress.setLabelText("Export completed (100%)")
                QApplication.processEvents()

            if cancelled:
                if os.path.exists(file_name):
                    try:
                        os.remove(file_name)
                    except Exception:
                        pass
                self.lbl_status.setText("GIF export cancelled.")
                QMessageBox.information(self, "Cancelled", "GIF export was cancelled.")
            else:
                self.recorded_frames.clear()
                if hasattr(self, '_recorded_frame_particles'):
                    self._recorded_frame_particles.clear()
                if hasattr(self, '_is_in_sweep_mode') and self._is_in_sweep_mode():
                    scen_idx = (
                        self.combo_sweep_scenario.currentIndex() + 1
                        if hasattr(self, 'combo_sweep_scenario') and self.combo_sweep_scenario is not None and self.combo_sweep_scenario.count() > 0
                        else getattr(self, 'sweep_current_idx', 0) + 1
                    )
                    if hasattr(self, '_sweep_recorded_frames') and isinstance(self._sweep_recorded_frames, dict):
                        self._sweep_recorded_frames.pop(scen_idx, None)
                    if hasattr(self, '_sweep_recorded_particles') and isinstance(self._sweep_recorded_particles, dict):
                        self._sweep_recorded_particles.pop(scen_idx, None)
                self.chk_record.setChecked(False)
                self.chk_record.setText("Record Frames (0)")
                self.lbl_status.setText(f"GIF saved: {file_name}")
                QMessageBox.information(self, "Success", f"GIF saved to:\n{file_name}")
        except Exception as e:
            self.lbl_status.setText("GIF save failed.")
            QMessageBox.critical(self, "Error", f"GIF save failed:\n{e}")
        finally:
            if modified_canvas:
                try:
                    if getattr(self, 'scat_prim', None) is not None:
                        self.scat_prim.set_offsets(saved_prim_off)
                        self.scat_prim.set_array(saved_prim_arr)
                    if getattr(self, 'scat_cex', None) is not None:
                        self.scat_cex.set_offsets(saved_cex_off)
                        self.scat_cex.set_array(saved_cex_arr)
                    if getattr(self, 'scat_elec', None) is not None:
                        self.scat_elec.set_offsets(saved_elec_off)
                    if saved_ebs_data is not None and hasattr(self, 'line_ebs'):
                        self.line_ebs.set_data(*saved_ebs_data)
                    if saved_div_data is not None and hasattr(self, 'line_div'):
                        self.line_div.set_data(*saved_div_data)
                    if saved_div_mid_data is not None and hasattr(self, 'line_div_mid'):
                        self.line_div_mid.set_data(*saved_div_mid_data)
                    if saved_ebs_xlim is not None and hasattr(self, 'ax_ebs'):
                        self.ax_ebs.set_xlim(*saved_ebs_xlim)
                    if saved_ebs_ylim is not None and hasattr(self, 'ax_ebs'):
                        self.ax_ebs.set_ylim(*saved_ebs_ylim)
                    if saved_div_xlim is not None and hasattr(self, 'ax_div'):
                        self.ax_div.set_xlim(*saved_div_xlim)
                    if saved_div_ylim is not None and hasattr(self, 'ax_div'):
                        self.ax_div.set_ylim(*saved_div_ylim)
                    if hasattr(self, 'canvas'):
                        self.canvas.draw()
                except Exception:
                    pass
            progress.close()
            self.sim_isRunning = was_running

    def build_exe(self):
        """Compile main.py into a standalone executable using PyInstaller."""
        try:
            import PyInstaller  # noqa: F401
        except ImportError:
            QMessageBox.critical(
                self, "PyInstaller Not Found",
                "PyInstaller is not installed in the current Python environment.\n"
                "Install it with:\n\n    pip install pyinstaller"
            )
            return

        dest_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Destination Folder for .exe",
            _safe_start_dir(),
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if not dest_dir:
            return

        # Resolve main.py location
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        script_path = os.path.join(root_dir, "main.py")
        if not os.path.isfile(script_path):
            QMessageBox.critical(self, "Error", f"Cannot find main.py:\n{script_path}")
            return

        progress = QProgressDialog(
            "Initialising PyInstaller...", "Cancel", 0, 100, self
        )
        progress.setWindowTitle("Building .exe")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setMinimumWidth(550)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()

        self._build_log_lines = []
        worker = PyInstallerWorker(script_path, dest_dir, parent=self)
        self._build_worker = worker

        def _on_line(line):
            self._build_log_lines.append(line)
            stripped = line.strip()
            if stripped:
                display = stripped if len(stripped) <= 80 else stripped[:77] + "..."
                progress.setLabelText(display)
            QApplication.processEvents()

        def _on_pct(pct):
            if not progress.wasCanceled():
                progress.setValue(pct)
            QApplication.processEvents()

        def _on_finished(success, message):
            progress.setValue(100)
            progress.close()
            if success:
                self.lbl_status.setText(f"Build complete -> {message}")
                QMessageBox.information(
                    self, "Build Successful",
                    f"Executable created successfully:\n\n{message}\n\n"
                    "config.json has been copied alongside the .exe (if present)."
                )
            else:
                self.lbl_status.setText("Build failed.")
                log_snippet = "\n".join(self._build_log_lines[-20:])
                QMessageBox.critical(
                    self, "Build Failed",
                    f"{message}\n\n—- Last build output —-\n{log_snippet}"
                )

        def _on_cancel():
            if worker.isRunning():
                worker.terminate()
                worker.wait(2000)
                self.lbl_status.setText("Build cancelled.")

        worker.progress_line.connect(_on_line)
        worker.progress_pct.connect(_on_pct)
        worker.finished.connect(_on_finished)
        progress.canceled.connect(_on_cancel)

        worker.start()
