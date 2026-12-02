"""
Poisson solver dispatcher and electric field calculation mixin for DigitalTwinSimulator.
"""
import numpy as np

from ..backend import _NP_FP, _GPU_POISSON
from .poisson_cpu import PoissonCPUMixin
from .poisson_gpu import PoissonGPUMixin


class PoissonMixin(PoissonCPUMixin, PoissonGPUMixin):
    """Main Poisson solver dispatcher, tolerance management, and electric field gradient computation."""

    def recalc_poisson(self, iterations=None, params=None, tol_V=None, min_iters=3):
        if self.laplacian_lu is None or getattr(self, '_stop_requested', False):
            return

        dy_m2 = (self.dy * 1e-3) ** 2
        coeff = dy_m2 / self.eps0

        if params is None:
            params = {}
        grids = params.get('grids', [{'V': 1000}])
        v_offset = params.get('V_plasma_offset', 20.0)
        V_plasma = grids[0]['V'] + v_offset
        Te_up = params.get('Te_up', 3.0)
        n0 = params.get('n0_plasma', 1e17)
        omega_min = float(params.get('poisson_omega', 0.2))
        omega_max = float(params.get('poisson_omega_max', 0.35)) if params.get('poisson_adaptive_omega', False) else omega_min

        target_tol = float(tol_V if tol_V is not None else params.get('poisson_tol_V', 0.05))
        tol_rms = float(params.get('poisson_tol_V_rms', target_tol * 0.2))
        peak_guard = float(params.get('poisson_tol_peak_guard', target_tol * 5.0))
        min_it = int(min_iters if min_iters is not None else params.get('poisson_min_iters', 3))

        default_max = 100 # maximum number of iteration. Usually it's never reached
        if iterations is not None and iterations > default_max:
            max_it = iterations
        elif iterations is not None and not params.get('poisson_adaptive', True):
            max_it = iterations
            target_tol = 0.0
        else:
            max_it = int(params.get('poisson_max_iters', default_max))

        sticky_nr = bool(params.get('poisson_sticky_nr', True))
        nr_streak_threshold = int(params.get('poisson_nr_streak_threshold', 5))
        nr_direct_duration = int(params.get('poisson_nr_direct_duration', 50))
        max_iters_nr = int(params.get('poisson_newton_max_iters', 15))

        self._plume_boltz_ctx = self._prepare_plume_boltzmann_ctx(params)

        if sticky_nr and getattr(self, '_poisson_direct_nr_remaining', 0) > 0:
            if _GPU_POISSON and getattr(self, 'laplacian_lu_gpu', None) is not None:
                V_NR, iters_NR, diff_NR, status_NR = self._solve_poisson_newton_gpu(
                    coeff, V_plasma, Te_up, n0, tol_V=target_tol, max_iters=max_iters_nr
                )
            else:
                V_NR, iters_NR, diff_NR, status_NR = self._solve_poisson_newton_cpu(
                    coeff, V_plasma, Te_up, n0, tol_V=target_tol, max_iters=max_iters_nr
                )
            self.V = V_NR
            n_done = iters_NR
            delta_V = diff_NR
            rms_V = diff_NR
            status = status_NR
            self._poisson_direct_nr_remaining -= 1
            self._last_anderson_count = 0
            self._last_backtrack_count = 0
            if self._poisson_direct_nr_remaining == 0:
                iter_str = f"Iter {getattr(self, 'iteration', 0)}: " if hasattr(self, 'iteration') else ""
                print(f"[Poisson Info] {iter_str}Direct Newton phase finished. Will probe Picard on next Poisson solve.")
        else:
            if _GPU_POISSON and self.laplacian_lu_gpu is not None:
                n_done, delta_V, rms_V, status = self._recalc_poisson_gpu(
                    max_it, coeff, V_plasma, Te_up, n0, omega_min, omega_max, target_tol, min_it, tol_rms, peak_guard
                )
            else:
                n_done, delta_V, rms_V, status = self._recalc_poisson_cpu(
                    max_it, coeff, V_plasma, Te_up, n0, omega_min, omega_max, target_tol, min_it, tol_rms, peak_guard
                )

            if sticky_nr:
                if status in ['converged_newton', 'diverged_newton']:
                    self._poisson_nr_streak = getattr(self, '_poisson_nr_streak', 0) + 1
                    if self._poisson_nr_streak >= nr_streak_threshold:
                        self._poisson_direct_nr_remaining = nr_direct_duration
                        self._poisson_nr_streak = 0
                        iter_str = f"Iter {getattr(self, 'iteration', 0)}: " if hasattr(self, 'iteration') else ""
                        print(
                            f"[Poisson Info] {iter_str}Newton-Raphson fallback triggered "
                            f"{nr_streak_threshold} consecutive times. Activating direct Newton solver for the next "
                            f"{nr_direct_duration} Poisson steps to optimize computational time."
                        )
                elif status in ['converged', 'stagnated_noise_floor']:
                    self._poisson_nr_streak = 0

        self.last_poisson_iters = n_done
        self.last_poisson_delta_V = delta_V
        self.last_poisson_rms = rms_V
        self.last_poisson_status = status
        self.last_poisson_converged = (status in ['converged', 'stagnated_noise_floor', 'converged_newton'])
        self.last_poisson_anderson_steps = getattr(self, '_last_anderson_count', 0)
        self.last_poisson_backtracks = getattr(self, '_last_backtrack_count', 0)

        if status == 'diverged':
            bt_info = f", backtracks={self.last_poisson_backtracks}" if self.last_poisson_backtracks > 0 else ""
            print(
                f"[Poisson Warning] Iter {self.iteration}: Divergence detected in Poisson solver "
                f"(error grew to {delta_V:.2f} V, rms {rms_V*1000:.1f} mV{bt_info}). Terminated early at Picard iter {n_done}."
            )
        elif status == 'stagnated':
            details = []
            if self.last_poisson_anderson_steps > 0:
                details.append(f"AA steps={self.last_poisson_anderson_steps}")
            if self.last_poisson_backtracks > 0:
                details.append(f"backtracks={self.last_poisson_backtracks}")
            extra_info = f", {', '.join(details)}" if details else ""
            print(
                f"[Poisson Warning] Iter {self.iteration}: Stagnation detected in Poisson solver "
                f"(stuck at delta_V = {delta_V:.2f} V, rms {rms_V*1000:.1f} mV, progress < 2% over 5 iters{extra_info}). Terminated at Picard iter {n_done}."
            )
        elif status == 'converged_newton':
            pass
        elif status == 'diverged_newton':
            print(
                f"[Poisson Warning] Iter {self.iteration}: Newton-Raphson fallback failed to reach tolerance "
                f"(final delta_V = {delta_V:.4f} V)."
            )

        y_m = getattr(self, 'y_coords_m', None)
        x_m = getattr(self, 'x_coords_m', None)
        if y_m is None or x_m is None:
            y_m = self.y_coords * 1e-3
            x_m = self.x_coords * 1e-3

        self.Ey, self.Ex = np.gradient(-self.V, y_m, x_m)

        if getattr(self, 'periodic_y', False):
            two_dy_m = getattr(self, 'two_dy_m', 2.0 * self.dy * 1e-3)
            self.Ey[0, :] = (self.V[self.ny - 1, :] - self.V[1, :]) / two_dy_m
            self.Ey[self.ny - 1, :] = (self.V[self.ny - 2, :] - self.V[0, :]) / two_dy_m
        else:
            if getattr(self, 'reflect_y0', False) or getattr(self, 'is_axisymmetric', False):
                self.Ey[0, :] = 0.0
            if getattr(self, 'reflect_y_top', False) or getattr(self, 'is_axisymmetric', False):
                self.Ey[self.ny - 1, :] = 0.0

        self.Ey = self.Ey.astype(_NP_FP)
        self.Ex = self.Ex.astype(_NP_FP)
        self._cached_E_max_sq = -1.0

    def _prepare_plume_boltzmann_ctx(self, params):
        """Build two-region Boltzmann plume context when boltzmann_plume is enabled."""
        enabled = bool(params.get('boltzmann_plume', False))
        if enabled != getattr(self, 'plume_dirichlet_right', False):
            self.plume_dirichlet_right = enabled
            self.build_sparse_matrix()
        if not enabled:
            return None

        grid_ends = getattr(self, 'grid_x_ends', None)
        grid_starts = getattr(self, 'grid_x_starts', None)
        x_exit = float(grid_ends[-1]) if grid_ends else 0.0

        from ..step.probes import compute_centerline_saddle_location_and_potential
        _, x_saddle = compute_centerline_saddle_location_and_potential(self, getattr(self, 'grids', None))
        if grid_starts and len(grid_starts) >= 2:
            x_saddle = max(x_saddle, float(grid_starts[-1]))

        plume_mask = (self.X >= x_saddle) & (~self.isBound)
        downstream_mask = (self.X > x_exit) & (~self.isBound)
        V_plume_ref = float(params.get('V_plume_ref', getattr(self, 'plume_ref_V', 0.0)))
        Te_plume = max(float(params.get('Te', 5.0)), 0.1)

        rho_plume = self.rho[downstream_mask]
        pos = rho_plume[rho_plume > 0.0]
        n_e_plume_ref = float(np.percentile(pos, 95)) / self.q if pos.size > 0 else 0.0

        is_right = getattr(self, 'is_right_mask', None)
        if is_right is None:
            idx = np.arange(self.nx * self.ny)
            is_right = ((idx % self.nx) == self.nx - 1) & (~self.isBound.flatten())

        return {
            'enabled': True,
            'plume_mask': plume_mask,
            'up_mask': ~plume_mask,
            'is_right_mask': is_right,
            'V_plume_ref': V_plume_ref,
            'Te_plume': Te_plume,
            'n_e_plume_ref': n_e_plume_ref,
        }
