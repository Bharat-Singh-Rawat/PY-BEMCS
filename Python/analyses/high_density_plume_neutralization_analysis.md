# Analysis: High-Density Plume Behavior, Neutralization Mechanics, and Electron Injection

## Executive Summary

When running high-density sweeps with neutralizer electron injection set to match the transmitted ion current (`neut_match_ion = True`, i.e., $I_{e,\text{inj}} = I_{i,\text{exit}}$), beam divergence remains virtually unchanged for **two coupled reasons**:
1. **Flux-matching is not density-matching ($n_e \ll n_i$):** Because electrons are injected isotropically at thermal speed $v_{e,\text{th}} \gg v_i$ near or at the open, absorbing right boundary ($x = L_x$), half of the injected electrons leave the domain immediately ($v_{ex} > 0$) and the remaining half traverse the plume much faster than the ions, resulting in an electron space-charge density roughly $v_i / v_{e,\text{th}}$ ($\sim 3\text{–}30\times$) lower than the ion density.
2. **Divergence is evaluated at the accel grid exit (`x_exit_last`):** The primary sweep metric (`current_div`) is measured immediately at the downstream face of the accelerator grid, upstream of the neutralizer injection plane and behind the $-180\text{ V}$ accel potential barrier that repels neutralizer electrons.

At high plasma densities ($n_0 \gtrsim 5 \times 10^{17}\text{–}10^{19}\text{ m}^{-3}$), high divergence is driven by **over-perveant meniscus flattening/bulging** inside the extraction gap and **virtual anode formation** in the unneutralized downstream plume (exacerbated by the floating Neumann $\partial V / \partial x = 0$ boundary at $x = L_x$).

---

## 1. How Electrons and Ions Interact in PY-BEMCS

PY-BEMCS models electrons using **two separate, simultaneous mechanisms** that couple to ions solely through the electrostatic Poisson equation ($\nabla^2 V = -\rho / \varepsilon_0$):

### 1.1 Two-Region Boltzmann Electron Fluid (Implicit in Poisson)
In [`PoissonCPUMixin._recalc_poisson_cpu`](../physics/mixins/poisson_cpu.py#L43-L55) and [`PoissonGPUMixin._recalc_poisson_gpu`](../physics/mixins/poisson_gpu.py#L43-L55), an analytic Boltzmann electron charge density is added at every non-Dirichlet cell in the domain (`rhs_rho_mask`):
- **Default (`boltzmann_plume = False`):** A single global upstream Boltzmann relation is applied across all non-Dirichlet cells:
  $$\rho_{e,\text{up}}(x, y) = -q \, n_0 \exp\!\left(\frac{\min(V(x,y), V_{\text{plasma}}) - V_{\text{plasma}}}{T_{e,\text{up}}}\right)$$
  - **Upstream chamber ($V \approx V_{\text{plasma}}$):** $\rho_{e,\text{up}} \approx -q n_0$, neutralizing the injected upstream ions and forming the plasma meniscus.
  - **Optics & normal plume ($V \ll V_{\text{plasma}}$):** At $V_{\text{plume}} \sim 0\text{ V}$, the exponent is strongly negative, so $\rho_{e,\text{up}} \approx 0$.
  - **Virtual anode interaction:** Because there is no spatial mask restricting $\rho_{e,\text{up}}$ when `boltzmann_plume = False`, if an unneutralized plume rises toward $V_{\text{plasma}}$, the upstream Boltzmann fluid turns on inside the plume and clamps $V_{\text{plume}}$ near $V_{\text{plasma}}$.
- **Two-Region Plume Mode (`boltzmann_plume = True`):** [`PoissonMixin._prepare_plume_boltzmann_ctx`](../physics/mixins/poisson.py#L152-L192) splits the domain at the centerline electrostatic barrier $x_{\text{saddle}}$ into an upstream region and a grounded downstream plume region (detailed in Section 3).

### 1.2 Kinetic Electron Macroparticles
Kinetic electrons can enter from three sources:
1. **Neutralizer injection** ([`step_electrons`](../physics/step/electrons.py#L96-L151)) — automatically disabled (`num_e_neut = 0`) when `boltzmann_plume = True`, and active when `boltzmann_plume = False`.
2. **Secondary electron emission (SEE)** from ion grid impacts ([`step_ion_interactions`](../physics/step/ion_walls.py#L271-L299))
3. **RF co-extraction** at $x = 0.1\text{ mm}$ when `rf_enable` is active ([`step_inject`](../physics/step/injection.py#L140-L161))

Kinetic electrons and ions are deposited onto the same charge density grid `sim.rho` in [`step_deposit_and_solve`](../physics/step/field_solve.py#L29-L97) and pushed in [`step_push`](../physics/step/push.py#L65-L131) via the Boris integrator. There are **no electron-ion Coulomb collisions, no electron-neutral ionization/elastic collisions, and no direct particle-particle forces**—electrons and ions interact strictly through the self-consistent electric field $\mathbf{E} = -\nabla V$ (and any imposed $\mathbf{B}$).

### 1.3 Why `neut_match_ion = True` Does Not Neutralize the Plume or Change Divergence
Inspecting [`step_electrons`](../physics/step/electrons.py#L96-L151) reveals why matching injected electron flux to transmitted ion flux fails to neutralize the plume:

1. **Current Matching $\neq$ Space-Charge Density Matching:**
   When `neut_match_ion = True`, the code sets:
   ```python
   num_e_neut = int(round(sim.transmitted_ions_step))
   ```
   This injects $I_{e,\text{inj}} = I_{i,\text{exit}}$. However, by 1D continuity ($J = q n v$), the steady-state density ratio in a single pass is:
   $$\frac{n_e}{n_i} \sim \frac{v_i}{v_{e,\text{th}}}$$
   - For $1100\text{ V}$ $\text{Xe}^+$ ions, $v_i \approx 4.0 \times 10^4\text{ m/s}$.
   - For $T_e = 5\text{ eV}$ electrons with `m_e_ratio = 1000` (as in [`configNSTAR.json`](../configurations/configNSTAR.json#L11)), $v_{e,\text{th}} = \sqrt{2 q T_e / m_e} \approx 2.7 \times 10^5\text{ m/s}$ ($\sim 6.7\times$ faster than ions; with physical $m_e$, $\sim 33\times$ faster).
   - Consequently, even if all electrons entered the plume, $n_e$ would be **$\sim 7\text{–}30\times$ smaller than $n_i$** unless electrons are electrostatically trapped and refluxed multiple times.

2. **Injection Location & Immediate Absorbing Loss at $x = L_x$:**
   - By default, `_neut_default = _x_exit + 0.9 * (sim.Lx - _x_exit)` ([`electrons.py`](../physics/step/electrons.py#L106)), and if `neut_x > sim.Lx` (e.g., `"neut_x": 10.0` in [`configNSTAR.json`](../configurations/configNSTAR.json#L46)), it is clamped directly to `neut_x = sim.Lx` ([`electrons.py`](../physics/step/electrons.py#L115-L116)).
   - Electron velocities are sampled from an **isotropic 3D Gaussian** (`np.random.randn * v_e_th`), so **50% of injected electrons have $v_{ex} > 0$** and cross $x > L_x$ immediately, where they are deleted as out-of-bounds.
   - The remaining 50% ($v_{ex} < 0$) either get repelled back to $x = L_x$ (if $V_{\text{plume}} < 0$) or traverse the plume, reflect off the $-180\text{ V}$ accel grid barrier, and **escape out of $x = L_x$** on the return pass because $x = L_x$ is an open absorbing boundary.

3. **Floating Neumann Boundary at $x = L_x$:**
   In [`DomainMixin.build_sparse_matrix`](../physics/mixins/domain.py#L71-L74), the right boundary enforces homogeneous Neumann $\partial V / \partial x = 0$ ($V[:, n_x-1] = V[:, n_x-2]$). There is **no grounded Dirichlet reference ($V = 0\text{ V}$)** in the plume. Because $V$ has zero gradient at $L_x$, electrons injected at $L_x$ experience minimal accelerating potential difference into the plume core.

4. **Divergence Measurement Plane (`x_exit_last` vs. `x_mid`):**
   In [`step_ion_interactions`](../physics/step/ion_walls.py#L374-L411) and [`headless_sweep.py`](../physics/headless_sweep.py#L519-L521), the primary reported divergence (`beam_divergence_deg` / `sim.current_div`) is computed at **`x_exit_last`** (the downstream face of the accel grid). Neutralizer electrons are injected downstream of `x_exit_last` and are blocked from entering the accel barrel by $V_a = -180\text{ V}$, so they cannot alter ion trajectories upstream of `x_exit_last`.

5. **Numerical Substepping & Poisson Cadence:**
   - Electron substepping in [`compute_particle_substeps`](../physics/mixins/particles.py#L171) is capped at `n_sub = 50`. At high density (small $\lambda_D$, small $\Delta x$, high $\omega_{pe}$), $50$ substeps per $\Delta t = 0.5\text{ ns}$ may still under-resolve electron plasma oscillations.
   - Poisson is solved only every **2 steps** (`sim.iteration % 2 == 0` in [`step_deposit_and_solve`](../physics/step/field_solve.py#L99)), and `step_electrons` injects new electrons *after* `step_push` and *before* the next field solve.

---

## 2. Causes of High Divergence at High Densities

As $n_0$ increases into the high-density / over-perveant regime, several distinct physical and numerical mechanisms drive beam divergence sharply upward:

### 2.1 Over-Perveant Meniscus Flattening and Convex Bulging (Optics Regime)
By Child–Langmuir scaling, the maximum space-charge-limited ion current density across an effective gap $d_{\text{eff}}$ is:
$$J_{\text{CL}} = \frac{4}{9} \varepsilon_0 \sqrt{\frac{2q}{m_i}} \frac{(V_s - V_a)^{3/2}}{d_{\text{eff}}^2}$$
As $n_0$ increases, the Bohm-extracted ion current $J_{\text{ion}} = 0.607 \, q \, n_0 \sqrt{q T_{e,\text{up}} / m_i}$ approaches and exceeds $J_{\text{CL}}$:
- The plasma meniscus pushes downstream into the screen aperture and flattens or **bulges convexly** toward the accel grid.
- The inward electrostatic focusing of the screen aperture is lost; peripheral ions are launched radially outward, causing **direct accel-grid impingement** (dropping transparency) and large exit angles at `x_exit_last`.

### 2.2 Virtual Anode Formation in the Downstream Plume
When an unneutralized or under-neutralized ($n_e \ll n_i$) high-density ion beamlet exits into a domain with a Neumann $\partial V / \partial x = 0$ right boundary:
- Net positive space charge $\rho_{\text{net}} = q(n_i - n_e) > 0$ integrates to a large positive potential hill (**virtual anode**), often reaching $+200\text{ V}$ to $+600\text{ V}$ (or higher at $n_0 > 10^{18}\text{ m}^{-3}$).
- **Three-fold impact on divergence:**
  1. **Axial deceleration ($v_x \downarrow$):** Ions leaving the accel grid climb the virtual anode potential hill, losing axial kinetic energy. Since $\theta = \arctan(v_y / v_x)$, reducing $v_x$ directly inflates $\theta$.
  2. **Radial space-charge expansion ($v_y \uparrow$):** The unneutralized positive beam core produces a strong outward radial electric field $E_r = -\partial V / \partial r > 0$, flaring the beamlet outward between `x_exit_last` and `x_mid`.
  3. **Ion reflection (full virtual anode):** If $V_{\text{plume}} \ge V_{\text{plasma}}$, axial ion velocity stalls ($v_x \to 0$) and ions reflect backward into the accel grid, producing $\theta \to 90^\circ$ and severe space-charge oscillations.

### 2.3 Space-Charge Depression in the Screen-to-Accel Gap
At high $n_0$, high ion charge density inside the extraction gap depresses the axial electric field near the screen sheath, reducing the local acceleration gradient, increasing ion transit time, and allowing radial space-charge repulsion to broaden the beamlet before it even clears `x_exit_last`.

### 2.4 CEX Ion Radial Acceleration
In [`step_cex`](../physics/step/collisions.py#L23-L72), beam ions colliding with background neutrals produce thermal CEX ions ($T_n \sim 300\text{–}534\text{ K}$). In a high-density plume with a strong positive virtual anode (large $E_r > 0$), these slow CEX ions are accelerated radially outward at steep angles ($30^\circ\text{–}90^\circ$), broadening the angular tail (`95%` and `90%` divergence).

---

## 3. Implemented Solution: Two-Region Boltzmann Electron Fluid (`boltzmann_plume = True`)

In a real gridded ion thruster, a hollow cathode neutralizer acts as a **space-charge-limited electron reservoir** coupled to a grounded far-field ($V_\infty = 0\text{ V}$), maintaining a trapped electron cloud inside the plume so that $n_e \approx n_i$ locally. PY-BEMCS implements this via the **Two-Region Boltzmann Electron Fluid** (`boltzmann_plume = True`):

1. **Disabling Kinetic Neutralizer Macroparticles ([`step_electrons`](../physics/step/electrons.py#L96-L97)):**
   - When `boltzmann_plume = True`, `num_e_neut = 0` so kinetic neutralizer electrons are not injected, eliminating $\omega_{pe}\Delta t$ stiffness and artificial $m_e$ mass-ratio artifacts in the plume.

2. **Centerline Saddle-Point Evaluation ([`physics/step/probes.py`](../physics/step/probes.py#L8-L44)):**
   - `compute_centerline_saddle_location_and_potential(sim, grids)` evaluates the true axial potential minimum $V_{\text{saddle}} = \min_x V(x, y_c)$ and its axial coordinate $x_{\text{saddle}}$ along the first aperture centerline (`hole_centers[0]`), searching from `grid_x_ends[0]` when `len(grids) >= 2`.
   - In [`PoissonMixin._prepare_plume_boltzmann_ctx`](../physics/mixins/poisson.py#L165-L170), $x_{\text{saddle}}$ is clamped to `x_saddle >= grid_x_starts[-1]` in multi-grid optics so plume electrons never leak upstream of the accel grid.

3. **Two-Region Spatial Split & Grounded Right Boundary ([`PoissonMixin._prepare_plume_boltzmann_ctx`](../physics/mixins/poisson.py#L152-L192), [`poisson_cpu.py`](../physics/mixins/poisson_cpu.py#L43-L61), [`poisson_gpu.py`](../physics/mixins/poisson_gpu.py#L43-L61)):**
   - **Grounded Right Boundary:** Enabling `boltzmann_plume` sets `self.plume_dirichlet_right = True` and rebuilds the sparse Laplacian matrix so the right boundary ($x = L_x$) is a **Dirichlet boundary** fixed at $V(L_x) = V_{\text{plume,ref}}$ (default $0.0\text{ V}$).
   - **Upstream Region (`~plume_mask`, $x < x_{\text{saddle}}$):** Retains the upstream Boltzmann relation anchored to $V_{\text{plasma}}$, $T_{e,\text{up}}$, and $n_0$:
     $$\rho_{e,\text{up}}(x, y) = -q \, n_0 \exp\!\left(\frac{\min(V(x,y), V_{\text{plasma}}) - V_{\text{plasma}}}{T_{e,\text{up}}}\right)$$
   - **Downstream Plume Region (`plume_mask`, $(x \ge x_{\text{saddle}}) \land \neg \text{isBound}$):** Applies the plume Boltzmann electron fluid anchored to $V_{\text{plume,ref}}$ and $T_{e,\text{plume}} = \max(T_e, 0.1\text{ eV})$:
     $$\rho_{e,\text{plume}}(x, y) = -q \, n_{e,\text{ref}} \exp\!\left(\frac{\min(V(x,y), V_{\text{plume,ref}}) - V_{\text{plume,ref}}}{T_{e,\text{plume}}}\right)$$
   - **Plume Reference Density ($n_{e,\text{ref}}$):** Sampled strictly downstream of the final grid exit (`(self.X > x_exit) & (~self.isBound)`) as the **95th percentile** of positive ion charge density $\rho / q$, preventing the compressed beam waist inside the accel aperture from inflating $n_{e,\text{ref}}$.
   - **Self-Consistent Screening:** Plume electrons naturally screen the downstream half of the accel aperture up to the electrostatic barrier ($x_{\text{saddle}}$) whenever $V_{\text{saddle}}$ approaches $0\text{ V}$, while remaining exponentially suppressed when the barrier is strongly negative.

4. **Nonlinear Poisson Stability Clamping ([`poisson_cpu.py`](../physics/mixins/poisson_cpu.py#L32-L37)):**
   - Asymmetric potential-update clamping uses `te_val = min(Te_up, Te_plume)` (`up_limit = min(1.5 * te_val, 15.0)`, `down_limit = min(3.0 * te_val, 20.0)`) together with Anderson acceleration and backtracking so the two-region exponential source converges smoothly across high densities.

---

## Summary Table

| Aspect | Kinetic Flux-Matched (`boltzmann_plume = False`, `neut_match_ion = True`) | Implemented Two-Region Boltzmann (`boltzmann_plume = True`) |
| :--- | :--- | :--- |
| **Plume electron model** | Kinetic macroparticles injected at $I_{e,\text{inj}} = I_{i,\text{exit}}$ | Analytic Boltzmann fluid anchored at $x \ge x_{\text{saddle}}$ (`num_e_neut = 0`) |
| **Reference / Right BC ($x = L_x$)** | Floating Neumann $\partial V/\partial x = 0$; absorbs all $e^-$ | Grounded Dirichlet $V(L_x) = V_{\text{plume,ref}}$ (default $0\text{ V}$) |
| **Plume $n_e / n_i$** | $\sim v_i / v_{e,\text{th}} \ll 1$ (under-neutralized) | Self-consistent quasi-neutrality ($n_{e,\text{ref}}$ from 95th-percentile downstream $\rho/q$) |
| **High-$n_0$ divergence** | Virtual anode + over-perveant meniscus; `current_div` at `x_exit_last` unaffected | Eliminates virtual-anode flare downstream; over-perveant meniscus governs `x_exit_last` |
