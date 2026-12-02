# Analysis: High-Density Plume Behavior, Neutralization Mechanics, and Electron Injection

## Executive Summary

When running high-density sweeps with neutralizer electron injection set to match the transmitted ion current (`neut_match_ion = True`, i.e., $I_{e,\text{inj}} = I_{i,\text{exit}}$), beam divergence remains virtually unchanged for **two coupled reasons**:
1. **Flux-matching is not density-matching ($n_e \ll n_i$):** Because electrons are injected isotropically at thermal speed $v_{e,\text{th}} \gg v_i$ near or at the open, absorbing right boundary ($x = L_x$), half of the injected electrons leave the domain immediately ($v_{ex} > 0$) and the remaining half traverse the plume much faster than the ions, resulting in an electron space-charge density roughly $v_i / v_{e,\text{th}}$ ($\sim 3\text{–}30\times$) lower than the ion density.
2. **Divergence is evaluated at the accel grid exit (`x_exit_last`):** The primary sweep metric (`current_div`) is measured immediately at the downstream face of the accelerator grid, upstream of the neutralizer injection plane and behind the $-180\text{ V}$ accel potential barrier that repels neutralizer electrons.

At high plasma densities ($n_0 \gtrsim 5 \times 10^{17}\text{–}10^{19}\text{ m}^{-3}$), high divergence is driven by **over-perveant meniscus flattening/bulging** inside the extraction gap and **virtual anode formation** in the unneutralized downstream plume (exacerbated by the floating Neumann $\partial V / \partial x = 0$ boundary at $x = L_x$).

---

## 1. How Electrons and Ions Interact in PY-BEMCS

PY-BEMCS models electrons using **two separate, simultaneous mechanisms** that couple to ions solely through the electrostatic Poisson equation ($\nabla^2 V = -\rho / \varepsilon_0$):

### 1.1 Global Boltzmann Electron Fluid (Implicit in Poisson)
In [`PoissonCPUMixin._recalc_poisson_cpu`](../physics/mixins/poisson_cpu.py#L40-L43) and [`PoissonGPUMixin._recalc_poisson_gpu`](../physics/mixins/poisson_gpu.py#L43-L45), an analytic Boltzmann electron charge density is added at **every** non-Dirichlet cell in the domain (`rhs_rho_mask`), including the optics gap and downstream plume:
$$\rho_{e,\text{Boltz}}(x, y) = -q \, n_0 \exp\!\left(\frac{\min(V(x,y), V_{\text{plasma}}) - V_{\text{plasma}}}{T_{e,\text{up}}}\right)$$
- **Upstream chamber ($V \approx V_{\text{plasma}}$):** $\rho_{e,\text{Boltz}} \approx -q n_0$, neutralizing the injected upstream ions and forming the plasma meniscus.
- **Optics & normal plume ($V \ll V_{\text{plasma}}$):** Since $V_{\text{plasma}} = V_s + \Delta V_{\text{offset}}$ (e.g., $1126\text{ V}$ in [`configNSTAR.json`](../configurations/configNSTAR.json)), at $V_{\text{plume}} \sim 0\text{ V}$ the exponent is $-1126 / 4.3 \approx -262$, so $\rho_{e,\text{Boltz}} \approx 0$.
- **Virtual anode interaction:** Because there is no spatial mask restricting $\rho_{e,\text{Boltz}}$ to $x < x_{\text{screen}}$, if an unneutralized plume ever rises toward $V_{\text{plasma}}$, the upstream Boltzmann fluid turns on inside the plume and artificially clamps $V_{\text{plume}}$ near $V_{\text{plasma}}$.

### 1.2 Kinetic Electron Macroparticles
Kinetic electrons enter from three sources:
1. **Neutralizer injection** ([`step_electrons`](../physics/step/electrons.py#L96-L151))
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

## 3. Most Physical Solution for Electron Injection and Plume Neutralization

In a real gridded ion thruster, a hollow cathode neutralizer is **not** a fixed-current emitter set to $I_i$; it is a **space-charge-limited electron reservoir** coupled to a grounded far-field ($V_\infty = 0\text{ V}$). In steady state, the *net* current escaping to infinity equals $I_i$, while a much larger trapped electron population refluxes inside the positive plume potential well ($V_{\text{plume}} \sim +5\text{ to }+20\text{ V}$) so that $n_e \approx n_i$ locally.

Below are the three most physical modeling approaches, ranked by suitability for PY-BEMCS:

### Option A: Two-Region Boltzmann Electron Fluid (Recommended Hybrid PIC-Fluid Standard)
This is the standard approach in dedicated ion-optics codes (`CEX2D`, `ffx`, `COLISEUM`):
- **Upstream ($x \le x_{\text{accel,mid}}$):** Keep the existing Boltzmann relation anchored to $V_{\text{plasma}}$, $T_{e,\text{up}}$, and $n_0$.
- **Downstream Plume ($x > x_{\text{accel,exit}}$):** Apply a separate **plume Boltzmann electron model** anchored to a grounded/floating plume reference potential $V_{\text{plume,ref}}$ (typically $0\text{ to }+15\text{ V}$, or solved from $I_e = I_i$ current balance) and neutralizer temperature $T_{e,\text{plume}}$:
  $$n_{e,\text{plume}}(x, y) = n_{e,\text{ref}} \exp\!\left(\frac{V(x, y) - V_{\text{plume,ref}}}{T_{e,\text{plume}}}\right)$$
  combined with a grounded right boundary $V(L_x) = 0\text{ V}$ (or far-field Robin/Boltzmann BC).
- **Why it is ideal:**
  - Eliminates electron time-scale stiffness ($\omega_{pe} \Delta t$ and artificial $m_e$ mass-ratio artifacts).
  - Guarantees physical quasi-neutrality ($n_e \approx n_i$) and realistic plume potential ($V_{\text{plume}} \sim +5\text{–}20\text{ V}$) across all densities ($10^{15}\text{–}10^{19}\text{ m}^{-3}$).
  - Properly restores the accel-to-plume decelerating lens ($-180\text{ V} \to 0\text{ V}$) without virtual-anode blow-up.

### Option B: Fully Kinetic Neutralizer with Grounded Far-Field + Trapped-Electron Refluxing
If retaining fully kinetic electron macroparticles in [`step_electrons`](../physics/step/electrons.py):
1. **Anchor the plume potential:** Replace the floating Neumann BC at $x = L_x$ with a grounded Dirichlet BC ($V(L_x) = 0\text{ V}$, or $V = V_{\text{ref}}$) so the plume has a physical ground reference.
2. **Reflect trapped electrons at $x = L_x$:** Instead of deleting every electron that crosses $x > L_x$, reflect electrons whose axial kinetic energy is below the ambipolar barrier ($\frac{1}{2} m_e v_x^2 < q \max(V(L_x) - V_\infty, 0)$), and only absorb high-energy tail electrons that can escape to infinity. This creates the physical trapped electron cloud without requiring excessive injection rates.
3. **Space-charge-limited / quasi-neutrality injection inside the plume:** Inject electrons downstream of the accel grid (e.g., `neut_mid_plume = True` or $x_{\text{neut}} \approx x_{\text{exit}} + 0.5\text{ mm}$) with a **half-Maxwellian** directed upstream/across the beam, and modulate the injection rate based on local charge deficit ($n_i - n_e$) or cathode potential ($V(x_{\text{neut}}) > V_{\text{cath}}$) rather than capping at $I_{e,\text{inj}} = I_i$.
4. **Resolve electron timescales:** Solve Poisson every step (`iteration % 1 == 0`) and remove or raise the `n_sub <= 50` cap when kinetic plume neutralization is active.

### Option C: Immediate Flux-Scaled Injection Workaround (No Solver/BC Changes)
If testing strictly within the existing kinetic injection framework without changing Poisson BCs or adding refluxing:
- Inject inside the plume (`neut_mid_plume = True`) rather than at `x = Lx` (`neut_x = 10.0`).
- Scale the injected electron count by the velocity ratio so that single-pass electron density approaches ion density:
  $$N_{e,\text{inj}} \approx N_{i,\text{transmitted}} \cdot \frac{v_{e,\text{th}}}{v_i}$$
  *(Note: Without a grounded $V(L_x) = 0\text{ V}$ boundary, over-injecting electrons with a floating Neumann BC risks swinging $V_{\text{plume}}$ strongly negative into a virtual cathode, so this must be paired with either $V(L_x) = 0\text{ V}$ or feedback clamping.)*

---

## Summary Table

| Aspect | Current Behavior (`neut_match_ion = True`) | Physical Reality |
| :--- | :--- | :--- |
| **Injection rate** | $I_{e,\text{inj}} = I_{i,\text{exit}}$ | SCL emission; net escaping $I_e = I_i$, trapped $n_e \approx n_i$ |
| **Injection location** | $0.9(L_x - x_{\text{exit}})$ or clamped to $x = L_x$ | Plume/cathode region with grounded far-field ($V_\infty = 0\text{ V}$) |
| **Right boundary ($x = L_x$)** | Neumann $\partial V/\partial x = 0$; absorbs all $e^-$ | Grounded reference + traps low-energy $e^-$ in ambipolar well |
| **Plume $n_e / n_i$** | $\sim v_i / v_{e,\text{th}} \ll 1$ (under-neutralized) | $\approx 1$ (quasi-neutral, $V_{\text{plume}} \sim +5\text{–}20\text{ V}$) |
| **High-$n_0$ divergence** | Virtual anode + over-perveant meniscus; `current_div` at `x_exit_last` unaffected | Over-perveant meniscus dominates `x_exit_last`; neutralized plume prevents virtual-anode flare |

---

## 4. Implemented Refinements (Two-Region Boltzmann Plume & Saddle-Point Probe)

1. **Centerline Saddle-Point Evaluation ([`physics/step/probes.py`](../physics/step/probes.py), [`physics/mixins/domain.py`](../physics/mixins/domain.py)):**
   - Replaced the fixed Grid-2 axial midpoint probe with `compute_centerline_saddle_location_and_potential(sim, grids)` / `compute_centerline_saddle_potential(sim, grids)`, which evaluates the true axial minimum $\min_x V(x, y_c)$ and its axial coordinate $x_{\text{saddle}}$ along the first aperture centerline (`hole_centers[0]`) starting from `grid_x_ends[0]` (when `len(grids) >= 2`).
2. **Saddle-Anchored Boltzmann Plume Region ([`PoissonMixin._prepare_plume_boltzmann_ctx`](../physics/mixins/poisson.py)):**
   - Updated `plume_mask` from `(self.X > x_exit) & (~self.isBound)` to `(self.X >= x_saddle) & (~self.isBound)` (clamped to `x_saddle >= grid_x_starts[-1]` in multi-grid optics so plume electrons never leak upstream of the accel grid).
   - Downstream plume electrons now naturally screen the downstream half of the accel aperture up to the electrostatic barrier (`x_saddle`) whenever $V_{\text{saddle}}$ approaches $0\text{ V}$, while remaining exponentially suppressed ($\exp((V - V_{\text{plume,ref}})/T_e) \approx 0$) when the barrier is strongly negative.
   - Reference density `n_e_plume_ref` continues to be sampled strictly downstream of `x_exit` (`(self.X > x_exit) & (~self.isBound)`) so the compressed beam waist inside the aperture does not inflate the plume reference density.
