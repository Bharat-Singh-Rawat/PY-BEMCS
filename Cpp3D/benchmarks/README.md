# Benchmark: Beamlet Divergence vs Perveance (Aston 1977)

This benchmark compares the 3D PIC code with measured beamlet divergence of a two-grid ion optics system, as a function of normalized perveance per hole.

![Divergence vs perveance](results/divergence_vs_perveance.png)

## Reference data

G. Aston, "Ion Beam Divergence Characteristics of Two-Grid Accelerator Systems," in P. J. Wilbur, *Mercury Ion Thruster Research – 1977*, NASA CR-135317, Colorado State University, Dec. 1977, pp. 1–41 and Appendix I (pp. 154–160). [NTRS PDF](https://ntrs.nasa.gov/api/citations/19780007224/downloads/19780007224.pdf). The journal version is Aston, Kaufman & Wilbur, *AIAA J.* 16(5):516–524, 1978.

- **Data used:** the xenon rows of Appendix I (report p. 159–160), transcribed into [`aston1977_divergence.csv`](aston1977_divergence.csv). These are tabulated values, not values read off a plot.
- **Divergence α:** the half-angle of the cone containing 95% of the beam current. It was measured with a Faraday probe rake 16.7 cm downstream of a 19-hole grid set, as α = arctan[(R₉₅ − R_B)/16.7 cm]. Quoted repeatability is ±0.5°, and absolute accuracy is better than ±1°.
- **Normalized perveance per hole:** NPPH = (J_B / V_T^1.5)(ℓ_e / d_s)², where J_B is the current per hole and ℓ_e = √(ℓ_g² + d_s²/4). The screen thickness is not included in ℓ_e.
- **Gas correction:** for gases other than argon, the report multiplies NPPH by √(M/M_Ar) (report p. 39, Fig. 19). The xenon NPPH values in the table carry this correction, so they are argon-equivalent. The plot therefore uses argon-equivalent NPPH. Raw xenon NPPH is also listed in the results CSV.

## Geometry and operating point

| Parameter | Value |
|---|---|
| Screen hole diameter d_s | 2.06 mm |
| Accel hole diameter d_a | 1.32 mm (d_a/d_s = 0.642) |
| Screen thickness t_s | 0.381 mm (0.185 d_s) |
| Accel thickness t_a | 0.762 mm (0.370 d_s) |
| Grid gap ℓ_g | 1.018 mm (0.494 d_s) |
| Hole pitch | 2.54 mm |
| Total voltage V_T | 1100 V |
| Net/total voltage ratio R | 0.7 (beam 770 V, accel −330 V) |
| Discharge voltage V_D | 40 V |
| Propellant | Xe |

## Simulation setup

[`perveance_sweep.cpp`](perveance_sweep.cpp) runs one aperture in a square cell, with side equal to the hole pitch.

**Domain and boundaries**
- The x/y faces are symmetry planes: zero normal field and specular particle reflection. The cell therefore represents an infinite periodic array.
- The plasma face sits 0.5 mm upstream of the screen grid, and there is a 5 mm drift region after the accel grid.
- The z = L_z face is held at 0 V.
- Cells are 0.0508 mm (d_s/40.6), and the time step is 1 ns.

**Plasma and particles**
- Upstream electrons are a Boltzmann fluid with T_e = 5 eV. The plasma potential is screen + V_D, i.e. anode potential.
- Ions enter at the Bohm speed over the whole upstream cross-section, with T_i = 0.1 eV.
- The current per hole is set by the plasma density n₀, swept from 4×10¹⁶ to 4.6×10¹⁷ m⁻³.
- Downstream of the accel grid, the beam is neutralized by a Boltzmann plume-electron fluid (T_e = 2 eV, reference 0 V). Its density is set automatically to the mean ion density in the last 10% of the domain. In the experiment a neutralized beam was measured; without this fluid, space charge in the drift region would add tens of volts of defocusing potential.
- There are no charge-exchange collisions (neutral density 0), so only primary-ion divergence is measured. Erosion is negligible (accelFactor = 1).

**Measurements**
- Each run has 800 warm-up steps, then 600 sampling steps.
- Every primary ion that crosses a plane 0.5 mm before z = L_z contributes its angle atan(v⊥/v_z) and its macro-weight.
- α₉₅ is the angle that contains 95% of that current.
- The current per hole is the total crossing charge divided by the sampling time.
- The ion current that strikes the accel grid is recorded separately.

## Results

[`results/aston1977_xe_baseline.csv`](results/aston1977_xe_baseline.csv)

| n₀ (m⁻³) | Current per hole (µA) | NPPH, Ar-eq. (nA/V^1.5) | α₉₅ simulated | α measured (V_D = 40 V) | Accel impingement (µA) |
|---|---|---|---|---|---|
| 4.0e16 | 27.7 | 0.68 | 19.7° | 19.9° at 0.631 | — |
| 7.0e16 | 47.9 | 1.18 | 17.8° | 17.0° at 1.260 | 0 |
| 1.0e17 | 67.2 | 1.65 | 10.3° | ≈14.2° (interp.) | — |
| 1.3e17 | 85.7 | 2.10 | 9.4° | ≈11.6° (interp.) | 0 |
| 1.6e17 | 103.2 | 2.53 | 9.6° | 10.9° at 2.522 | — |
| 1.9e17 | 119.2 | 2.93 | 10.3° | ≈11.6° (interp.) | 0.03 |
| 2.2e17 | 128.7 | 3.16 | 10.9° | 11.9° at 3.132 | 4.7 |
| 2.5e17 | 125.5 | 3.08 | 11.5° | | 20.8 |
| 2.8e17 – 4.6e17 | 116 → 96 | 2.85 → 2.36 | 11.8° → 13.8° | | up to 118 |

"—": not recorded in the first sweep; the diagnostic was added afterwards.

### Agreement

1. **Low perveance:** at NPPH ≤ 1.2 the simulation is within the ±1° accuracy of the measurement (19.7° vs 19.9°, 17.8° vs 17.0°).
2. **Optimum perveance:** the simulated minimum divergence falls at NPPH ≈ 2.1–2.5. The measured minimum is at 2.52.
3. **Perveance limit:** the extracted current peaks at NPPH ≈ 3.16 (129 µA per hole, 47% of the Child-Langmuir limit for this geometry). The measurements end at NPPH 3.36.
   - Above this plasma density, the current falls and the accel grid collects ions directly: 4.7 µA at the peak, 21 µA just past it, and 118 µA (more than the beam itself) at the highest density.
   - This is the physical over-perveance (direct impingement) limit. Those points are shown as open squares.

### Differences

Between NPPH 1.6 and 3.0, the simulated divergence is 1–4° below the measurement. The simulated curve also drops earlier: 10.3° at NPPH 1.65, where the measurement interpolates to about 14°. Known contributors:

- **Near field vs far field:** the simulation samples each ion's angle 5 mm downstream of a single periodic aperture. The experiment measured the far field of 19 holes 16.7 cm away. That includes edge holes with asymmetric neighbours, charge-exchange ions, and any residual space charge of an imperfectly neutralized beam.
- **Unknown discharge conditions:** the report does not give electron or ion temperatures. The values used here (T_e = 5 eV, T_i = 0.1 eV) set the sheath and the transverse temperature of the beam.
- **Precedent:** Perales et al., IEPC-2019-491, compared a single-aperture 3D hybrid-PIC code with the same Aston data. They found the same pattern: the perveance of minimum divergence matched, but the absolute divergence was lower than measured.

### Not yet done

- Sensitivity of α₉₅ to T_e (3 vs 5 eV), cell size (d_s/40 vs d_s/60) and the sampling plane position.
- Argon cases from the same report (R = 0.5, 0.7 and 0.9, and gaps ℓ_g/d_s from 0.247 to 1.0). These test the effect of the voltage ratio and need a configurable ion mass.

## Reproducing

```bash
cmake -S Cpp3D -B build -DBUILD_GUI=OFF
cmake --build build -j
# one CSV row per plasma density (each point takes a few minutes on 8 threads)
OMP_NUM_THREADS=8 ./build/perveance_sweep 4e16 7e16 1e17 1.3e17 1.6e17 1.9e17 2.2e17 2.5e17 > sweep.csv
python3 Cpp3D/benchmarks/plot_perveance.py sweep.csv -o divergence_vs_perveance.png
```

Options (`--lg`, `--R`, `--VT`, `--VD`, `--Te`, `--dx`, `--warm`, `--steps`) are documented at the top of [`perveance_sweep.cpp`](perveance_sweep.cpp). Each point takes roughly 3–8 minutes on 8 threads.
