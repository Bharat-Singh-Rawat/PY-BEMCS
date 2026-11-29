<p align="center">
  <img src="https://raw.githubusercontent.com/Bharat-Singh-Rawat/PY-BEMCS/main/Cpp3D/docs/media/nstar_erosion.gif" alt="NSTAR accelerator-grid pits and grooves" width="860">
</p>

**PYBEMCS-3D 2.0** is a major update of the 3D ion-optics code: new analytic surface physics, a calibrated grid-erosion benchmark against NASA's NSTAR life tests, CAD import that drives the solver, a responsive GUI, a 28-page physics manual, and for the first time a **Windows installer**.

## Download

| Platform | File | How to run |
|---|---|---|
| **Windows 10/11 (64-bit)** | `PYBEMCS-3D_v2.0.0-windows-x64-setup.exe` | Run the installer; start PYBEMCS-3D from the Start menu or desktop icon. |
| **Linux (x86-64)** | `PYBEMCS-3D_v2.0.0-linux-x86_64.AppImage` | `chmod +x PYBEMCS-3D_v2.0.0-linux-x86_64.AppImage && ./PYBEMCS-3D_v2.0.0-linux-x86_64.AppImage` |

Qt 6, VTK 9 and OpenCASCADE are bundled; nothing else to install. To build from source, see [`Cpp3D/README.md`](https://github.com/Bharat-Singh-Rawat/PY-BEMCS/blob/main/Cpp3D/README.md).

## Highlights

### Validated against NASA's NSTAR life tests
The accelerator grid's **pits-and-grooves** erosion is simulated on the NSTAR aperture lattice at full power and calibrated against the 8,200 h Life Demonstration Test: pit rate **27.5 vs 25.5 µm/khr**, groove **6.3 vs 5.4 µm/khr**, accel impingement **0.27% vs 0.28%**. The simulations show that the pits are made by charge-exchange ions returning from the far plume. Each run takes about 1.3 h on an 8-core laptop. Divergence vs perveance is also benchmarked against Aston (1977).

### New surface physics
- **Sputtering with incidence angle:** Eckstein formula with NASA's Yim (2017) xenon fits, Yamamura–Tawara (1996) for any ion/target, Wei and Yamamura angular factors; angle from the local surface normal.
- **Grid materials:** molybdenum, graphite, titanium (sputter constants, atom density, electron emission, thermal properties).
- **Secondary electrons:** measured ion-induced yields / Baragiola, Vaughan electron-induced emission, Chung–Everhart energies.

### Solver and accuracy
- Fixed field boundary conditions, solver convergence and physics units.
- **Fixed runaway ions:** the plume-electron density cap could produce ~10⁹ V/m field spikes.
- Space-charge neutralization (floating plume) and a separate downstream neutral density.
- Per-particle weights and charge-exchange particle splitting for low-noise erosion statistics.

### CAD import that drives the simulation
- Import STEP geometry, **click bodies, faces or edges** to set electrode potentials or the particle emitter.
- Import only a section of a large grid set (box, beam-axis range, rotation) — e.g. the ORIS ion source demo.

### GUI
- The simulation runs on a background thread: the window stays responsive and Pause acts within one step.
- macOS-style theme and smoother 3D rendering; selectors for material, sputter and emission models.
- About dialog with credits, licence and citation; PY-BEMCS icon.

### Documentation
- **[PYBEMCS-3D Physics Manual](https://github.com/Bharat-Singh-Rawat/PY-BEMCS/blob/main/docs/PYBEMCS-3D_Physics_Manual.pdf)** (28 pages): every model with equations, sources, defaults, validation tests and limitations.
- 20 physics validation tests (115 checks) run on every build.

## Known limitations
- Xenon only (ion mass and charge-exchange cross-section); doubly charged ions are not modelled.
- In the NSTAR benchmark the aperture walls erode 33% faster than measured.
- The Windows build uses MSVC with OpenMP 3.1 (`/openmp:llvm`); the Linux AppImage is built on Ubuntu 22.04 and targets current x86-64 distributions.

## Citation
Rawat, B. S. and Magrin, N., *Python Beam Extraction and Monte Carlo Simulator (PY-BEMCS)*, GitHub (2026), https://github.com/Bharat-Singh-Rawat/PY-BEMCS

Licensed under CC BY-NC 4.0 (non-commercial research and teaching).
