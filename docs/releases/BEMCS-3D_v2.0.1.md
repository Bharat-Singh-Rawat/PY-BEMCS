**PYBEMCS-3D 2.0.1** fixes the particle neutralizer so its electrons mix with the beam. The default physics (neutralizer off) is unchanged from 2.0.0, so the NSTAR benchmark results still apply.

## Download

| Platform | File | How to run |
|---|---|---|
| **Windows 10/11 (64-bit)** | `PYBEMCS-3D_v2.0.1-windows-x64-setup.exe` | Run the installer; start PYBEMCS-3D from the Start menu or desktop icon. |
| **Linux (x86-64)** | `PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage` | `chmod +x PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage && ./PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage` |

Qt 6, VTK 9 and OpenCASCADE are bundled; nothing else to install. To build from source, see [`Cpp3D/README.md`](https://github.com/Bharat-Singh-Rawat/PY-BEMCS/blob/main/Cpp3D/README.md).

## Fixes

### Neutralizer electrons now mix with the beam
In 2.0.0, neutralizer electrons never reached the beam:
- They were injected at a fixed z = 9 mm, r = 3 mm. With Lz below 9 mm every electron started outside the domain; in longer domains they could start inside or upstream of the grids.
- The downstream face was held at 0 V, so the accel grid's field filled the whole plume (about 50 V/mm in the default domain) and swept the electrons out within a few nanoseconds.

Changes:
- New **Mode** selector in the Neutralizer section:
  - **Off (plume fluid):** the default, unchanged from 2.0.0. Downstream electrons are a Boltzmann fluid and are not drawn as particles.
  - **Match beam current:** particle electrons are emitted at the beam-ion current leaving the domain, as a real neutralizer does. They drift upstream into the beam and neutralise about 90% of the downstream ion charge.
  - **Fixed rate:** a fixed number of macro-electrons per step, as in 2.0.0.
- With a particle neutralizer, the downstream boundary floats and the plume fluid is switched off, so the beam is not neutralised twice. Set the mode before **Build Domain**; the log warns if you change it afterwards.
- The injection plane defaults to 90% of the way from the last grid's exit face to the downstream boundary, and the radius to the domain half-width. New **Z position** and **Radius** controls (0 = Auto). Values outside the domain are clamped, and the log reports the placement.

### About dialog version
The About dialog showed version 1.0.0 in 2.0.0. The version now comes from the build (the release tag in CI).

New physics tests: neutralizer placement and clamping; current-balanced neutralizer mixing with the beam.

## Citation
Rawat, B. S. and Magrin, N., *Python Beam Extraction and Monte Carlo Simulator (PY-BEMCS)*, GitHub (2026), https://github.com/Bharat-Singh-Rawat/PY-BEMCS

Licensed under CC BY-NC 4.0 (non-commercial research and teaching).
