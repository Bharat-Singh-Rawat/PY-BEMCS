**PYBEMCS-3D 2.0.1** fixes the particle neutralizer. The default physics is unchanged from 2.0.0, so the NSTAR benchmark results still apply.

## Download

| Platform | File | How to run |
|---|---|---|
| **Windows 10/11 (64-bit)** | `PYBEMCS-3D_v2.0.1-windows-x64-setup.exe` | Run the installer; start PYBEMCS-3D from the Start menu or desktop icon. |
| **Linux (x86-64)** | `PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage` | `chmod +x PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage && ./PYBEMCS-3D_v2.0.1-linux-x86_64.AppImage` |

Qt 6, VTK 9 and OpenCASCADE are bundled; nothing else to install. To build from source, see [`Cpp3D/README.md`](https://github.com/Bharat-Singh-Rawat/PY-BEMCS/blob/main/Cpp3D/README.md).

## Fixes

### Particle neutralizer
In 2.0.0 the neutralizer injected electrons at a fixed z = 9 mm and r = 3 mm, whatever the domain was. With Lz below 9 mm every electron started outside the domain and was deleted at once; in longer domains they could start inside or upstream of the grids. So the neutralizer electrons never appeared or never moved toward the beam.

- The injection plane now defaults to 90% of the way from the last grid's exit face to the downstream boundary, and the radius to the domain half-width.
- New **Z position** and **Radius** controls in the Neutralizer section (0 = Auto). Values outside the domain are clamped, and the log reports where the neutralizer is and any clamping when you build the domain.
- While the particle neutralizer runs, the Boltzmann plume-electron fluid is switched off, so the beam is not neutralised twice.
- The neutralizer stays off by default (rate 0); the default downstream electrons remain the Boltzmann plume fluid, which is not drawn as particles.

### About dialog version
The About dialog showed version 1.0.0 in 2.0.0. The version now comes from the build (the release tag in CI).

New physics test: neutralizer placement, clamping and plume hand-off.

## Citation
Rawat, B. S. and Magrin, N., *Python Beam Extraction and Monte Carlo Simulator (PY-BEMCS)*, GitHub (2026), https://github.com/Bharat-Singh-Rawat/PY-BEMCS

Licensed under CC BY-NC 4.0 (non-commercial research and teaching).
