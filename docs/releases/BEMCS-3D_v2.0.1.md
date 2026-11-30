**PYBEMCS-3D 2.0.1** fixes the particle neutralizer so its electrons mix with the beam, and makes the sputtering and thermal maps update during a run. The default physics (neutralizer off) is unchanged from 2.0.0, so the NSTAR benchmark results still apply.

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
  - **Match beam current:** particle electrons are emitted at the extracted beam current (net ion flux through the last grid's exit plane), as a real neutralizer does, so they appear as soon as the beam leaves the grids. Emission stops while the plume already holds more electron than ion charge (space-charge limit). They neutralise about 90-100% of the downstream ion charge.
  - **Fixed rate:** a fixed number of macro-electrons per step, as in 2.0.0.
- With a particle neutralizer, the downstream boundary floats and the plume fluid is switched off, so the beam is not neutralised twice. Set the mode before **Build Domain**; the log warns if you change it afterwards.
- By default (**Z position** = Auto) electrons are emitted along the beam, at the positions of the beam ions downstream of the grids. The simulated electrons are m_Xe/100, about 2400 times heavier than real ones and slower than the beam ions; emitted on a single plane they piled up there and spread evenly over the cell instead of following the beam, which real electrons do within a few nanoseconds. An explicit Z emits on that plane, into the beam (Radius = Auto) or uniformly over the given radius. Values outside the domain are clamped, and the log reports the placement.
- Neutralizer electron temperature now defaults to 2 eV (neutralizer plumes are 1-3 eV; same as the plume-fluid default).
- 3D view: ions and electrons are sampled at the same rate, so the drawn green/blue ratio matches the real one, and electrons are drawn as smaller dots in their own layer so they show inside the beam instead of covering it.

### Sputtering and thermal maps update during a run
In 2.0.0 the sputtering and temperature docks looked frozen. Damage was coloured on a fixed 0–1 scale, but at Accel. Factor 1 a session reaches only about 1e-13 of a cell. The temperature slice was hidden behind the electrodes, and both docks looked at the outer side face instead of the aperture where the ions hit.
- The electrode surface is now coloured directly: damage on a log scale (4 decades below the current peak), temperature as the rise above ambient, each with a colour bar in physical units.
- A status line shows the step, the peak value and the grid time per step, with a half-section camera looking through the aperture.
- To see real wear and heating in a short session, raise **Accel. Factor** (1e9–1e12); the tooltip and log explain this. The physics models are unchanged.

### About dialog version
The About dialog showed version 1.0.0 in 2.0.0. The version now comes from the build (the release tag in CI).

New physics tests: neutralizer placement and clamping; current-balanced neutralizer (emission before the beam reaches the far face, charge balance, concentration on the beam, no backstreaming).

## Citation
Rawat, B. S. and Magrin, N., *Python Beam Extraction and Monte Carlo Simulator (PY-BEMCS)*, GitHub (2026), https://github.com/Bharat-Singh-Rawat/PY-BEMCS

Licensed under CC BY-NC 4.0 (non-commercial research and teaching).
