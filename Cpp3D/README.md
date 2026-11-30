
# BEMCS-3D (Under development)

<p align="center"><img src="docs/media/gui_macos_style.png" alt="PYBEMCS-3D GUI" width="900"></p>

**3D Particle-In-Cell Beam Extraction & Monte Carlo Simulation**

There may be many issues related to 3D code that need to be fixed; this section is under an experimental phase.
A full 3D C++ extension of the PYBEMCS code for studying beam extraction and sputtering/erosion physics in ion thruster grids. Developed by Dr. Bharat Singh Rawat with Claude code.

---

## Simulation Demos

Rendered from the corrected 3D physics core (symmetry side walls, converged Poisson–Boltzmann field, CIC deposition, Miller CEX cross-section, physical-unit erosion). Geometry: screen grid +1650 V (1 mm thick, 1.0 mm hole radius), accel grid −350 V (1 mm thick, 0.6 mm hole radius), 1 mm gap, 3 × 3 × 10 mm unit cell, 50 µm cells.

<p align="center">
  <img src="docs/media/sputter_erosion_3d.gif" alt="3D beam extraction with sputter erosion" width="720"><br>
  <i>Beamlet extraction with charge-exchange sputter erosion (accelerated, accelFactor = 10¹³, neutral density 5 × 10¹⁹ m⁻³). Half-section cutaway, electrodes coloured by the fraction of each cell sputtered away; eroded cells are removed and the field is re-solved. Ends with an orbit around the eroded accel grid. <a href="docs/media/sputter_erosion_3d.mp4">Full-quality MP4</a>.</i>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/beam_extraction_side.gif" alt="Beamlet extraction, side cut" width="420"><br>
      <i>Cut through the aperture centre: potential (colour), equipotentials every 100 V, ions coloured by energy, CEX ions in magenta. Neutral density 1 × 10¹⁹ m⁻³.</i>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/beam_extraction_3d.gif" alt="Beamlet extraction, 3D view" width="420"><br>
      <i>3D view of the same run: the beamlet is focused through the screen aperture, crosses over near the accel grid and diverges downstream.</i>
    </td>
  </tr>
</table>

### Space-Charge Neutralization

<p align="center">
  <img src="docs/media/neutralization_3d.gif" alt="Beam with and without space-charge neutralization (3D)" width="720"><br>
  <i>3D half-section view: without neutralization (top) the beamlet spreads and slows; with neutralizing electrons (bottom, green: the plume electron cloud, drawn as markers sampled from the Boltzmann density) it stays narrow. <a href="docs/media/neutralization_3d.mp4">MP4</a>. Rendered with <a href="tools/render_comparison_vtk.py"><code>tools/render_comparison_vtk.py</code></a>.</i>
</p>

The same two runs as a cut through the beam axis, showing the potential:

<p align="center">
  <img src="docs/media/neutralization_comparison.gif" alt="Beam with and without space-charge neutralization" width="760"><br>
  <i>Isolated beamlet (8 × 8 × 20 mm domain, open downstream face), screen +800 V, accel −300 V. <b>Top:</b> no neutralizing electrons. The beam's own space charge raises the drift-region potential up to about 207 V above the accel grid, and the beamlet spreads (95% divergence 17.8°, rms radius 1.96 mm at z = 15–19 mm). <b>Bottom:</b> plume electrons (<code>plumeFloating</code>, global charge balance). The potential stays flat within about 12 V and the beam stays narrow (14.7°, 1.53 mm). <a href="docs/media/neutralization_comparison.mp4">MP4</a>.</i>
</p>

---

## Features

### Physics Engine
- **3D PIC Solver** — Full 3D electrostatic Particle-In-Cell with Boris particle pusher
- **Poisson Solver** — Jacobi-preconditioned Conjugate Gradient on a symmetric system, with Newton iteration for the Boltzmann electron fluid
- **Charge Exchange (CEX)** — Miller et al. (2002) cross section for Xe+ on Xe, evaluated at the physical ion energy
- **Sputtering/Erosion** — analytic yields with incidence angle: Eckstein formula with the Yim (2017, NASA) xenon fits (default), Yamamura–Tawara (1996) for any ion/target, Wei / Yamamura angular factors; Mo, graphite or Ti grids; damage counted in sputtered atoms per cell, with dynamic cell removal
- **Thermal Model** — implicit (unconditionally stable) 3D heat conduction, radiation from exposed faces, and ion impact heating
- **Secondary Electron Emission** — ion-induced (measured clean-surface yields or Baragiola), electron-induced (Vaughan), Chung–Everhart emission energies, cosine law
- **RF Co-Extraction** — Time-varying grid potentials for electron extraction studies

### Geometry & Meshing
- **STEP File Import** — Load CAD geometry via OpenCASCADE with configurable tessellation quality
- **Click to Select Bodies, Faces or Edges** — In the import dialog's 3D preview, click a solid, a CAD face or a CAD edge (e.g. an aperture rim) to select it; Ctrl/Shift+click adds to the selection and dragging still rotates the view. The list beside the preview stays in sync
- **Potentials and Emitters from CAD** — Give the selection a fixed potential (electrode) or mark it as the particle emitter; the domain is then built from the picked electrodes, as in the command-line ORIS example
- **Section Import** — Import only a box of a large grid set (with optional rotation to line the hole lattice up with the box), so a plate with thousands of holes meshes in seconds
- **Cut Plane Preview** — Clip the 3D preview along XZ, XY, or YZ planes to reveal and select internal/hidden faces
- **Assignment Colors** — Selection in yellow, positive potentials orange, negative blue, emitters purple
- **Automatic Voxelization** — Converts imported surface meshes to structured PIC grids
- **Built-in Multi-Aperture Grids** — Parametric grid optics with voltage, thickness, gap, radius, and chamfer
- **Meshing Controls** — Adjustable cell size, auto-sizing, refinement, and domain padding

### Visualization & GUI
- **VTK 3D Rendering** — Interactive 3D view with rotation, zoom, and pan
- **Smooth Electrode Surfaces** — Electrodes are drawn as a smoothed iso-surface of the voxel geometry, lit like brushed metal (three-point light kit), and tinted by sputter damage. The surface is rebuilt only when the geometry changes.
- **Cut Plane Visualization** — Half-section along X, Y or Z, shown as a closed, capped cut face
- **Particle Visualization** — Soft round splats sized in world units, in Apple system colours (ions blue, CEX ions pink, electrons green)
- **Field Slicing** — Potential and temperature on XY/XZ/YZ slices, with a perceptually uniform (viridis) colour map, contour lines and a colour range that eases instead of flickering
- **Smooth Rendering** — 8× multisampling + FXAA, depth peeling for correct transparency, orientation axes, animated (eased) camera transitions between the Front / Side / 3D presets
- **Real-Time Diagnostics** — Beam divergence, saddle point potential, mean energy, grid temperatures
- **Process Log Window** — Docked bottom panel with timestamped simulation messages
- **Sputtering & Thermal Maps** — Dedicated dock windows for sputtering damage and thermal contour visualization
- **Erosion Map (Accel Grid, Downstream)** — Live 2D heat-map of cumulative groove depth across the full (x, y) downstream face of the accel grid with a colorbar in μm; every column contributes, so the display is statistically much smoother than a 1D slice and doesn't need ions to land on a centre-line
- **Animated GIF Export** — Record simulation frames and export as animated GIF (File > Record GIF / Save GIF)
- **Dimensional Scaling** — 1x/10x/100x self-similar PIC scaling (lengths, voltages and temperatures / s; densities × s; dt / √s)
- **macOS-style UI** — Light theme with white rounded cards, system-blue accent, Inter font, segmented view control, Start/Pause button, thin scroll bars (`src/gui/Theme.*`)
- **Screenshot mode** — `PYBEMCS3D --screenshot out.png [steps]` builds the default domain, runs, saves a window capture and exits
- **Data Export** — CSV export of all particle positions, velocities, and energies

### Performance
- **OpenMP Parallelism** — All compute-heavy loops (field solve, particle push, thermal conduction)
- **Structure-of-Arrays** — Cache-friendly particle storage for optimal memory access
- **Configurable Batched Rendering** — Steps/Frame spinbox (1–500, default 10) controls physics steps per render frame; increase to advance the beam faster visually
- **Adaptive Rendering** — Particle sub-sampling for smooth visualization at high particle counts

---

## Dependencies

| Library | Version | Purpose | Required |
|---------|---------|---------|----------|
| **CMake** | >= 3.20 | Build system | Yes |
| **C++17 Compiler** | MSVC 2019+ / GCC 9+ / Clang 10+ | Compilation | Yes |
| **Eigen3** | >= 3.3 (or 5.x) | Linear algebra (header-only) | Yes |
| **Qt6** | >= 6.2 | GUI framework | Yes |
| **VTK** | >= 9.0 | 3D visualization | Optional (fallback OpenGL) |
| **OpenCASCADE** | >= 7.6 (7.9+ recommended) | STEP file import | Optional |
| **OpenMP** | Any | Parallel acceleration | Optional |

### Installing Dependencies on Windows (Conda — Recommended)

Using Miniforge/Conda is the fastest way to get all pre-built dependencies on Windows:

```powershell
# Install Miniforge (if not already installed)
winget install CondaForge.Miniforge3

# Create environment with all dependencies
conda create -n pybemcs3d python=3.11
conda activate pybemcs3d
conda install -c conda-forge eigen qt6-main vtk occt cmake ninja
```

You also need the MSVC compiler (Visual Studio Build Tools):
```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.22621 --quiet --wait"
```

### Installing Dependencies on Windows (vcpkg — Alternative)

```powershell
# Install vcpkg if you haven't already
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg
.\bootstrap-vcpkg.bat

# Install dependencies (compiles from source — can take 30+ minutes)
.\vcpkg install eigen3:x64-windows
.\vcpkg install "qtbase[widgets,opengl]:x64-windows"
.\vcpkg install vtk:x64-windows
.\vcpkg install opencascade:x64-windows
```

### Installing Dependencies on Ubuntu 24.04 (Tested)

> **Important — VTK on Ubuntu 24.04 is NOT usable with this project.**
> The archive ships `libvtk9-dev` compiled against **Qt5**, but this project requires **Qt6**. Trying to configure with system VTK fails with `INTERFACE_QT_MAJOR_VERSION of Qt5::Core does not agree with ... QT_MAJOR_VERSION ... determined for PYBEMCS3D`. You must supply a Qt6-compiled VTK. Two options below.

**Step 1 — Install everything except VTK via apt:**

```bash
sudo apt install -y cmake g++ libeigen3-dev \
    qt6-base-dev libqt6opengl6-dev \
    libocct-modeling-algorithms-dev libocct-data-exchange-dev
```

**Step 2 — Get a Qt6-compiled VTK. Pick one:**

**Option A — Conda (recommended, fastest):**
```bash
# Install Miniforge if you don't have conda
wget -q "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
$HOME/miniforge3/bin/conda init bash    # open a new shell afterwards

# Env with Qt6-based VTK
conda create -n pybemcs3d -c conda-forge -y vtk qt6-main
```
Every session: `conda activate pybemcs3d` before building or running.

**Option B — Build VTK from source against Qt6** (no conda needed; ~30-60 min compile):
```bash
cd ~ && git clone --branch v9.3.1 --depth 1 https://gitlab.kitware.com/vtk/vtk.git
cmake -S vtk -B vtk-build -DCMAKE_INSTALL_PREFIX=$HOME/vtk-install \
      -DVTK_GROUP_ENABLE_Qt=YES -DVTK_QT_VERSION=6 \
      -DCMAKE_BUILD_TYPE=Release
cmake --build vtk-build -j$(nproc)
cmake --install vtk-build
```
The install lands in `$HOME/vtk-install`.

> **Gotcha: `paraview` conflicts with `libvtk9-dev`.** If you ever install the Ubuntu `libvtk9-dev` anyway, apt will refuse because `python3-paraview` pins a different `python3-vtk9`. Solutions: `sudo apt install --no-install-recommends libvtk9-dev libvtk9-qt-dev`, or temporarily `sudo apt remove python3-paraview paraview` and reinstall after. **But note:** `libvtk9-dev` is Qt5 on Ubuntu 24.04 and still won't build this project — it's not a shortcut.

### Installing Dependencies on macOS (Homebrew)

```bash
brew install cmake eigen qt@6 vtk opencascade
```

---

## Building

> **Common pitfall.** `cmake ..` (configure) and `cmake --build .` (build) are **two separate commands** — do not combine them with `--build` in the configure line. `cmake` will reject `-j$(nproc)` there with `Unknown argument -j12`.

### Full Build on Ubuntu (Tested)

**With conda (Option A from above):**
```bash
conda activate pybemcs3d
cd Cpp3D && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
         -DUSE_VTK=ON -DUSE_OCCT=ON -DUSE_OPENMP=ON
cmake --build . -j$(nproc)
```

**With VTK built from source in `$HOME/vtk-install` (Option B from above):**
```bash
cd Cpp3D && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DVTK_DIR=$HOME/vtk-install/lib/cmake/vtk-9.3 \
         -DUSE_VTK=ON -DUSE_OCCT=ON -DUSE_OPENMP=ON
cmake --build . -j$(nproc)
```

### Full Build (generic, assuming VTK is discoverable)

```bash
cd Cpp3D
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DUSE_VTK=ON \
         -DUSE_OCCT=ON \
         -DUSE_OPENMP=ON
cmake --build . --config Release
```

### With Conda (Windows — Recommended)

```powershell
conda activate pybemcs3d
cd Cpp3D
mkdir build; cd build
cmake .. -G "Visual Studio 17 2022" -A x64 `
         -DCMAKE_PREFIX_PATH="$env:CONDA_PREFIX\Library" `
         -DUSE_VTK=ON -DUSE_OCCT=ON -DUSE_OPENMP=ON
cmake --build . --config Release
```

### With vcpkg (Windows)

```powershell
cmake .. -DCMAKE_BUILD_TYPE=Release `
         -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake `
         -DUSE_VTK=ON -DUSE_OCCT=ON -DUSE_OPENMP=ON
cmake --build . --config Release
```

### Minimal Build (Qt only, no VTK/OCCT)

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DUSE_VTK=OFF \
         -DUSE_OCCT=OFF
cmake --build . --config Release
```

---

## Running

```bash
./PYBEMCS3D          # Linux/macOS (if VTK/Qt in default library path)
.\Release\PYBEMCS3D  # Windows
```

### Ubuntu: if VTK isn't installed system-wide

If you built VTK into `$HOME/vtk-install` (Option B above), point the loader at its libs:

```bash
LD_LIBRARY_PATH=$HOME/vtk-install/lib ./PYBEMCS3D
```

To make this permanent, add to `~/.bashrc`:
```bash
export LD_LIBRARY_PATH="$HOME/vtk-install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If you built with conda (Option A), activating the env is enough:
```bash
conda activate pybemcs3d && ./PYBEMCS3D
```

### Ubuntu: VS Code snap terminal issue

If you launched the terminal from a **snap-packaged VS Code**, running the binary fails with:
```
symbol lookup error: /snap/core20/current/lib/x86_64-linux-gnu/libpthread.so.0:
undefined symbol: __libc_pthread_init, version GLIBC_PRIVATE
```
The snap injects Ubuntu 20.04's glibc into the shell, which is binary-incompatible with a binary compiled against the system glibc. Fixes:

- **Preferred:** launch the binary from a native terminal (GNOME Terminal via `Ctrl+Alt+T`, or any `.deb`-installed terminal).
- **Workaround in the snap shell** — strip the snap env:
  ```bash
  env -i HOME=$HOME DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY \
      PATH=/usr/local/bin:/usr/bin:/bin \
      LD_LIBRARY_PATH=$HOME/vtk-install/lib \
      ./PYBEMCS3D
  ```
- **Permanent fix:** replace snap VS Code with the `.deb` from [code.visualstudio.com](https://code.visualstudio.com/download).

---

## Usage

### Quick Start

1. **Launch** the application
2. **Configure grid optics** in the left panel (voltages, aperture sizes, etc.)
3. **Set plasma parameters** (density, temperature, neutral density)
4. Click **BUILD DOMAIN** to generate the 3D mesh and initial field solve — this also computes the correct macro-particle weight for injection
5. Click **START SIMULATION** to begin the PIC loop. The physics runs on a background thread, so the window stays responsive: rotate, zoom and switch tabs while it runs. The status bar shows the step and steps/s; **Pause** takes effect within one step
6. Use **View Controls** to rotate, slice, and toggle field/particle display

### Tuning Beam Visibility

Two controls under **4. 3D DOMAIN** let you trade physical accuracy for faster visual feedback:

| Control | Default | Effect |
|---|---|---|
| **Timestep dt (ns)** | 1 ns | Physical time per step. Raise to 5–10 ns to see ions traverse the grid stack in fewer iterations. The ion CFL limit at 1650 V / 0.05 mm cells is ~1 ns; values above this reduce accuracy. |
| **Steps/Frame** | 10 | Physics steps computed per render frame. Raise to 50–100 to advance the beam faster on screen without changing per-step accuracy. |

> **Important:** always click **BUILD DOMAIN** before starting the simulation. The macro-particle weight is computed from plasma density, electron temperature, aperture area, and `dt` at build time. Skipping this step results in near-zero ion injection.

### Importing CAD Geometry

1. Click **Import STEP Geometry…** or go to File > Import STEP, and browse to your `.step` / `.stp` file
2. Set the input units and tessellation quality
3. For a large grid set, tick **Import a section only** and give the section box (x, y), the beam-axis range (z, leaves out chambers, magnets etc.) and, if needed, a rotation about the beam axis so the hole lattice lines up with the box. Put the box's x/y faces on mirror planes of the lattice: the domain's side walls are symmetry planes, so the section stands for the whole array
4. Click **Import & Preview**
5. Choose what to pick with **Select: Body / Face / Edge**, then click in the 3D view (Ctrl/Shift+click to add, drag to rotate). **Cut Plane** clips the model to reach inner faces
6. **Set Potential…** makes the selection an electrode. A conductor is one equipotential, so a potential set on a face or edge applies to its whole solid; solids without a potential are left out of the domain
7. **Set as Emitter** marks the particle source. It sets the beam direction (the geometry is mirrored if the emitter is downstream), starts the plasma at the emitter if it lies upstream of the first electrode, and injects ions only over its x/y footprint. For example, pick one aperture rim to extract through that hole only. Without an emitter, ions enter over the whole upstream face
8. Click **Apply to Simulation**, then **BUILD DOMAIN**. The log lists each electrode (bodies, z position, thickness, voltage)

The electrodes are stacked along z (the beam axis) as in the command-line example; the cell size comes from **Mesh > Meshing Options** (auto: about 100 cells across the smallest extent). With the ORIS section below, the GUI path builds the same domain as the command-line example node for node and gives the same divergence (18.9°) and minimum axis potential (−260 V).

### CAD Import Example: ORIS Ion Source (command line)

[`examples/cad_beam_extraction.cpp`](examples/cad_beam_extraction.cpp) runs beam extraction directly on a STEP assembly:

1. Read the STEP file with OpenCASCADE. Only solids near the requested section are selected, and each is cut to the section box with a boolean before meshing. Meshing a whole perforated plate with thousands of holes is slow and memory-hungry; a section with a dozen holes is instant.
2. Voxelize each solid onto the PIC grid with a scanline voxelizer ([`src/geometry/Voxelizer.*`](src/geometry/Voxelizer.h)).
3. Order the solids that span the section along the beam axis and assign voltages.
4. Build the domain with `Simulator3D::buildDomainFromMasks()` and run.

The section box should have its x/y faces on mirror planes of the hole lattice. The side walls are symmetry planes, so the section then stands for the whole periodic array.

<p align="center">
  <img src="docs/media/oris_beam_extraction.gif" alt="ORIS beam extraction from imported CAD" width="720"><br>
  <i>ORIS ion source: 8-aperture section cut from the full ORIS STEP assembly (118 parts, 2,161 apertures on a 3.0 mm hexagonal pitch; screen holes 2.0 mm, accel holes 1.2 mm, 1 mm grids, 1 mm gap). Screen +1650 V, accel −350 V; 95% divergence ≈ 18.9°, minimum axis potential ≈ −260 V. Half-section, rendered with <a href="tools/render_frames_vtk.py"><code>tools/render_frames_vtk.py</code></a>. <a href="docs/media/oris_beam_extraction.mp4">MP4</a>.</i>
</p>

```bash
# STEP frame: the ORIS grids lie in z = -158.8 .. -155.8 mm and the hole lattice
# is rotated 15 deg, so rotate it onto the axes and cut a 6.0 x 10.39 mm cell
# whose walls sit on lattice mirror planes.
X=41.546; Y=-137.573        # central aperture (STEP frame)
./build/cad_beam_extraction ORIS_Final_Assembly_1.STEP \
    $(python3 -c "print($X-3.0, $X+3.0, $Y-5.19615, $Y+5.19615)") \
    --rotate -15 $X $Y --zrange -160 -154 --volts 1650,-350 \
    --dx 0.075 --steps 1000 --every 4 --out frames/
# render: conda env with VTK (see Dependencies)
python tools/render_frames_vtk.py frames/ png/ --orbit 150
```

Import plus initial field solve takes about a minute on 16 threads. The STEP file itself is not in the repository.

The same section can be set up in the GUI: section box x 38.546–44.546, y −142.769 to −132.377, z −160 to −154, rotate −15° about (41.546, −137.573), then set the screen plate to 1650 V and the accel plate to −350 V.

### Meshing Options

Click **Meshing Options...** to configure:
- **Cell Size** — Target voxel size in mm (smaller = more accurate but slower)
- **Auto-size** — Automatically compute cell size from geometry dimensions
- **Max Cells** — Safety limit to prevent memory exhaustion
- **Domain Padding** — Extra space around geometry for field boundary conditions

---

## Project Structure

```
Cpp3D/
├── CMakeLists.txt              # Build configuration
├── README.md                   # This file
└── src/
    ├── main.cpp                # Application entry point
    ├── core/                   # Physics engine
    │   ├── Constants.h         # Physical constants (SI)
    │   ├── Vec3.h              # 3D vector type
    │   ├── Particle.h          # Particle data structures & SimParams
    │   ├── Grid3D.h/cpp        # 3D structured grid with field storage
    │   ├── PoissonSolver3D.h/cpp  # CG Poisson solver + Boltzmann electrons
    │   ├── BorisPusher3D.h/cpp # 3D Boris particle pusher
    │   ├── ParticleManager.h/cpp  # Injection, removal, charge accumulation
    │   ├── CollisionHandler.h/cpp # CEX collisions & SEE
    │   ├── SputteringModel.h/cpp  # Erosion damage model
    │   ├── ThermalSolver3D.h/cpp  # 3D heat conduction & radiative cooling
    │   └── Simulator3D.h/cpp   # Simulation loop orchestrator
    ├── geometry/               # CAD import & meshing
    │   ├── Mesh3D.h/cpp        # Surface/volume mesh data structures
    │   ├── STEPImporter.h/cpp  # OpenCASCADE STEP reader (faces, bodies, edges)
    │   ├── Voxelizer.h/cpp     # Scanline voxelizer, one mask per body
    │   ├── CadDomain.h/cpp     # Picked electrodes/emitter -> PIC domain
    │   └── MeshGenerator.h/cpp # Voxelization & grid generation
    └── gui/                    # Qt6 user interface
        ├── MainWindow.h/cpp    # Main application window
        ├── SimulationThread.h/cpp # Runs the physics off the GUI thread
        ├── AboutDialog.h/cpp   # About: credits, license, citation
        ├── SimulationView3D.h/cpp # VTK 3D visualization widget
        ├── ControlPanel.h/cpp  # Parameter sidebar & diagnostics
        ├── MeshingDialog.h/cpp # Mesh settings dialog
        ├── GeometryImportDialog.h/cpp # STEP import dialog
        └── GifWriter.h         # Animated GIF recording & export
```

---

## MSVC Compatibility Notes

The codebase includes fixes for building with MSVC (Visual Studio 2022):

- **OpenMP**: MSVC is built with `/openmp:llvm` (OpenMP 3.1; the default `/openmp` is 2.0 and rejects `reduction(max:...)`). Loop variables are signed `int`.
- **`M_E` macro conflict**: The electron mass constant is named `M_ELECTRON` to avoid collision with the `M_E` (Euler's number) macro from `<cmath>`.
- **OpenCASCADE 7.9+**: Uses the new `TKDESTEP`/`TKDE` libraries instead of the legacy `TKSTEP`/`TKSTEPBase`/`TKSTEPAttr`/`TKXDESTEP`.
- **Eigen 5.x**: Compatible with both Eigen 3.x and the new Eigen 5.x release.
- **OpenMP `collapse`**: MSVC's `/openmp:llvm` hits internal compiler errors (C1001) on `collapse`, so on MSVC those loops parallelise the outer loop only (`#if defined(_MSC_VER)` branches).
- **Windows installer**: built in CI (`.github/workflows/release-bemcs3d.yml`) from the conda-forge dependencies in `packaging/environment.yml`, with `windeployqt` and Inno Setup (`packaging/windows/pybemcs3d.iss`).

---

## Physics Model Summary

### Coordinate Convention
- **Z-axis** is the beam/extraction axis
- **XY-plane** is the transverse plane
- Default domain: Lx=3 mm, Ly=3 mm, Lz=10 mm

### Poisson Equation (Electrostatics)
```
∇²V = -ρ/ε₀
```
Solved with Preconditioned Conjugate Gradient on a uniform 3D grid. Boltzmann electron density provides the plasma sheath:
```
n_e = n₀ · exp((min(V, V_plasma) - V_plasma) / T_e)
```
The exponential is handled with Newton's method, warm-started from the previous step.

**Boundary conditions**
- Electrodes and the z = 0 plasma face: fixed potential (Dirichlet), imposed exactly.
- x/y faces: symmetry planes of a periodic aperture array, so zero normal field (Neumann) and specular particle reflection.
- z = Lz: fixed plume potential (`downstreamV_V`, default 0 V), or zero normal field if `downstreamNeumann` is set.

Charge is deposited with cloud-in-cell weights that match the trilinear field interpolation, so particles feel no self-force.

### Boris Particle Pusher
Standard leapfrog Boris algorithm with full 3D electric and magnetic field support:
1. Half E-field acceleration
2. Magnetic rotation (cross products)
3. Half E-field acceleration
4. Position update

### Sputtering and Secondary Emission

Full equations, constants and sources are in the physics manual, [`docs/PYBEMCS-3D_Physics_Manual.pdf`](../docs/PYBEMCS-3D_Physics_Manual.pdf). In short:

- **Yield vs energy** (`SimParams::sputterYield`): Eckstein formula with Kr–C stopping and the Yim (2017) xenon fits (default, fitted to measured Xe data down to ~15 eV; Mo threshold 14.2 eV); Yamamura–Tawara (1996, any ion/target, Table 1 constants); the original `1.05e-4 (E − 30)^1.5` fit as `Legacy`.
- **Incidence angle** (`sputterAngular`): Wei form with Yim (2017) xenon fits (default; Mo peaks ×1.9 at 56°), Yamamura (Xe–Mo 30 keV fit), or none. The angle is taken between the impact velocity and the local surface normal (radius-3 estimator; mean error 4.8° on an aperture barrel).
- **Material** (`gridMaterial`): Mo, graphite or Ti; sets the sputter constants, atom density, electron emission and thermal properties.
- **Damage**: each hit removes `Y · w · accelFactor` atoms (w = that particle's weight); `damage` is the removed fraction of the cell, and a cell is deleted at **Cell Fail Thresh** (default 1.0).
- **Secondary electrons** (`seeModel`): ion-induced yield from measured clean-surface data (Hagstrum 1956, Mo) or Baragiola's formula, optional kinetic emission; electron-induced Vaughan model; Chung–Everhart energies (exact inverse CDF, 50 eV cut-off). `Constant` keeps the old 2% yield.
- **CEX splitting** (`cexSplit`): new CEX ions can be split into k lighter ions (same charge and expected erosion, k× the samples) for erosion statistics.

### CEX Cross Section (Xe+ + Xe → Xe + Xe+)
Miller et al., J. Appl. Phys. 91, 984 (2002), with E the lab-frame ion energy in eV:
```
σ(E) = (87.3 − 13.6·log₁₀ E) × 10⁻²⁰ m²
```

### Dimensional Scaling (10× / 100×)
Self-similar scaling by s: lengths, voltages and temperatures ÷ s; plasma and neutral densities × s; timestep ÷ √s. This preserves the E-field, beam perveance, Debye length relative to the geometry, and CEX collisionality. Sputter, SEE and CEX cross-sections are evaluated at the physical energy.

## Benchmark Against Measurements

Beamlet divergence vs perveance is compared with the tabulated two-grid xenon data of Aston (1977, NASA CR-135317). The code reproduces the low-perveance divergence within the ±1° measurement accuracy, the perveance of minimum divergence (NPPH ≈ 2.5), and the perveance limit with the onset of direct impingement. Near the optimum it gives divergence 1–4° below the far-field measurement. Setup, data, results and how to reproduce: [`benchmarks/README.md`](benchmarks/README.md).

<p align="center"><img src="benchmarks/results/divergence_vs_perveance.png" alt="Divergence vs perveance benchmark" width="640"></p>

### NSTAR Accelerator-Grid Erosion (Pits and Grooves)

<p align="center">
  <img src="docs/media/nstar_erosion.gif" alt="NSTAR accel grid pits and grooves vs NASA life test" width="860">
</p>

The downstream face of an ion thruster's accelerator grid erodes in a hexagonal **pits-and-grooves** pattern: charge-exchange (CEX) ions dig deep pits where three holes meet and shallower grooves along the bridges between holes. [`benchmarks/nstar_erosion`](benchmarks/nstar_erosion.cpp) simulates one cell of the NSTAR hole lattice (mirror walls = the whole array) at the TH15 full-power point (1100 V, −180 V, 0.26 mA per hole) and compares with NASA's 8,200 h Life Demonstration Test (LDT) and 30,352 h Extended Life Test (ELT).

**Result (calibrated, centre hole):**

| | NASA LDT (measured) | PYBEMCS-3D | |
|---|---|---|---|
| Pit erosion rate | 25.5 µm/khr | 27.5 µm/khr | +8% |
| Groove (bridge) erosion rate | 5.4 µm/khr | 6.3 µm/khr | +16% |
| Pit / groove contrast | 4.7× | 4.4× | −7% |
| Accel impingement current | 0.28% of beam | 0.27% | −4% |
| Aperture-wall recession | 13.2 µm/khr | 17.6 µm/khr | +33% |

Across the yield models (Eckstein / Yamamura–Tawara) and angular factors (Wei / Yamamura / none) at the calibrated scale, the pit rate spans 20–28 µm/khr and the groove 4.3–6.3 µm/khr.

<p align="center"><img src="docs/media/nstar_erosion_benchmark.png" alt="NSTAR erosion benchmark: 2D map, B-B profile and depth vs time" width="860"></p>

**How it was obtained.** Three inputs are not known well enough from the literature: the neutral density in the grid gap, the return of CEX ions created far downstream (beyond a periodic cell; Farnell's "Region 4"), and the absolute sputter yield at ~190 eV (published Xe→Mo data differ by 2×). Each recorded impact carries the origin of its ion (gap, downstream, far plume), and the CEX ions barely change the fields, so erosion scales linearly with each source. One run therefore gives every combination; [`tools/calibrate_nstar.py`](tools/calibrate_nstar.py) fits the three inputs to the four LDT measurements, with the gap density held above twice the downstream density. Fit: gap density 1.5×10¹⁸ m⁻³, far-plume source equivalent to 3.4 mm of plume, yield × 0.51 (between Doerner's spectroscopic and weight-loss data). A confirmation run with these values reproduced the fit's predictions.

**What it shows.** Without the far-plume CEX ions the erosion is spread almost uniformly over the web (pit/groove ≈ 1.5): the pits are made by CEX ions returning from the far plume and focused onto the triple points, as Farnell (2007) found with ffx.

**Limitations.** The aperture walls erode 33% faster than measured, most likely because the simulated beamlet (0.26 mA, 13% above Farnell's estimate) grazes the wall; the gap density sits on its lower bound for the same reason. Doubly charged ions (17% of the TH15 current) are not modelled. Depth is extrapolated as rate × time (both NASA tests found linear growth); the grid shape is not updated during the run. Images in the papers are copyrighted, so the measured data are redrawn from digitised values ([`benchmarks/data/nstar_reference.json`](benchmarks/data/nstar_reference.json), with sources).

**Run time.** Each run: 8,500 steps on 2.65 M nodes, **about 1.2–1.4 h on an 8-core laptop** (AMD Ryzen AI 7 PRO 350, 16 threads).

```bash
# baseline geometry and TH15 operating point; --nGap/--farL as calibrated
./build/nstar_erosion --n0 4.0e17 --split 64 --nGap 1.53e18 --farL 3.4 --snap 50 --out run
python tools/live_nstar3d.py run --yscale 0.513          # live 3D view while it runs
./build/nstar_rehit run eckstein wei 0.513 --origins       # maps for any yield/angle model
python tools/calibrate_nstar.py run --gmin=0.17            # refit (needs a far-plume run)
python tools/plot_nstar_erosion.py run benchmarks/data/nstar_reference.json out \
       --rate-map run/rate_map_eckstein_wei.csv
```

### Plume Electrons and Source Injection

- `plumeElectrons` (default on): a Boltzmann electron fluid downstream of the last grid, n = n∞ exp((V − V∞)/Te∞), capped at e³ n∞. By default n∞ is set every step to the mean beam-ion density near the downstream boundary and V∞ = `plumeV_V`, so the plume is quasi-neutral at the beam-plasma potential, as it is with a neutralizer. (The cap used to be e²⁰; where the potential rose far above V∞ the density jumped ~10⁸-fold and produced field spikes and runaway ions.)
- Particle neutralizer (GUI section 5, *Mode*): injects macro-electrons at a plane downstream of the grids, either at the beam current (`neutCurrentBalance`, GUI "Match beam current": each step it emits the net ion charge that crossed the last grid's exit plane in the previous step, so emission starts as soon as the beam leaves the optics) or at a fixed `neutRate` per step. `neutX_mm`/`neutR_mm` <= 0 (GUI "Auto") emit along the beam, at the positions of the beam ions downstream of the grids (the m_Xe/100 macro-electrons are too slow to spread from a single plane as real electrons do); an explicit `neutX_mm` emits on that plane, at the ions' transverse positions (auto radius) or uniformly over `neutR_mm`. Emission is space-charge limited: none while the plume holds more electron than ion charge; explicit values are clamped into the domain and reported in the log. While it runs, the downstream boundary floats (`downstreamNeumann` is forced on at build time) and the `plumeElectrons` fluid is switched off. With a 0 V downstream face the accel-grid field fills the plume (~50 V/mm in the default domain) and sweeps the electrons out before they reach the beam.
- `plumeFloating` (use with `downstreamNeumann`): n∞ and V∞ are set every step by **global charge balance**. The total Boltzmann electron charge downstream of the last grid equals the total ion charge there, so the beam is fully compensated and the plume potential floats self-consistently. This models a neutralizer when nothing else pins the plume potential (an isolated beamlet with an open downstream face). Without it, an unneutralized beam charges the drift region up and spreads.
- `injectFullCrossSection`: inject source ions over the whole upstream face, rather than only inside the screen aperture. The extracted current is then set by the sheath and the screen grid. The benchmark uses this.
- `injectBox` (`injectX0..X1`, `injectY0..Y1`): inject over a rectangle of the upstream face only, e.g. an emitter picked in the import dialog. The macro weight is computed from this area.
- `Simulator3D::getElectrodeIonCurrent()`: ion current that struck each electrode in the last step (impingement diagnostic).
- `Simulator3D::buildDomainFromMasks()`: build a domain from voxelized electrodes with given voltages, for imported CAD geometry.

## Physics Validation Tests

The physics core builds as a separate library (`bemcs_core`) with no Qt or VTK dependency. A test suite compares it against analytic results:

```bash
cmake -S Cpp3D -B build-tests -DBUILD_GUI=OFF
cmake --build build-tests -j
ctest --test-dir build-tests --output-on-failure   # or ./build-tests/bemcs_tests
```

| Test | Analytic reference |
|---|---|
| Parallel plates | V linear in z everywhere; Ex = Ey = 0 on the symmetry walls |
| Uniform space charge | V = ρ z (L − z) / 2ε₀ |
| CIC deposition | total charge conserved, including at faces |
| Boris in uniform B | \|v\| conserved; orbit closes after one cyclotron period |
| Boris in uniform E | v = qEt/m |
| Particle storage | 250k particles survive growing past the initial reservation |
| Side walls / thin electrode | specular reflection; no tunnelling through a one-cell sheet |
| Maxwellian injection | σ = √(kT/m); flux-weighted ⟨v_n⟩ = σ√(π/2) |
| CEX cross-section | Miller (2002) values |
| Sputter units | damage = Y · W · accel / atoms per cell |
| Thermal | radiated power = deposited power at steady state |
| Two-grid optics | Poisson–Boltzmann converges; electrodes exactly at their voltage |
| Domain from masks | identical to the built-in geometry path |
| Voxelizer | grid-aligned box exact (no edge/vertex streaks); sphere volume within 2% |
| Floating plume | downstream potential stays between accel grid and source plasma |
| CAD import | electrodes ordered along the beam, gaps/thicknesses exact, emitter sets upstream length and injection box, bad inputs rejected |
| Surface normal | exact on a flat face; mean error < 5° on an aperture barrel |
| Sputter yields | Yamamura–Tawara thresholds and values; Eckstein Xe→Mo fit vs Doerner (2003) and Zoerb (2005) data; Wei peaks vs Yim Table 7 |
| Secondary emission | Baragiola and measured yields, Vaughan shape, Chung–Everhart median/peak/cut-off |
| CEX splitting | charge, total weight and expected damage conserved; origin tags kept |

---

## License

This project is part of the PYBEMCS suite developed by Dr.Bharat Singh Rawat. It is free for academic and other non-commercial use under the PolyForm Noncommercial License 1.0.0 (see [`LICENSE`](../LICENSE)). Commercial use requires a commercial licence: see [`COMMERCIAL-LICENSE.md`](../COMMERCIAL-LICENSE.md) or email bharat.bharat22@gmail.com. Documentation, figures and animations are licensed under CC BY-NC 4.0 (see [`LICENSE-DOCS.md`](../LICENSE-DOCS.md)). Releases up to BEMCS-3D v2.0.1 were published under CC BY-NC 4.0.
