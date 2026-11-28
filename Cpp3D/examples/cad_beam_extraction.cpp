// CAD geometry import example: beam extraction through a section of a real
// grid set read from a STEP assembly.
//
//   1. Read the STEP file with OpenCASCADE (STEPImporter) and tessellate it.
//   2. Keep the solids whose bounding box crosses the section box.
//   3. Voxelise each solid (scanline, one mask per body) onto the PIC grid.
//   4. Order the electrodes along the beam axis and assign voltages.
//   5. Run the 3D PIC simulation and (optionally) write frames for rendering.
//
// The section box should have its x/y faces on mirror planes of the hole
// lattice: the domain's side walls are symmetry planes, so the simulation
// then represents the full periodic array.
//
// usage: cad_beam_extraction file.step x0 x1 y0 y1 [options]
//   --axis-z           beam along +z in CAD coordinates (default)
//   --volts V1,V2,...  electrode voltages in beam order (default 1650,-350)
//   --dx MM            cell size (default 0.075)
//   --upstream MM      plasma region before the first electrode (default 1.0)
//   --drift MM         region after the last electrode (default 5.0)
//   --n0 M3            plasma density (default 1e17)
//   --steps N          time steps (default 1000)
//   --every N          write a frame every N steps (default 0 = none)
//   --out DIR          frame output directory
//   --neutral M3       neutral density for CEX (default 1e19)
//   --zrange Z0 Z1     only import solids within this beam-axis range (CAD
//                      frame); keeps chambers, magnets etc. of a full thruster
//                      assembly out of the tessellation
//   --rotate DEG X Y   rotate the imported geometry by DEG about the beam-axis
//                      line through (X, Y) before cutting the section, so the
//                      hole lattice lines up with the box (x0..y1 are then in
//                      the rotated frame)
#include "core/Simulator3D.h"
#include "core/Constants.h"
#include "geometry/STEPImporter.h"
#include "geometry/Voxelizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace BEMCS;

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s file.step x0 x1 y0 y1 [options]\n", argv[0]);
        return 1;
    }
    const std::string path = argv[1];
    const double bx0 = std::atof(argv[2]), bx1 = std::atof(argv[3]);
    const double by0 = std::atof(argv[4]), by1 = std::atof(argv[5]);
    std::vector<double> volts = {1650.0, -350.0};
    double dx = 0.075, upstream = 1.0, drift = 5.0, n0 = 1e17, nNeutral = 1e19;
    int steps = 1000, every = 0;
    std::string out;
    double rotDeg = 0.0, rotX = 0.0, rotY = 0.0;
    double zr0 = -1e9, zr1 = 1e9;
    for (int i = 6; i < argc; i++) {
        auto arg = [&](const char* k) { return !std::strcmp(argv[i], k) && i + 1 < argc; };
        if (arg("--volts")) {
            volts.clear();
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) volts.push_back(std::atof(t.c_str()));
        } else if (arg("--dx")) dx = std::atof(argv[++i]);
        else if (arg("--upstream")) upstream = std::atof(argv[++i]);
        else if (arg("--drift")) drift = std::atof(argv[++i]);
        else if (arg("--n0")) n0 = std::atof(argv[++i]);
        else if (arg("--steps")) steps = std::atoi(argv[++i]);
        else if (arg("--every")) every = std::atoi(argv[++i]);
        else if (arg("--out")) out = argv[++i];
        else if (arg("--neutral")) nNeutral = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--zrange") && i + 2 < argc) {
            zr0 = std::atof(argv[++i]); zr1 = std::atof(argv[++i]);
        }
        else if (!std::strcmp(argv[i], "--rotate") && i + 3 < argc) {
            rotDeg = std::atof(argv[++i]); rotX = std::atof(argv[++i]); rotY = std::atof(argv[++i]);
        }
    }
    auto tic = std::chrono::steady_clock::now();
    auto secs = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    };

    // ── 1. Import ───────────────────────────────────────────────────────
    STEPImporter imp;
    SurfaceMesh mesh;
    // 20 um chordal and 0.1 rad angular tolerance: >= 63 segments per hole,
    // radius error ~1-20 um, well below the cell size.
    // Cut the solids down to the section (plus a 2-cell margin so nodes on
    // the box faces are classified correctly) before meshing. The box is
    // given in the frame rotated by --rotate.
    const double mg = 2.0 * dx;
    imp.setClipBox(bx0 - mg, bx1 + mg, by0 - mg, by1 + mg, zr0, zr1, -rotDeg, rotX, rotY);
    if (!imp.import(path, mesh, 0.02, 0.1)) {
        std::fprintf(stderr, "STEP import failed: %s\n", imp.getError().c_str());
        return 1;
    }
    if (rotDeg != 0.0) {
        const double c = std::cos(rotDeg * PI / 180.0), sn = std::sin(rotDeg * PI / 180.0);
        for (auto& v : mesh.vertices) {
            const double x = v.x - rotX, y = v.y - rotY;
            v.x = rotX + c * x - sn * y;
            v.y = rotY + sn * x + c * y;
        }
        std::printf("Rotated geometry by %.3f deg about (%.3f, %.3f)\n", rotDeg, rotX, rotY);
    }
    int nBodies = 0;
    for (const auto& t : mesh.triangles) nBodies = std::max(nBodies, t.bodyId + 1);
    std::printf("Imported %s: %d solids, %zu triangles (%.1f s)\n", path.c_str(), nBodies,
                mesh.triangles.size(), secs());

    // ── 2. Bodies crossing the section box ─────────────────────────────
    struct Body { int id; double z0, z1; };
    std::vector<Vec3> lo(nBodies, Vec3(1e30, 1e30, 1e30)), hi(nBodies, Vec3(-1e30, -1e30, -1e30));
    for (const auto& t : mesh.triangles)
        for (int v : t.vertices) {
            const Vec3& p = mesh.vertices[v];
            Vec3& a = lo[t.bodyId]; Vec3& b = hi[t.bodyId];
            a.x = std::min(a.x, p.x); a.y = std::min(a.y, p.y); a.z = std::min(a.z, p.z);
            b.x = std::max(b.x, p.x); b.y = std::max(b.y, p.y); b.z = std::max(b.z, p.z);
        }
    // Electrodes: solids that span the whole section box in x and y (the
    // grids), ignoring bolts, spacers etc. that merely touch it.
    std::vector<Body> el;
    for (int b = 0; b < nBodies; b++)
        if (lo[b].x <= bx0 && hi[b].x >= bx1 && lo[b].y <= by0 && hi[b].y >= by1)
            el.push_back({b, lo[b].z, hi[b].z});
    std::sort(el.begin(), el.end(), [](const Body& a, const Body& b) { return a.z0 < b.z0; });
    if (el.empty()) { std::fprintf(stderr, "no electrode spans the section box\n"); return 1; }
    if (el.size() != volts.size()) {
        std::fprintf(stderr, "found %zu electrodes but %zu voltages\n", el.size(), volts.size());
        return 1;
    }
    for (size_t k = 0; k < el.size(); k++)
        std::printf("  electrode %zu: solid %d, z = %.3f .. %.3f mm, %.0f V\n", k, el[k].id,
                    el[k].z0, el[k].z1, volts[k]);

    // ── 3. Grid and voxelisation ────────────────────────────────────────
    SimParams p;
    p.dx = p.dy = p.dz = dx;
    p.Lx = bx1 - bx0; p.Ly = by1 - by0;
    const double zStart = el.front().z0 - upstream;
    p.Lz = el.back().z1 + drift - zStart;
    p.firstGridZ_mm = el.front().z0 - zStart;
    for (size_t k = 0; k < el.size(); k++) {
        GridOptic g;
        g.voltage_V = volts[k];
        g.thickness_mm = el[k].z1 - el[k].z0;
        g.gap_mm = (k + 1 < el.size()) ? el[k + 1].z0 - el[k].z1 : 1.0;
        p.grids.push_back(g);
    }
    p.plasmaDensity = n0;
    p.neutralDensity = nNeutral;
    p.injectFullCrossSection = true;
    p.plumeElectrons = true;
    p.simMode = SimParams::Erosion;
    p.rngSeed = 5;

    Grid3D probe; probe.initialize(p);   // node counts after rounding
    VoxelGridSpec spec;
    spec.nx = probe.nx; spec.ny = probe.ny; spec.nz = probe.nz;
    spec.dx = spec.dy = spec.dz = dx;
    spec.origin = Vec3(bx0, by0, zStart);
    auto all = voxelizeBodies(mesh, spec, nBodies);
    std::vector<std::vector<uint8_t>> masks;
    for (const auto& e : el) masks.push_back(std::move(all[e.id]));
    size_t solid = 0;
    for (const auto& m : masks) for (auto v : m) solid += v;
    std::printf("Grid %d x %d x %d (%.2f M nodes), %zu electrode nodes (%.1f s)\n",
                spec.nx, spec.ny, spec.nz, probe.totalCells / 1e6, solid, secs());

    // ── 4. Simulate ─────────────────────────────────────────────────────
    Simulator3D sim;
    sim.buildDomainFromMasks(p, masks, volts);
    std::printf("Initial field solve: %d Newton, %d CG, converged %d (%.1f s)\n",
                sim.getFieldSolveStats().newtonIters, sim.getFieldSolveStats().cgIters,
                sim.getFieldSolveStats().converged, secs());

    const Grid3D& g = sim.getGrid();
    std::vector<int> cells; std::vector<uint8_t> which;
    if (every > 0 && !out.empty()) {
        FILE* f = std::fopen((out + "/geom.bin").c_str(), "wb");
        int hdr[3] = {g.nx, g.ny, g.nz}; double d[3] = {g.dx, g.dy, g.dz};
        std::fwrite(hdr, 4, 3, f); std::fwrite(d, 8, 3, f);
        std::fwrite(g.isBound.data(), 1, g.totalCells, f); std::fclose(f);
        for (size_t i = 0; i < g.totalCells; i++)
            for (size_t k = 0; k < g.originalGridMasks.size(); k++)
                if (g.originalGridMasks[k][i]) { cells.push_back(static_cast<int>(i)); which.push_back(static_cast<uint8_t>(k)); break; }
        f = std::fopen((out + "/cells.bin").c_str(), "wb");
        int n = static_cast<int>(cells.size());
        std::fwrite(&n, 4, 1, f); std::fwrite(cells.data(), 4, n, f); std::fwrite(which.data(), 1, n, f);
        std::fclose(f);
    }

    std::mt19937 rng(9);
    std::uniform_real_distribution<double> U(0, 1);
    int frame = 0;
    for (int k = 1; k <= steps; k++) {
        sim.step(p);
        if (k % 100 == 0)
            std::printf("step %5d  ions %7d  div95 %5.1f deg  min axis V %7.1f  (%.0f s)\n", k,
                        sim.getIonCount(), sim.getBeamDivergence(p), sim.getSaddlePointPotential(p), secs());
        if (every <= 0 || out.empty() || k % every) continue;
        char fn[1024];
        std::snprintf(fn, sizeof fn, "%s/f%04d.bin", out.c_str(), frame++);
        FILE* f = std::fopen(fn, "wb");
        const int iy = g.ny / 2;
        std::vector<float> V(static_cast<size_t>(g.nz) * g.nx);
        for (int iz = 0; iz < g.nz; iz++)
            for (int ix = 0; ix < g.nx; ix++) V[iz * g.nx + ix] = static_cast<float>(g.V[g.idx(ix, iy, iz)]);
        int hdr[2] = {k, 0};
        std::fwrite(hdr, 4, 2, f); std::fwrite(V.data(), 4, V.size(), f);
        const ParticleArray& I = sim.getIons();
        const double keep = I.count > 40000 ? 40000.0 / I.count : 1.0;
        std::vector<float> P;
        for (size_t i = 0; i < I.count; i++) {
            if (!I.alive[i] || U(rng) > keep) continue;
            double E = 0.5 * M_XE * (I.vx[i] * I.vx[i] + I.vy[i] * I.vy[i] + I.vz[i] * I.vz[i]) / Q_E;
            P.insert(P.end(), {static_cast<float>(I.x[i]), static_cast<float>(I.y[i]), static_cast<float>(I.z[i]),
                               static_cast<float>(E), static_cast<float>(I.species[i] == Species::CEX_Ion)});
        }
        int np = static_cast<int>(P.size() / 5);
        std::fwrite(&np, 4, 1, f); std::fwrite(P.data(), 4, P.size(), f);
        float diag[2] = {static_cast<float>(sim.getBeamDivergence(p)), static_cast<float>(sim.getSaddlePointPotential(p))};
        std::fwrite(diag, 4, 2, f);
        std::vector<float> dm(cells.size()); std::vector<uint8_t> al(cells.size());
        for (size_t c = 0; c < cells.size(); c++) { dm[c] = static_cast<float>(g.damage[cells[c]]); al[c] = g.isBound[cells[c]]; }
        std::fwrite(dm.data(), 4, dm.size(), f); std::fwrite(al.data(), 1, al.size(), f);
        std::fclose(f);
    }
    std::printf("done (%.0f s)\n", secs());
    return 0;
}
