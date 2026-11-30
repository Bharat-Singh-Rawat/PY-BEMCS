// Physics validation tests for the PYBEMCS-3D core.
// Each test compares against an analytic result. Run with `ctest` or
// directly: ./bemcs_tests
#include "core/Constants.h"
#include "core/Grid3D.h"
#include "core/PoissonSolver3D.h"
#include "core/BorisPusher3D.h"
#include "core/ParticleManager.h"
#include "core/CollisionHandler.h"
#include "core/SputteringModel.h"
#include "core/Materials.h"
#include "core/SecondaryEmission.h"
#include <random>
#include <algorithm>
#include "core/ThermalSolver3D.h"
#include "core/Simulator3D.h"
#include "geometry/Voxelizer.h"
#include "geometry/CadDomain.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace BEMCS;

namespace {
int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what, double got = NAN, double want = NAN) {
    g_checks++;
    if (!ok) {
        g_failures++;
        std::printf("    FAIL: %s (got %.10g, want %.10g)\n", what.c_str(), got, want);
    }
}
void near(double got, double want, double tol, const std::string& what) {
    check(std::abs(got - want) <= tol, what, got, want);
}

void run(const char* name, const std::function<void()>& fn) {
    int before = g_failures;
    fn();
    std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", name);
}

// Empty box with an electrode plane at z = 0 (V0) and the z = Lz face at 0 V.
Grid3D plates(double V0, double L = 1.0, double Lz = 2.0, double h = 0.1) {
    SimParams p;
    p.Lx = L; p.Ly = L; p.Lz = Lz;
    p.dx = p.dy = p.dz = h;
    Grid3D g;
    g.initialize(p);
    for (int iy = 0; iy < g.ny; iy++)
        for (int ix = 0; ix < g.nx; ix++) {
            g.isBound[g.idx(ix, iy, 0)] = 1;
            g.V_fixed[g.idx(ix, iy, 0)] = V0;
        }
    return g;
}
} // namespace

int main() {
    // 1. Parallel plates: V must be linear in z everywhere, including on the
    //    x/y faces (symmetry planes). With the old 0 V side walls this fails.
    run("Laplace between parallel plates (symmetry side walls)", [] {
        Grid3D g = plates(100.0);
        PoissonSolver3D s;
        s.solve(g, SimParams{}, 5000, 1e-12);
        double maxErr = 0.0, maxExy = 0.0, maxEzErr = 0.0;
        const double Ez = 100.0 / (g.Lz * 1e-3);
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++) {
                    size_t id = g.idx(ix, iy, iz);
                    double z = iz * g.dz;
                    maxErr = std::max(maxErr, std::abs(g.V[id] - 100.0 * (1.0 - z / g.Lz)));
                    maxExy = std::max({maxExy, std::abs(g.Ex[id]), std::abs(g.Ey[id])});
                    maxEzErr = std::max(maxEzErr, std::abs(g.Ez[id] - Ez) / Ez);
                }
        near(maxErr, 0.0, 1e-8, "max |V - V_exact| [V]");
        near(maxExy, 0.0, 1e-3, "max |Ex|,|Ey| [V/m]");
        near(maxEzErr, 0.0, 1e-9, "max relative Ez error");
        check(s.lastStats().converged, "CG converged");
    });

    // 2. Uniform space charge between grounded plates:
    //    V(z) = rho/(2 eps0) z (L - z). The 7-point stencil is exact for a
    //    quadratic, so the error is solver round-off only.
    run("Poisson with uniform charge (exact quadratic)", [] {
        Grid3D g = plates(0.0, 0.5, 2.0, 0.05);
        const double rho = 1e-4;  // C/m^3
        std::fill(g.rho.begin(), g.rho.end(), rho);
        PoissonSolver3D s;
        s.solve(g, SimParams{}, 5000, 1e-13);
        const double L = g.Lz * 1e-3;
        double maxRel = 0.0, peak = rho / (2 * EPS_0) * (L / 2) * (L / 2);
        for (int iz = 0; iz < g.nz; iz++) {
            double z = iz * g.dz * 1e-3;
            double want = rho / (2 * EPS_0) * z * (L - z);
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++)
                    maxRel = std::max(maxRel, std::abs(g.V[g.idx(ix, iy, iz)] - want) / peak);
        }
        near(maxRel, 0.0, 1e-8, "max |V - V_exact| / V_peak");
    });

    // 3. CIC deposition conserves charge, including next to the faces where
    //    nodes own only part of a cell.
    run("CIC charge deposition conserves charge", [] {
        Grid3D g = plates(0.0, 1.0, 1.0, 0.1);
        const double Q = 1.0;
        const double cellV = std::pow(g.dx * 1e-3, 3);
        double pos[][3] = {{0.5, 0.5, 0.5}, {0.01, 0.53, 0.47}, {0.0, 0.0, 0.99},
                           {1.0, 0.37, 0.12}, {0.333, 0.999, 0.5}};
        for (auto& q : pos) g.accumulateCharge(q[0], q[1], q[2], Q / cellV);
        g.finalizeChargeDensity();
        double total = 0.0;
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++)
                    total += g.rho[g.idx(ix, iy, iz)] * g.nodeVolumeFraction(ix, iy, iz) * cellV;
        near(total, 5.0 * Q, 1e-12, "total deposited charge [C]");
    });

    // 4. Boris pusher in a uniform B: speed is conserved exactly and the
    //    particle returns to its start after one cyclotron period.
    run("Boris gyration in uniform B", [] {
        SimParams p;
        p.Lx = p.Ly = p.Lz = 4.0; p.dx = p.dy = p.dz = 0.5;
        p.B_external = {0.0, 0.0, 0.5};
        Grid3D g; g.initialize(p);
        ParticleArray a;
        const double v0 = 2e4, qm = Q_E / M_XE;
        a.add(2.0, 2.0, 2.0, v0, 0.0, 0.0, Species::Ion, 1.0);
        const double wc = qm * 0.5, T = 2 * PI / wc;
        const int n = 2000;
        // Boris phase error is O((wc dt)^2): use dt so that n steps = 1 period.
        const double dt = 2.0 * std::tan(PI / n) / wc;
        BorisPusher3D b;
        for (int k = 0; k < n; k++) b.push(a, g, dt, qm);
        const double rL_mm = v0 / wc * 1e3;
        double speed = std::hypot(a.vx[0], a.vy[0], a.vz[0]);
        near(speed / v0, 1.0, 1e-12, "|v| / v0");
        near(std::hypot(a.x[0] - 2.0, a.y[0] - 2.0) / rL_mm, 0.0, 1e-6, "return to start / r_L");
        (void)T;
    });

    // 5. Boris pusher in a uniform E: v(t) = qE t / m exactly.
    run("Boris acceleration in uniform E", [] {
        SimParams p;
        p.Lx = p.Ly = p.Lz = 4.0; p.dx = p.dy = p.dz = 0.5;
        Grid3D g; g.initialize(p);
        std::fill(g.Ez.begin(), g.Ez.end(), 1e5);
        ParticleArray a;
        a.add(2.0, 2.0, 0.1, 0.0, 0.0, 0.0, Species::Ion, 1.0);
        const double qm = Q_E / M_XE, dt = 1e-9;
        BorisPusher3D b;
        for (int k = 0; k < 100; k++) b.push(a, g, dt, qm);
        near(a.vz[0] / (qm * 1e5 * 100 * dt), 1.0, 1e-12, "vz / (qE t/m)");
    });

    // 6. Growing past the initial reservation keeps every particle.
    run("ParticleArray growth past reserve()", [] {
        ParticleArray a;
        a.reserve(100000);
        for (int i = 0; i < 250000; i++)
            a.add(i * 1e-3, 1.0, 2.0, 0, 0, i, Species::Ion, 1.0);
        bool ok = a.count == 250000;
        for (int i = 0; i < 250000 && ok; i++)
            ok = a.alive[i] && a.x[i] == i * 1e-3 && a.vz[i] == i;
        check(ok, "all 250k particles intact");
    });

    // 7. Side walls reflect specularly; an electrode thinner than one step
    //    is still detected (no tunnelling).
    run("Side-wall reflection and no tunnelling", [] {
        Grid3D g = plates(0.0, 1.0, 4.0, 0.05);
        int izs = static_cast<int>(std::lround(2.0 / g.dz));
        for (int iy = 0; iy < g.ny; iy++)
            for (int ix = 0; ix < g.nx; ix++) g.isBound[g.idx(ix, iy, izs)] = 1;  // 1-node sheet

        ParticleManager pm;
        ParticleArray a;
        const double dt = 1e-9;
        // (a) crossed x = 0 during the step, moving -x
        a.add(-0.02, 0.5, 1.0, -2e4, 0, 0, Species::Ion, 1.0);
        // (b) jumped from z=1.5 to z=2.5 straight through the sheet at z=2
        a.add(0.5, 0.5, 2.5, 0, 0, 1e6, Species::Ion, 1.0);
        auto hits = pm.removeDeadParticles(a, g, M_XE, dt, true);
        check(a.count == 1, "one survivor", a.count, 1);
        near(a.x[0], 0.02, 1e-12, "reflected x [mm]");
        check(a.vx[0] > 0, "vx flipped", a.vx[0], 2e4);
        check(hits.hitIndices.size() == 1, "sheet hit recorded", hits.hitIndices.size(), 1);
        if (!hits.hitIz.empty()) check(hits.hitIz[0] == izs, "impact cell is the sheet", hits.hitIz[0], izs);
    });

    // 8. Electron injection uses a Maxwellian with sigma = sqrt(kT/m).
    run("Maxwellian velocity spread", [] {
        SimParams p;
        p.grids.push_back(GridOptic{});
        p.grids[0].hole_radius_mm = 1.0;
        p.rfEnable = true;
        p.electronTemp_eV = 3.0;
        p.Lx = p.Ly = 3.0; p.Lz = 3.0; p.dx = p.dy = p.dz = 0.1;
        Grid3D g; g.initialize(p);
        p.macroWeight = 10.0;    // many macro-particles
        ParticleManager pm; pm.seed(7);
        ParticleArray e;
        while (e.count < 200000) pm.injectSourceElectrons(e, g, p);
        double s2 = 0.0, mvz = 0.0;
        for (size_t i = 0; i < e.count; i++) { s2 += e.vx[i] * e.vx[i]; mvz += e.vz[i]; }
        s2 /= e.count; mvz /= e.count;
        const double sig = std::sqrt(Q_E * 3.0 / M_ELECTRON);
        near(std::sqrt(s2) / sig, 1.0, 0.01, "sigma_x / sqrt(kT/m)");
        // Flux-weighted normal component: <vz> = sigma * sqrt(pi/2)
        near(mvz / (sig * std::sqrt(PI / 2)), 1.0, 0.01, "<vz> / (sigma sqrt(pi/2))");
    });

    // 9. Charge-exchange cross-section matches Miller et al. (2002).
    run("Xe CEX cross-section (Miller 2002)", [] {
        near(CollisionHandler::cexCrossSection(1000.0) * 1e20, 87.3 - 13.6 * 3.0, 1e-9, "sigma(1 keV) [A^2]");
        near(CollisionHandler::cexCrossSection(100.0) * 1e20, 87.3 - 13.6 * 2.0, 1e-9, "sigma(100 eV) [A^2]");
    });

    // 10. Erosion is counted in atoms: one impact removes Y*W*accel atoms.
    run("Sputter damage in physical units", [] {
        Grid3D g = plates(0.0, 1.0, 1.0, 0.1);
        size_t id = g.idx(3, 3, 5);
        g.isBound[id] = 1;
        ParticleManager::HitInfo h;
        h.hitIndices = {0}; h.hitEnergies_eV = {500.0};
        h.hitIx = {3}; h.hitIy = {3}; h.hitIz = {5};
        SimParams p; p.macroWeight = 1e6; p.accelFactor = 1e3; p.cellFailThreshold = 1e9;
        SputteringModel sm;
        sm.accumulateDamage(g, h, p);
        double atoms = gridMaterial(p.gridMaterial).numberDensity() * std::pow(g.dx * 1e-3, 3);
        // No impact velocity recorded -> normal incidence
        double want = SputteringModel::sputterYield(500.0, 1.0, p) * 1e6 * 1e3 / atoms;
        near(g.damage[id] / want, 1.0, 1e-12, "damage fraction");
    });

    // 11. Thermal: an isolated cube heated at constant power settles where
    //     radiated power through its exposed faces equals the input.
    run("Thermal radiative equilibrium", [] {
        SimParams p;
        p.Lx = p.Ly = 1.0; p.Lz = 1.0; p.dx = p.dy = p.dz = 0.1;
        p.dt = 1e-9; p.accelFactor = 1e8;  // 0.1 s per step
        p.macroWeight = 1.0;
        p.emissivity = 0.2;
        Grid3D g; g.initialize(p);
        for (int iz = 4; iz <= 6; iz++)
            for (int iy = 4; iy <= 6; iy++)
                for (int ix = 4; ix <= 6; ix++) g.isBound[g.idx(ix, iy, iz)] = 1;
        // P = E per step / dt_physical
        const double P = 2e-3;  // W
        const double E_eV = P * p.dt / Q_E;   // one macro-hit per step, W=1, accel scales both
        ParticleManager::HitInfo h;
        h.hitIndices = {0}; h.hitEnergies_eV = {E_eV}; h.hitIx = {5}; h.hitIy = {5}; h.hitIz = {5};
        ThermalSolver3D th;
        for (int k = 0; k < 3000; k++) th.advance(g, h, M_XE, p);
        // Radiated power from the 3x3x3 block: 6 faces * 9 cell faces.
        const double A = 6 * 9 * std::pow(p.dx * 1e-3, 2);
        double Prad = 0.0;
        for (int iz = 4; iz <= 6; iz++)
            for (int iy = 4; iy <= 6; iy++)
                for (int ix = 4; ix <= 6; ix++) {
                    int exposed = (ix == 4) + (ix == 6) + (iy == 4) + (iy == 6) + (iz == 4) + (iz == 6);
                    double T = g.T_map[g.idx(ix, iy, iz)];
                    Prad += exposed * std::pow(p.dx * 1e-3, 2) * p.emissivity * SIGMA_SB *
                            (std::pow(T, 4) - std::pow(300.0, 4));
                }
        near(Prad / P, 1.0, 0.01, "radiated / deposited power");
        (void)A;
    });

    // 12. Full Poisson-Boltzmann solve on the built-in two-grid geometry:
    //     Newton converges and electrodes sit exactly at their voltage.
    run("Poisson-Boltzmann convergence on two-grid optics", [] {
        SimParams p;
        p.Lx = p.Ly = 2.0; p.Lz = 6.0; p.dx = p.dy = p.dz = 0.1;
        p.plasmaDensity = 1e16; p.electronTemp_eV = 3.0;
        GridOptic screen; screen.voltage_V = 1000; screen.thickness_mm = 0.5; screen.gap_mm = 1.0; screen.hole_radius_mm = 0.8;
        GridOptic accel;  accel.voltage_V = -200;  accel.thickness_mm = 1.0;  accel.gap_mm = 1.0;  accel.hole_radius_mm = 0.5;
        p.grids = {screen, accel};
        Simulator3D sim;
        sim.buildDomain(p);
        const auto& st = sim.getFieldSolveStats();
        check(st.converged, "Newton/CG converged", st.maxDeltaV, 0.0);
        const Grid3D& g = sim.getGrid();
        double maxDir = 0.0;
        for (size_t i = 0; i < g.totalCells; i++)
            if (g.isBound[i]) maxDir = std::max(maxDir, std::abs(g.V[i] - g.V_fixed[i]));
        near(maxDir, 0.0, 1e-9, "max |V - V_fixed| on electrodes");
        std::printf("    (%d Newton iterations, %d CG iterations)\n", st.newtonIters, st.cgIters);
        for (int k = 0; k < 20; k++) sim.step(p);
        check(sim.getIonCount() > 0, "ions injected and alive", sim.getIonCount(), 1);
    });

    // 13. Building the domain from electrode masks (the CAD-import path)
    //     must reproduce the built-in geometry exactly.
    run("Domain from electrode masks matches built-in geometry", [] {
        SimParams p;
        p.Lx = p.Ly = 2.0; p.Lz = 6.0; p.dx = p.dy = p.dz = 0.1;
        p.plasmaDensity = 1e16; p.rngSeed = 3;
        GridOptic s; s.voltage_V = 1000; s.thickness_mm = 0.5; s.gap_mm = 1.0; s.hole_radius_mm = 0.8;
        GridOptic a; a.voltage_V = -200; a.thickness_mm = 1.0; a.gap_mm = 1.0; a.hole_radius_mm = 0.5;
        p.grids = {s, a};
        Simulator3D ref; ref.buildDomain(p);
        Simulator3D cad; cad.buildDomainFromMasks(p, ref.getGrid().gridMasks, {1000.0, -200.0});
        const Grid3D& g1 = ref.getGrid(); const Grid3D& g2 = cad.getGrid();
        double maxDV = 0.0; size_t maskDiff = 0;
        for (size_t i = 0; i < g1.totalCells; i++) {
            maxDV = std::max(maxDV, std::abs(g1.V[i] - g2.V[i]));
            maskDiff += (g1.isBound[i] != g2.isBound[i]) || (g1.V_fixed[i] != g2.V_fixed[i]);
        }
        check(maskDiff == 0, "identical boundary masks and voltages", maskDiff, 0);
        near(maxDV, 0.0, 1e-9, "max |V_masks - V_builtin| [V]");
    });

    // 14. Scanline voxeliser: a closed axis-aligned box whose faces sit
    //     exactly on grid nodes (the edge/vertex-hit case that produced
    //     streaks before) and a sphere (volume within discretisation error).
    run("Voxeliser: grid-aligned box and sphere", [] {
        SurfaceMesh box;
        const double x0 = 1.0, x1 = 3.0, y0 = 1.0, y1 = 2.0, z0 = 0.5, z1 = 2.5;
        Vec3 c[8] = {{x0,y0,z0},{x1,y0,z0},{x1,y1,z0},{x0,y1,z0},{x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}};
        for (auto& v : c) box.vertices.push_back(v);
        int q[6][4] = {{0,3,2,1},{4,5,6,7},{0,1,5,4},{2,3,7,6},{1,2,6,5},{0,4,7,3}};
        for (auto& f : q) {
            Triangle t1; t1.vertices = {f[0], f[1], f[2]}; t1.bodyId = 0;
            Triangle t2; t2.vertices = {f[0], f[2], f[3]}; t2.bodyId = 0;
            box.triangles.push_back(t1); box.triangles.push_back(t2);
        }
        VoxelGridSpec g; g.nx = 41; g.ny = 31; g.nz = 31; g.dx = g.dy = g.dz = 0.1;
        auto m = voxelizeBodies(box, g, 1);
        size_t n = 0, wrong = 0;
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++) {
                    double x = ix * 0.1, y = iy * 0.1, z = iz * 0.1;
                    bool in = x > x0 + 1e-6 && x < x1 - 1e-6 && y > y0 + 1e-6 && y < y1 - 1e-6 &&
                              z > z0 + 1e-6 && z < z1 - 1e-6;
                    bool on = std::abs(x - x0) < 1e-6 || std::abs(x - x1) < 1e-6 || std::abs(y - y0) < 1e-6 ||
                              std::abs(y - y1) < 1e-6 || std::abs(z - z0) < 1e-6 || std::abs(z - z1) < 1e-6;
                    bool v = m[0][static_cast<size_t>(iz) * g.ny * g.nx + iy * g.nx + ix];
                    n += v;
                    if (!on && v != in) wrong++;   // nodes exactly on a face may go either way
                }
        check(wrong == 0, "box: every node off the surface classified correctly", wrong, 0);

        // UV sphere, radius 1 mm, centred at (2,2,2)
        SurfaceMesh sph;
        const int NT = 48, NP = 96; const double R = 1.0;
        sph.vertices.push_back(Vec3(2, 2, 2 + R));
        for (int i = 1; i < NT; i++)
            for (int j = 0; j < NP; j++) {
                double th = PI * i / NT, ph = 2 * PI * j / NP;
                sph.vertices.push_back(Vec3(2 + R * std::sin(th) * std::cos(ph), 2 + R * std::sin(th) * std::sin(ph), 2 + R * std::cos(th)));
            }
        sph.vertices.push_back(Vec3(2, 2, 2 - R));
        const int S = static_cast<int>(sph.vertices.size()) - 1;
        auto ring = [&](int i, int j) { return 1 + (i - 1) * NP + (j % NP); };
        for (int j = 0; j < NP; j++) {
            Triangle a; a.vertices = {0, ring(1, j), ring(1, j + 1)}; a.bodyId = 0; sph.triangles.push_back(a);
            Triangle b; b.vertices = {S, ring(NT - 1, j + 1), ring(NT - 1, j)}; b.bodyId = 0; sph.triangles.push_back(b);
        }
        for (int i = 1; i < NT - 1; i++)
            for (int j = 0; j < NP; j++) {
                Triangle a; a.vertices = {ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)}; a.bodyId = 0;
                Triangle b; b.vertices = {ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)}; b.bodyId = 0;
                sph.triangles.push_back(a); sph.triangles.push_back(b);
            }
        VoxelGridSpec gs; gs.nx = gs.ny = gs.nz = 81; gs.dx = gs.dy = gs.dz = 0.05;
        auto ms = voxelizeBodies(sph, gs, 1);
        size_t ns = 0;
        for (auto v : ms[0]) ns += v;
        const double vol = ns * std::pow(0.05, 3), exact = 4.0 / 3.0 * PI;
        near(vol / exact, 1.0, 0.02, "sphere volume / exact");
    });

    // 15. Floating plume (charge balance) on an isolated beamlet with a
    //     Neumann downstream face: the plume potential must stay between
    //     the accel grid and the source plasma instead of running away.
    run("Floating plume keeps the downstream potential bounded", [] {
        SimParams p;
        p.Lx = p.Ly = 4.0; p.Lz = 8.0; p.dx = p.dy = p.dz = 0.1;
        p.plasmaDensity = 1.5e17; p.neutralDensity = 0; p.rngSeed = 4;
        p.downstreamNeumann = true; p.plumeFloating = true; p.simMode = SimParams::Erosion;
        GridOptic s; s.voltage_V = 800; s.thickness_mm = 0.5; s.gap_mm = 1.0; s.hole_radius_mm = 0.8;
        GridOptic a; a.voltage_V = -200; a.thickness_mm = 0.8; a.gap_mm = 1.0; a.hole_radius_mm = 0.5;
        p.grids = {s, a};
        Simulator3D sim; sim.buildDomain(p);
        for (int k = 0; k < 400; k++) sim.step(p);
        const Grid3D& g = sim.getGrid();
        double vmin = 1e9, vmax = -1e9;
        for (int iz = static_cast<int>(6.0 / g.dz); iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++) {
                    double v = g.V[g.idx(ix, iy, iz)];
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }
        check(vmin > -200.0 - 20.0, "plume potential not below the accel grid", vmin, -200);
        check(vmax < 800.0 + 20.0, "plume potential below the source plasma", vmax, 820);
        check(g.plumeDensity > 0.0, "plume electrons active", g.plumeDensity, 1);
    });

    // 16. CAD electrodes -> domain (GUI STEP import path): two slab
    //     electrodes given out of order, a third body with no voltage, and
    //     the source face on the downstream side, so the geometry must be
    //     mirrored and the electrodes come out screen-first along +z.
    run("CAD import: electrode order, voltages and masks", [] {
        SurfaceMesh m;
        auto box = [&m](double x0, double x1, double y0, double y1, double z0, double z1,
                        int body, int faceBase) {
            const int b = static_cast<int>(m.vertices.size());
            for (int k = 0; k < 8; k++)
                m.vertices.push_back(Vec3(k & 1 ? x1 : x0, k & 2 ? y1 : y0, k & 4 ? z1 : z0));
            const int q[6][4] = {{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
            for (int f = 0; f < 6; f++)
                for (int t = 0; t < 2; t++) {
                    Triangle tri;
                    tri.vertices = t ? std::array<int,3>{b+q[f][0], b+q[f][2], b+q[f][3]}
                                     : std::array<int,3>{b+q[f][0], b+q[f][1], b+q[f][2]};
                    tri.faceId = faceBase + f; tri.bodyId = body;
                    m.triangles.push_back(tri);
                }
        };
        // CAD frame: body 0 (accel, -200 V) at z 10..11, body 1 (screen,
        // 1000 V) at z 12..12.5, body 2 = bolt with no voltage. The plasma
        // is on the high-z side (source face = top face of the screen).
        box(0, 4, 0, 3, 10.0, 11.0, 0, 0);
        box(0, 4, 0, 3, 12.0, 12.5, 1, 6);
        box(1, 2, 1, 2, 9.0, 13.0, 2, 12);
        CadDomainOptions o;
        o.bodyVoltage = {{0, -200.0}, {1, 1000.0}};
        o.hasEmitter = true;               // emitter = the screen's z = 12.5 face
        o.emitLo = Vec3(0, 0, 12.5); o.emitHi = Vec3(4, 3, 12.5);
        o.cellSize_mm = 0.1; o.upstream_mm = 1.0; o.drift_mm = 3.0;
        SimParams p; CadDomain d; std::string err;
        bool ok = buildCadDomain(m, o, p, d, err);
        check(ok, "buildCadDomain succeeds: " + err);
        if (!ok) return;
        check(d.mirroredZ, "geometry mirrored so the plasma is upstream");
        check(d.skippedBodies == 1, "bolt without a voltage skipped", d.skippedBodies, 1);
        check(d.voltages.size() == 2, "two electrodes", d.voltages.size(), 2);
        near(d.voltages[0], 1000.0, 0, "first electrode is the screen");
        near(d.voltages[1], -200.0, 0, "second electrode is the accel");
        near(p.grids[0].thickness_mm, 0.5, 1e-9, "screen thickness");
        near(p.grids[0].gap_mm, 1.0, 1e-9, "screen-accel gap");
        near(p.grids[1].thickness_mm, 1.0, 1e-9, "accel thickness");
        near(p.firstGridZ_mm, 1.0, 1e-9, "upstream plasma length");
        near(p.Lx, 4.0, 1e-9, "Lx = electrode x extent");
        near(p.Lz, 1.0 + 0.5 + 1.0 + 1.0 + 3.0, 1e-9, "Lz");
        check(p.injectFullCrossSection, "full cross-section injection");
        // Voxel counts: nodes strictly inside each slab
        Grid3D g; g.initialize(p);
        size_t n0 = 0, n1 = 0;
        for (size_t i = 0; i < g.totalCells; i++) { n0 += d.masks[0][i]; n1 += d.masks[1][i]; }
        check(n0 > 0 && n1 > 0, "both masks non-empty", n0, n1);
        near(double(n1) / n0, 2.0, 0.35, "accel/screen node ratio ~ thickness ratio");
        // Each mask lies in its own z band
        bool band = true;
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++) {
                    size_t i = g.idx(ix, iy, iz); double z = iz * g.dz;
                    if (d.masks[0][i] && (z < 1.0 - 1e-9 || z > 1.5 + 1e-9)) band = false;
                    if (d.masks[1][i] && (z < 2.5 - 1e-9 || z > 3.5 + 1e-9)) band = false;
                }
        check(band, "masks in the right z bands");
        // The simulator accepts it and pins the electrode voltages
        Simulator3D sim; sim.buildDomainFromMasks(p, d.masks, d.voltages);
        size_t hit = 0;
        for (size_t i = 0; i < g.totalCells; i++)
            if (d.masks[0][i]) { hit++; check(std::abs(sim.getGrid().V_fixed[i] - 1000.0) < 1e-9, "screen node V"); break; }
        check(hit == 1, "screen node found");

        // Overlapping electrodes at different voltages are rejected
        CadDomainOptions bad = o; bad.bodyVoltage[2] = 0.0;
        CadDomain d2; SimParams p2;
        check(!buildCadDomain(m, bad, p2, d2, err), "overlapping electrodes rejected");
        // Emitter: a 1 x 1 mm patch 1.5 mm above the screen (upstream in
        // the mirrored frame). The plasma must start there and ions must
        // enter only over the patch.
        {
            CadDomainOptions e = o;
            e.emitLo = Vec3(1, 1, 14.0); e.emitHi = Vec3(2, 2, 14.0);
            SimParams pe; pe.rngSeed = 3; CadDomain de;
            check(buildCadDomain(m, e, pe, de, err), "emitter patch accepted: " + err);
            check(de.emitterSetsUpstream, "plasma starts at the emitter");
            near(pe.firstGridZ_mm, 1.5, 1e-9, "upstream length = emitter-screen distance");
            check(pe.injectBox, "injection limited to the emitter");
            near(pe.injectX0, 1.0, 1e-9, "inject x0"); near(pe.injectX1, 2.0, 1e-9, "inject x1");
            near(pe.injectY0, 1.0, 1e-9, "inject y0"); near(pe.injectY1, 2.0, 1e-9, "inject y1");
            Simulator3D se; se.buildDomainFromMasks(pe, de.masks, de.voltages);
            se.step(pe);
            const ParticleArray& I = se.getIons();
            size_t n = 0, outside = 0;
            for (size_t i = 0; i < I.count; i++) {
                if (!I.alive[i]) continue;
                n++;
                if (I.x[i] < 0.9 || I.x[i] > 2.1 || I.y[i] < 0.9 || I.y[i] > 2.1) outside++;
            }
            check(n > 100, "ions injected", n, 500);
            check(outside == 0, "all new ions inside the emitter patch", outside, 0);
        }
        // Emitter outside the domain is rejected
        {
            CadDomainOptions e = o; e.emitLo = Vec3(10, 10, 14); e.emitHi = Vec3(11, 11, 14);
            CadDomain de; SimParams pe;
            check(!buildCadDomain(m, e, pe, de, err), "emitter outside domain rejected");
        }
        // No voltages -> helpful error
        CadDomainOptions none = o; none.bodyVoltage.clear();
        check(!buildCadDomain(m, none, p2, d2, err) && err.find("Set Voltage") != std::string::npos,
              "no voltages -> error tells the user what to do");
    });

    // 17. Surface normals for incidence angles: exact on a flat face, and
    //     radial on an aperture barrel to within a few degrees.
    run("Surface normal: flat face and aperture barrel", [] {
        SimParams p;
        p.Lx = p.Ly = 4.0; p.Lz = 4.0; p.dx = p.dy = p.dz = 0.05;
        Grid3D g; g.initialize(p);
        const double cx = 2.0, cy = 2.0, R = 1.0;     // hole radius 1 mm
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++) {
                    const double x = ix * g.dx, y = iy * g.dy, z = iz * g.dz;
                    const bool plate = z >= 1.5 && z <= 2.5;
                    const bool hole = std::hypot(x - cx, y - cy) < R;
                    if (plate && !hole) g.isBound[g.idx(ix, iy, iz)] = 1;
                }
        double n[3];
        // Downstream face, away from the hole
        check(g.surfaceNormal(5, 5, static_cast<int>(std::lround(2.5 / g.dz)), n), "face normal found");
        near(n[2], 1.0, 1e-12, "downstream face normal = +z");
        // Barrel: max angle error between the normal and the inward radial
        double worst = 0.0, sum = 0.0; int cnt = 0;
        const int iz = static_cast<int>(std::lround(2.0 / g.dz));
        for (int iy = 0; iy < g.ny; iy++)
            for (int ix = 0; ix < g.nx; ix++) {
                const size_t id = g.idx(ix, iy, iz);
                if (!g.isBound[id]) continue;
                const double x = ix * g.dx - cx, y = iy * g.dy - cy, r = std::hypot(x, y);
                if (r > R + 0.75 * g.dx) continue;       // first solid ring only
                if (!g.surfaceNormal(ix, iy, iz, n)) continue;
                const double c = std::clamp(-(n[0] * x + n[1] * y) / r, -1.0, 1.0);
                const double a = std::acos(c) * 180.0 / PI;
                worst = std::max(worst, a); sum += a; cnt++;
            }
        check(cnt > 0 && sum / cnt < 5.0, "barrel normal: mean error < 5 deg", sum / cnt, 5.0);
        check(worst < 12.0, "barrel normal: worst error < 12 deg", worst, 12.0);
        std::printf("    (barrel normal error: mean %.1f, worst %.1f deg over %d nodes)\n",
                    sum / cnt, worst, cnt);
    });

    // 18. Sputter yield models against their sources.
    run("Sputter yields: Yamamura-Tawara, Eckstein Xe fit, angular", [] {
        const auto& Xe = projectile(IonGas::Xenon);
        const auto& Ar = projectile(IonGas::Argon);
        const auto& Mo = gridMaterial(GridMaterialId::Molybdenum);
        const auto& C = gridMaterial(GridMaterialId::Graphite);
        const auto& Ti = gridMaterial(GridMaterialId::Titanium);
        // Thresholds [YT96 eqs. 18-19]; Xe->C 160.84 eV quoted by JSASS 2015
        near(SputteringModel::thresholdYamamuraTawara(Xe, C), 160.84, 0.1, "YT Eth Xe->C");
        near(SputteringModel::thresholdYamamuraTawara(Xe, Mo), 46.8, 0.1, "YT Eth Xe->Mo");
        check(SputteringModel::yieldYamamuraTawara(40.0, Xe, Mo) == 0.0, "YT zero below threshold");
        // Formula evaluation (research notes, Section 2.1)
        const double ref[][3] = {{100, 0.0333, 0}, {500, 0.627, 0}, {1000, 1.181, 0}, {1500, 1.598, 0}};
        for (auto& r : ref)
            near(SputteringModel::yieldYamamuraTawara(r[0], Xe, Mo) / r[1], 1.0, 0.005, "YT Xe->Mo");
        near(SputteringModel::yieldYamamuraTawara(1000, Ar, Ti) / 0.734, 1.0, 0.005, "YT Ar->Ti 1 keV");
        // Eckstein Xe->Mo fit vs measurements: Doerner et al. 2003 (15-100 eV,
        // spectroscopic) within 35%, and every point within a factor 3
        // (the data sets themselves differ by ~2x above 100 eV)
        const double doerner[][2] = {{15, 2.5e-7}, {20, 1.7e-5}, {30, 3.0e-4}, {50, 3.6e-3},
                                     {100, 0.03}};
        for (auto& d : doerner) {
            const double r = SputteringModel::yieldEcksteinXe(d[0], Mo) / d[1];
            check(r > 0.65 && r < 1.35, "Eckstein Xe->Mo vs Doerner 2003", r, 1.0);
        }
        const double other[][2] = {{150, 0.059}, {200, 0.162}, {500, 0.44}, {1000, 1.11},
                                   {1500, 1.54}};   // Doerner, Zoerb 2005
        for (auto& d : other) {
            const double r = SputteringModel::yieldEcksteinXe(d[0], Mo) / d[1];
            check(r > 1.0 / 3.0 && r < 3.0, "Eckstein Xe->Mo vs data (factor 3)", r, 1.0);
        }
        // Wei angular fits [YIM17 Table 7]: peak height and angle
        struct W { const GridMaterial* m; double peak, angle; };
        for (W w : {W{&Mo, 1.9, 56}, W{&Ti, 4.6, 62}, W{&C, 3.1, 66}}) {
            double best = 0, at = 0;
            for (double a = 0; a < 89.9; a += 0.1) {
                double y = SputteringModel::angularWei(a * PI / 180, *w.m);
                if (y > best) { best = y; at = a; }
            }
            near(best, w.peak, 0.06, std::string("Wei peak ") + w.m->name);
            near(at, w.angle, 1.0, std::string("Wei peak angle ") + w.m->name);
        }
        near(SputteringModel::angularWei(0.0, Mo), 1.0, 1e-12, "Wei = 1 at normal incidence");
        check(SputteringModel::angularWei(0.5 * PI, Mo) == 0.0, "Wei = 0 at grazing");
        // Combined selector: oblique impact sputters more than normal
        SimParams p;
        const double y0 = SputteringModel::sputterYield(300, 1.0, p);
        const double y60 = SputteringModel::sputterYield(300, 0.5, p);
        near(y60 / y0, SputteringModel::angularWei(PI / 3, Mo), 1e-12, "selector applies angle");
    });

    // 19. Secondary electron emission models.
    run("SEE: Baragiola, measured yields, Vaughan, Chung-Everhart", [] {
        const auto& Mo = gridMaterial(GridMaterialId::Molybdenum);
        const auto& C = gridMaterial(GridMaterialId::Graphite);
        // Baragiola gamma_p = 0.032 (0.78 Ei - 2 phi), phi = 4.6 eV
        near(SEE::ionPotentialBaragiola(15.7596, 4.6), 0.0989, 5e-4, "Baragiola Ar+ Mo");
        near(SEE::ionPotentialBaragiola(12.1298, 4.6), 0.0084, 5e-4, "Baragiola Xe+ Mo");
        check(SEE::ionPotential(IonGas::Xenon, C) == 0.0, "Baragiola Xe+ graphite = 0 (below cut-off)");
        // Measured values take precedence (Hagstrum 1956, clean Mo)
        near(SEE::ionPotential(IonGas::Xenon, Mo), 0.022, 1e-12, "Xe+ Mo measured");
        near(SEE::ionPotential(IonGas::Argon, Mo), 0.122, 1e-12, "Ar+ Mo measured");
        // Kinetic emission: zero below 3e4 m/s (a 300 eV Xe ion is ~21 km/s)
        check(SEE::ionKinetic(std::sqrt(2 * 300 * Q_E / M_XE)) == 0.0, "no kinetic SEE at 300 eV Xe");
        // Vaughan: peak delta_max at E_max for normal incidence
        near(SEE::vaughan(Mo.vaughanEmax_eV, 0.0, Mo), Mo.vaughanDeltaMax, 1e-12, "Vaughan peak");
        check(SEE::vaughan(10.0, 0.0, Mo) == 0.0, "Vaughan zero below E0");
        check(SEE::vaughan(200, 0.0, Mo) < SEE::vaughan(500, 0.0, Mo), "Vaughan rises to E_max");
        check(SEE::vaughan(2000, 0.0, Mo) < SEE::vaughan(500, 0.0, Mo), "Vaughan falls after E_max");
        check(SEE::vaughan(500, 1.0, Mo) > SEE::vaughan(500, 0.0, Mo), "Vaughan larger at oblique incidence");
        // Chung-Everhart sampler: median phi (untruncated), peak near phi/3
        std::mt19937 rng(7); std::uniform_real_distribution<double> U(0, 1);
        const double phi = 4.6;
        std::vector<double> e(200000);
        for (auto& x : e) x = SEE::chungEverhartEnergy(phi, 1.0 - U(rng), 1e9);
        std::nth_element(e.begin(), e.begin() + e.size() / 2, e.end());
        near(e[e.size() / 2] / phi, 1.0, 0.02, "Chung-Everhart median = phi");
        std::vector<int> hist(60, 0);
        for (double x : e) if (x < 6.0) hist[static_cast<int>(x / 0.1)]++;
        const int peak = static_cast<int>(std::max_element(hist.begin(), hist.end()) - hist.begin());
        near((peak + 0.5) * 0.1, phi / 3.0, 0.25, "Chung-Everhart peak = phi/3");
        double emax = 0;
        for (int k = 0; k < 10000; k++) emax = std::max(emax, SEE::chungEverhartEnergy(phi, 1.0 - U(rng)));
        check(emax <= 50.0 + 1e-9, "Chung-Everhart capped at 50 eV", emax, 50);
    });

    // 20. Per-particle weights and CEX splitting: charge, particle weight
    //     and sputter damage are conserved when CEX ions are split.
    run("CEX splitting conserves charge, weight and damage", [] {
        SimParams p;
        p.Lx = p.Ly = 1.0; p.Lz = 2.0; p.dx = p.dy = p.dz = 0.1;
        p.firstGridZ_mm = 0.0; p.dt = 1e-9;
        p.neutralDensity = 1e25;                 // collision probability ~1
        p.cexSplit = 8;
        Grid3D g; g.initialize(p);
        ParticleArray a;
        const int N = 50; const double W = 1000.0;
        for (int i = 0; i < N; i++)
            a.add(0.5, 0.5, 1.0, 0, 0, 4e4, Species::Ion, W);
        CollisionHandler ch; ch.seed(3);
        ch.processCEX(a, g, p);
        double wsum = 0; int ncex = 0;
        for (size_t i = 0; i < a.count; i++) {
            wsum += a.weight[i];
            ncex += a.species[i] == Species::CEX_Ion;
        }
        check(a.count == static_cast<size_t>(N * 8), "N x k particles after splitting", a.count, N * 8);
        check(ncex == N * 8, "all CEX", ncex, N * 8);
        int norig = 0;
        for (size_t i = 0; i < a.count; i++) norig += a.origin[i] == 2;
        check(norig == N * 8, "origin tag 2 (born downstream) on every split ion", norig, N * 8);
        near(wsum / (N * W), 1.0, 1e-12, "total weight conserved");
        // Deposited charge follows the per-particle weights
        ParticleManager pm;
        pm.accumulateCharge(a, g, +1.0, W);      // macroWeight argument must be ignored
        g.finalizeChargeDensity();
        const double cellV = std::pow(g.dx * 1e-3, 3);
        double total = 0.0;
        for (int iz = 0; iz < g.nz; iz++)
            for (int iy = 0; iy < g.ny; iy++)
                for (int ix = 0; ix < g.nx; ix++)
                    total += g.rho[g.idx(ix, iy, iz)] * g.nodeVolumeFraction(ix, iy, iz) * cellV;
        near(total / (Q_E * N * W), 1.0, 1e-9, "deposited charge = Q x total weight");
        // Damage uses each hit's weight: k hits of W/k = 1 hit of W
        Grid3D g2 = plates(0.0, 1.0, 1.0, 0.1);
        const size_t id = g2.idx(3, 3, 5); g2.isBound[id] = 1;
        ParticleManager::HitInfo one, split;
        one.hitIndices = {0}; one.hitEnergies_eV = {300.0};
        one.hitIx = {3}; one.hitIy = {3}; one.hitIz = {5}; one.hitWeight = {W};
        for (int j = 0; j < 8; j++) {
            split.hitIndices.push_back(j); split.hitEnergies_eV.push_back(300.0);
            split.hitIx.push_back(3); split.hitIy.push_back(3); split.hitIz.push_back(5);
            split.hitWeight.push_back(W / 8);
        }
        SimParams q; q.cellFailThreshold = 1e9; q.macroWeight = 12345.0;   // must not be used
        SputteringModel sm;
        Grid3D gA = g2, gB = g2;
        sm.accumulateDamage(gA, one, q); sm.accumulateDamage(gB, split, q);
        near(gB.damage[id] / gA.damage[id], 1.0, 1e-12, "8 hits of W/8 = 1 hit of W");
        const double want = SputteringModel::sputterYield(300.0, 1.0, q) * W /
                            (gridMaterial(q.gridMaterial).numberDensity() * std::pow(g2.dx * 1e-3, 3));
        near(gA.damage[id] / want, 1.0, 1e-12, "damage uses the hit weight, not macroWeight");
        a.alive[0] = 0; a.compact();
        check(a.origin[0] == 2 && a.count == static_cast<size_t>(N * 8 - 1), "compact keeps origin tags");
    });

    // Particle neutralizer placement: the auto plane lies downstream of the
    // grids and inside the domain for any Lz, explicit values are clamped
    // with a warning, injected electrons survive, and the Boltzmann plume
    // fluid is switched off while the particle neutralizer runs.
    run("Particle neutralizer placement and plume hand-off", [] {
        SimParams p;
        p.Lx = p.Ly = 2.0; p.Lz = 6.0; p.dx = p.dy = p.dz = 0.1;
        p.plasmaDensity = 1e16; p.electronTemp_eV = 3.0;
        GridOptic screen; screen.voltage_V = 1000; screen.thickness_mm = 0.5; screen.gap_mm = 1.0; screen.hole_radius_mm = 0.8;
        GridOptic accel;  accel.voltage_V = -200;  accel.thickness_mm = 1.0;  accel.gap_mm = 1.0;  accel.hole_radius_mm = 0.5;
        p.grids = {screen, accel};
        const double zExit = p.firstGridZ_mm + 0.5 + 1.0 + 1.0;
        Simulator3D sim;
        sim.buildDomain(p);
        const Grid3D& g = sim.getGrid();

        auto a = Simulator3D::resolveNeutralizer(p, g);  // auto defaults
        near(a.z_mm, zExit + 0.9 * (p.Lz - zExit), 1e-12, "auto z = 90% from grid exit to Lz");
        near(a.r_mm, 0.5 * p.Lx - p.dx, 1e-12, "auto r = half-width - dx");
        check(a.warning.empty(), "no warning for auto placement");

        SimParams q = p; q.neutX_mm = 9.0; q.neutR_mm = 3.0;  // old fixed values
        auto c = Simulator3D::resolveNeutralizer(q, g);
        near(c.z_mm, p.Lz - p.dx, 1e-12, "z beyond Lz clamped inside domain");
        near(c.r_mm, 0.5 * p.Lx - p.dx, 1e-12, "oversized radius clamped");
        check(!c.warning.empty(), "clamping is reported");

        q.neutX_mm = 1.0;  // upstream of the grids
        near(Simulator3D::resolveNeutralizer(q, g).z_mm, zExit + p.dz, 1e-12,
             "z upstream of grids moved just past the exit face");

        p.neutRate = 20;
        sim.step(p);
        check(sim.getElectronCount() >= p.neutRate, "neutralizer electrons survive injection",
              sim.getElectronCount(), p.neutRate);
        near(sim.getGrid().plumeDensity, 0.0, 0.0, "plume fluid off while neutralizer runs");
    });

    // Current-balanced neutralizer with a floating plume: electrons are
    // emitted at the extracted beam current (net ion flux through the last
    // grid's exit plane), so emission starts before the beam front reaches
    // z = Lz; with the auto radius they start inside the beam, drift
    // upstream from the injection plane and neutralise most of the
    // downstream ion charge, concentrated on the beam rather than spread
    // over the cell. (With a 0 V downstream face the accel-grid field sweeps
    // them out instead.)
    run("Current-balanced neutralizer mixes with the beam", [] {
        SimParams p;
        p.Lx = p.Ly = 2.0; p.Lz = 6.0; p.dx = p.dy = p.dz = 0.1;
        p.plasmaDensity = 1e16; p.electronTemp_eV = 3.0; p.rngSeed = 7;
        GridOptic screen; screen.voltage_V = 1000; screen.thickness_mm = 0.5; screen.gap_mm = 1.0; screen.hole_radius_mm = 0.8;
        GridOptic accel;  accel.voltage_V = -200;  accel.thickness_mm = 1.0;  accel.gap_mm = 1.0;  accel.hole_radius_mm = 0.5;
        p.grids = {screen, accel};
        p.neutCurrentBalance = true;
        Simulator3D sim;
        sim.buildDomain(p);
        check(sim.getGrid().downstreamNeumann, "downstream boundary floats with a neutralizer");
        const double zExit = p.firstGridZ_mm + 0.5 + 1.0 + 1.0;
        const double zInj = Simulator3D::resolveNeutralizer(p, sim.getGrid()).z_mm;
        // Emission tracks the beam leaving the grids, not the far face.
        bool checkedFront = false;
        double crossed = 0.0;
        for (int k = 0; k < 600; k++) {
            sim.step(p);
            crossed += sim.getBeamExitWeight();
            if (checkedFront) continue;
            double zFront = 0.0;
            const auto& I = sim.getIons();
            for (size_t j = 0; j < I.count; j++) if (I.alive[j]) zFront = std::max(zFront, I.z[j]);
            if (zFront > zExit + 1.0) {
                checkedFront = true;
                check(zFront < p.Lz - 0.5, "beam front still inside the domain", zFront, p.Lz - 0.5);
                check(crossed > 0.0, "beam current measured at the grid exit", crossed, 0.0);
                check(sim.getElectronCount() > 0, "electrons emitted before ions reach z = Lz",
                      sim.getElectronCount(), 0);
            }
        }
        check(checkedFront, "beam front passed the grid exit");
        double qi = 0, qe = 0, ze = 0, ne = 0;
        const auto& I = sim.getIons(); const auto& E = sim.getElectrons();
        for (size_t k = 0; k < I.count; k++) if (I.alive[k] && I.z[k] > zExit) qi += I.weight[k];
        for (size_t k = 0; k < E.count; k++) if (E.alive[k] && E.z[k] > zExit) { qe += E.weight[k]; ze += E.z[k]; ne++; }
        std::printf("    (downstream e-/ion charge %.0f%%, mean electron z %.2f mm, injected at %.2f mm)\n",
                    qi > 0 ? 100 * qe / qi : 0.0, ne > 0 ? ze / ne : 0.0, zInj);
        check(qi > 0 && qe / qi > 0.5, "electrons neutralise most of the downstream ion charge", qi > 0 ? qe / qi : 0, 0.5);
        check(ne > 0 && ze / ne < zInj - 0.3, "electrons fill the beam upstream of the auto plane", ne > 0 ? ze / ne : 0, zInj - 0.3);
        // No electron backstreaming: the accel grid's barrier holds them.
        double back = 0;
        for (size_t k = 0; k < E.count; k++)
            if (E.alive[k] && E.z[k] < zExit - accel.thickness_mm) back += E.weight[k];
        check(qe > 0 && back / qe < 0.05, "no electron backstreaming past the accel grid", qe > 0 ? back / qe : 1, 0.05);
        // Radial concentration: share of downstream electrons within the
        // accel aperture radius, vs a uniform spread and vs the same run
        // with plane injection uniformly over the cell (explicit Z and R),
        // which stays close to uniform.
        const double rA = accel.hole_radius_mm, cx = 0.5 * p.Lx, cy = 0.5 * p.Ly;
        auto shareInBeam = [&](const ParticleArray& A) {
            double in = 0, all = 0;
            for (size_t k = 0; k < A.count; k++)
                if (A.alive[k] && A.z[k] > zExit) {
                    all++;
                    if (std::hypot(A.x[k] - cx, A.y[k] - cy) < rA) in++;
                }
            return all > 0 ? in / all : 0.0;
        };
        const double fe = shareInBeam(E), fi = shareInBeam(I);
        SimParams q = p;
        q.neutX_mm = zInj; q.neutR_mm = 0.5 * p.Lx;
        Simulator3D simPlane;
        simPlane.buildDomain(q);
        for (int k = 0; k < 600; k++) simPlane.step(q);
        const double fePlane = shareInBeam(simPlane.getElectrons());
        const double uniform = PI * rA * rA / (p.Lx * p.Ly);
        std::printf("    (within r < %.1f mm: electrons %.0f%% (plane injection %.0f%%), ions %.0f%%, uniform %.0f%%)\n",
                    rA, 100 * fe, 100 * fePlane, 100 * fi, 100 * uniform);
        check(fe > 1.5 * uniform, "electrons concentrate on the beam", fe, 1.5 * uniform);
        check(fe > fePlane + 0.05, "more than with plane injection over the cell", fe, fePlane + 0.05);
    });

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
