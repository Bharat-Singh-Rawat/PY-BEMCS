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
#include "core/ThermalSolver3D.h"
#include "core/Simulator3D.h"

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
        double atoms = MOLY_NUMBER_DENSITY * std::pow(g.dx * 1e-3, 3);
        double want = SputteringModel::sputterYield(500.0) * 1e6 * 1e3 / atoms;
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

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
