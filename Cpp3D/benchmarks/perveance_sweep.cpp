// Divergence vs perveance benchmark against Aston (1977), NASA CR-135317.
//
// Runs the 3D PIC code on one aperture of a two-grid system (mirror side
// walls = periodic array), measures the beamlet current and the angle of
// every primary ion crossing a plane near the downstream boundary, and
// prints one CSV row per plasma density:
//
//   n0, I_hole_uA, NPPH_Xe, NPPH_ArEq, f_Child, alpha95_deg, crossings
//
// NPPH = (I_hole / V_T^1.5) (l_e / d_s)^2 with l_e = sqrt(l_g^2 + d_s^2/4)
// (Aston's definition; screen thickness not included). NPPH_ArEq is
// multiplied by sqrt(M_Xe / M_Ar), as Aston does for non-argon gases.
// alpha95 is the half-angle containing 95% of the current, as measured by
// Aston with a far-field probe rake (arctan[(R95 - R_B)/L]).
//
// usage: perveance_sweep [options] n0 [n0 ...]
//   --lg MM      grid gap l_g          (default 1.018, baseline l_g/d_s = 0.494)
//   --R  R       net/total voltage     (default 0.7)
//   --VT V       total voltage         (default 1100)
//   --VD V       discharge voltage     (default 40)
//   --Te eV      discharge Te          (default 5)
//   --dx MM      cell size             (default 0.0508 = d_s/40.6)
//   --warm N     steps before sampling (default 800)
//   --steps N    sampling steps        (default 600)
#include "core/Simulator3D.h"
#include "core/Constants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace BEMCS;

int main(int argc, char** argv) {
    // Aston baseline geometry (mm), Table / Appendix I of CR-135317
    double ds = 2.06, da = 1.32, ts = 0.381, ta = 0.762, lg = 1.018;
    double pitch = 2.54;                 // hole centre spacing
    double R = 0.7, VT = 1100.0, VD = 40.0, Te = 5.0, dx = 0.0508;
    int warm = 800, steps = 600;
    std::vector<double> densities;

    for (int i = 1; i < argc; i++) {
        auto next = [&]() { return std::atof(argv[++i]); };
        if (!std::strcmp(argv[i], "--lg")) lg = next();
        else if (!std::strcmp(argv[i], "--R")) R = next();
        else if (!std::strcmp(argv[i], "--VT")) VT = next();
        else if (!std::strcmp(argv[i], "--VD")) VD = next();
        else if (!std::strcmp(argv[i], "--Te")) Te = next();
        else if (!std::strcmp(argv[i], "--dx")) dx = next();
        else if (!std::strcmp(argv[i], "--warm")) warm = static_cast<int>(next());
        else if (!std::strcmp(argv[i], "--steps")) steps = static_cast<int>(next());
        else densities.push_back(std::atof(argv[i]));
    }
    if (densities.empty()) {
        std::fprintf(stderr, "usage: %s [options] n0 [n0 ...]\n", argv[0]);
        return 1;
    }

    const double Vn = R * VT;            // beam (plasma) potential
    const double Va = Vn - VT;           // accel grid
    const double le = std::sqrt(lg * lg + ds * ds / 4.0);
    const double geom = (le / ds) * (le / ds);
    const double arEq = std::sqrt(M_XE / (39.948 * AMU));
    const double npphMaxXe = (PI * EPS_0 / 9.0) * std::sqrt(2.0 * Q_E / M_XE);

    std::printf("# Aston two-grid benchmark: ds=%.3f da=%.3f ts=%.3f ta=%.3f lg=%.3f pitch=%.2f mm\n",
                ds, da, ts, ta, lg, pitch);
    std::printf("# VT=%.0f R=%.2f (Vp=%.0f, screen=%.0f, accel=%.0f) VD=%.0f Te=%.1f dx=%.4f\n",
                VT, R, Vn, Vn - VD, Va, VD, Te, dx);
    std::printf("n0,I_hole_uA,NPPH_Xe_nA,NPPH_ArEq_nA,f_Child,alpha95_deg,crossings,I_accel_uA\n");

    for (double n0 : densities) {
        SimParams p;
        p.Lx = p.Ly = pitch;
        p.firstGridZ_mm = 0.5;
        const double zExit = p.firstGridZ_mm + ts + lg + ta;
        p.Lz = std::ceil((zExit + 5.0) / dx) * dx;   // 5 mm drift region
        p.dx = p.dy = p.dz = dx;
        p.dt = 1e-9;
        p.plasmaDensity = n0;
        p.electronTemp_eV = Te;
        p.ionTemp_eV = 0.1;
        p.plasmaOffset_V = VD;          // plasma at anode potential = screen + VD
        p.neutralDensity = 0.0;         // divergence of primaries only
        p.injectFullCrossSection = true;
        p.plumeElectrons = true;
        p.simMode = SimParams::Erosion; // no thermal solve; with accelFactor 1
        p.accelFactor = 1.0;            // erosion is negligible (~1e-12/step)
        p.rngSeed = 11;

        GridOptic s; s.voltage_V = Vn - VD; s.thickness_mm = ts; s.gap_mm = lg; s.hole_radius_mm = ds / 2;
        GridOptic a; a.voltage_V = Va;      a.thickness_mm = ta; a.gap_mm = 1.0; a.hole_radius_mm = da / 2;
        p.grids = {s, a};

        Simulator3D sim;
        sim.buildDomain(p);
        for (int k = 0; k < warm; k++) {
            sim.step(p);
            if ((k + 1) % 100 == 0) {
                const auto& st = sim.getFieldSolveStats();
                std::fprintf(stderr, "  n0=%.3g warm %d: ions %d, Newton %d, CG %d, conv %d\n",
                             n0, k + 1, sim.getIonCount(), st.newtonIters, st.cgIters, st.converged);
            }
        }

        // Sample ions crossing z = zPlane during each step.
        const double zPlane = p.Lz - 0.5;
        std::vector<std::pair<double, double>> ang;   // (angle deg, weight)
        double charge = 0.0, accelCharge = 0.0;
        for (int k = 0; k < steps; k++) {
            sim.step(p);
            const auto& ec = sim.getElectrodeIonCurrent();
            if (ec.size() > 1) accelCharge += ec[1] * p.dt;
            const ParticleArray& I = sim.getIons();
            for (size_t i = 0; i < I.count; i++) {
                if (!I.alive[i] || I.species[i] != Species::Ion || I.vz[i] <= 0) continue;
                const double zPrev = I.z[i] - I.vz[i] * p.dt * 1000.0;
                if (I.z[i] < zPlane || zPrev >= zPlane) continue;
                const double vp = std::hypot(I.vx[i], I.vy[i]);
                ang.emplace_back(std::atan2(vp, I.vz[i]) * 180.0 / PI, I.weight[i]);
                charge += I.weight[i] * Q_E;
            }
        }
        const double Ihole = charge / (steps * p.dt);
        std::sort(ang.begin(), ang.end());
        double wTot = 0.0;
        for (auto& a2 : ang) wTot += a2.second;
        double acc = 0.0, a95 = NAN;
        for (auto& a2 : ang) {
            acc += a2.second;
            if (acc >= 0.95 * wTot) { a95 = a2.first; break; }
        }
        const double npph = Ihole / std::pow(VT, 1.5) * geom;
        std::printf("%.4g,%.2f,%.4f,%.4f,%.3f,%.2f,%zu,%.3f\n", n0, Ihole * 1e6, npph * 1e9,
                    npph * arEq * 1e9, npph / npphMaxXe, a95, ang.size(),
                    accelCharge / (steps * p.dt) * 1e6);
        std::fflush(stdout);
    }
    return 0;
}
