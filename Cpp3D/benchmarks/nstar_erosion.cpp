// NSTAR accelerator-grid erosion benchmark (pits and grooves).
//
// One rectangular cell of the hexagonal NSTAR aperture lattice (centre hole
// plus four quarter holes, mirror side walls = the whole periodic array) at
// the TH15 full-power point. After a warm-up the sputter damage is
// accumulated without removing cells, giving the erosion-rate map of the
// accel grid. Both the 8,200 h LDT and the ELT found pit and groove depths
// growing about linearly with time (Polk et al. 1997/1999, Anderson et al.
// 2004), so depth(t) = rate * t.
//
// Geometry: Farnell (2007) Table 7.4 / Anderson et al. AIAA-2004-3610:
//   pitch 2.216 mm, screen 0.381 mm thick, hole 1.91 mm (cusp) / 2.06 mm
//   (faces), accel 0.510 mm thick, hole 1.146 mm (cusp) / 1.350 mm (faces),
//   hot gap 0.306 mm (TH15), molybdenum.
// Operating point TH15: 1100 V, -180 V, centre beamlet 0.233 mA (Farnell),
//   neutral density 9e18 m^-3 in the gap (Goebel & Katz 2008 sec. 5.6.2) and
//   7.5e17 m^-3 downstream (Wirz et al. 2008, Table 1, ELT segment 2).
//
// usage: nstar_erosion [options]
//   --n0 M3        upstream plasma density (default 5.6e17)
//   --Te eV        discharge electron temperature (default 5)
//   --VD V         discharge voltage (default 25)
//   --Va V         accel voltage (default -180)
//   --gap MM       hot grid gap (default 0.306)
//   --dx MM        cell size (default 0.03)
//   --drift MM     domain length downstream of the accel grid (default 6)
//   --nGap M3      neutral density upstream of the accel exit (default 9e18)
//   --nDown M3     neutral density downstream (default 7.5e17)
//   --warm N       warm-up steps (default 3000)
//   --steps N      averaging steps (default 5000)
//   --dt NS        time step in ns (default 0.5)
//   --angular wei|yamamura|none   (default wei)
//   --yield eckstein|yt|legacy    (default eckstein)
//   --out DIR      output directory (default nstar_out)
//
// Writes DIR/summary.txt, DIR/rate_map.csv (x, y, erosion rate um/khr,
// solid flag), DIR/profile_BB.csv and DIR/profile_AA.csv, and
// DIR/progress.csv (step, beam current, accel current, ...).
#include "core/Simulator3D.h"
#include "core/Constants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace BEMCS;

int main(int argc, char** argv) {
    double n0 = 5.6e17, Te = 5.0, VD = 25.0, Vs = 1100.0, Va = -180.0;
    double gap = 0.306, dx = 0.03, drift = 6.0, upstream = 1.0;
    double nGap = 9e18, nDown = 7.5e17, dtNs = 0.5;
    int warm = 3000, steps = 5000;
    std::string out = "nstar_out", angular = "wei", yieldModel = "eckstein";
    for (int i = 1; i < argc; i++) {
        auto arg = [&](const char* k) { return !std::strcmp(argv[i], k) && i + 1 < argc; };
        if (arg("--n0")) n0 = std::atof(argv[++i]);
        else if (arg("--Te")) Te = std::atof(argv[++i]);
        else if (arg("--VD")) VD = std::atof(argv[++i]);
        else if (arg("--Va")) Va = std::atof(argv[++i]);
        else if (arg("--gap")) gap = std::atof(argv[++i]);
        else if (arg("--dx")) dx = std::atof(argv[++i]);
        else if (arg("--drift")) drift = std::atof(argv[++i]);
        else if (arg("--nGap")) nGap = std::atof(argv[++i]);
        else if (arg("--nDown")) nDown = std::atof(argv[++i]);
        else if (arg("--warm")) warm = std::atoi(argv[++i]);
        else if (arg("--steps")) steps = std::atoi(argv[++i]);
        else if (arg("--dt")) dtNs = std::atof(argv[++i]);
        else if (arg("--angular")) angular = argv[++i];
        else if (arg("--yield")) yieldModel = argv[++i];
        else if (arg("--out")) out = argv[++i];
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    mkdir(out.c_str(), 0755);

    // ── Geometry ────────────────────────────────────────────────────────
    const double pitch = 2.216;
    const double ts = 0.381, rsIn = 1.910 / 2, rsOut = 2.063 / 2;
    const double ta = 0.510, raIn = 1.146 / 2, raOut = 1.350 / 2;
    const double Lx = pitch, Ly = pitch * std::sqrt(3.0);
    // Hole centres of the cell (corners + centre) = hexagonal lattice
    const double hc[5][2] = {{0, 0}, {Lx, 0}, {0, Ly}, {Lx, Ly}, {Lx / 2, Ly / 2}};

    SimParams p;
    p.Lx = Lx; p.Ly = Ly;
    p.firstGridZ_mm = upstream;
    p.Lz = upstream + ts + gap + ta + drift;
    p.dx = p.dy = p.dz = dx;
    GridOptic gs; gs.voltage_V = Vs; gs.thickness_mm = ts; gs.gap_mm = gap; gs.hole_radius_mm = rsIn;
    GridOptic ga; ga.voltage_V = Va; ga.thickness_mm = ta; ga.gap_mm = 1.0; ga.hole_radius_mm = raIn;
    p.grids = {gs, ga};
    p.plasmaDensity = n0;
    p.electronTemp_eV = Te;
    p.plasmaOffset_V = VD;
    p.neutralDensity = nGap;
    p.neutralDensityDownstream = nDown;
    p.injectFullCrossSection = true;
    p.downstreamNeumann = true;
    p.plumeElectrons = true;
    p.plumeFloating = true;
    p.plumeTe_eV = 2.0;            // beam plasma Te (Goebel & Katz 2008)
    p.dt = dtNs * 1e-9;
    p.simMode = SimParams::Erosion;
    p.accelFactor = 1.0;
    p.cellFailThreshold = 1e30;    // accumulate damage, never remove cells
    p.rngSeed = 11;
    p.gridMaterial = GridMaterialId::Molybdenum;
    p.sputterAngular = angular == "yamamura" ? SimParams::SputterAngular::Yamamura
                     : angular == "none" ? SimParams::SputterAngular::None
                                         : SimParams::SputterAngular::Wei;
    p.sputterYield = yieldModel == "yt" ? SimParams::SputterYield::YamamuraTawara
                   : yieldModel == "legacy" ? SimParams::SputterYield::Legacy
                                            : SimParams::SputterYield::EcksteinFit;

    Grid3D probe; probe.initialize(p);
    const int nx = probe.nx, ny = probe.ny, nz = probe.nz;
    std::vector<std::vector<uint8_t>> masks(2, std::vector<uint8_t>(probe.totalCells, 0));
    auto inHole = [&](double x, double y, double r) {
        for (auto& c : hc) if (std::hypot(x - c[0], y - c[1]) < r) return true;
        return false;
    };
    // Chemically etched holes: narrowest at mid-thickness (cusp), widening
    // linearly to the outer diameter at both faces.
    auto radius = [](double z, double z0, double t, double rIn, double rOut) {
        return rIn + (rOut - rIn) * std::abs(z - (z0 + 0.5 * t)) / (0.5 * t);
    };
    const double zs0 = upstream, za0 = upstream + ts + gap, za1 = za0 + ta;
    for (int iz = 0; iz < nz; iz++) {
        const double z = iz * dx;
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                const double x = ix * dx, y = iy * dx;
                const size_t id = probe.idx(ix, iy, iz);
                if (z >= zs0 && z <= zs0 + ts && !inHole(x, y, radius(z, zs0, ts, rsIn, rsOut)))
                    masks[0][id] = 1;
                if (z >= za0 && z <= za1 && !inHole(x, y, radius(z, za0, ta, raIn, raOut)))
                    masks[1][id] = 1;
            }
    }

    Simulator3D sim;
    sim.buildDomainFromMasks(p, masks, {Vs, Va});
    std::printf("NSTAR cell %.3f x %.3f x %.3f mm, %d x %d x %d nodes (%.2f M)\n", Lx, Ly, p.Lz,
                nx, ny, nz, probe.totalCells / 1e6);

    // Injected ion current (same formula as ParticleManager::injectIons)
    const double vB = std::sqrt(Q_E * Te / M_XE);
    const double Iinj = Q_E * 0.61 * n0 * vB * (Lx * 1e-3) * (Ly * 1e-3);

    FILE* prog = std::fopen((out + "/progress.csv").c_str(), "w");
    std::fprintf(prog, "step,ions,I_screen_mA,I_accel_mA,I_beam_mA,div95_deg,min_axis_V\n");
    double sumScreen = 0, sumAccel = 0; int nAvg = 0;
    Grid3D& g = sim.getGrid();

    for (int k = 1; k <= warm + steps; k++) {
        if (k == warm + 1) std::fill(g.damage.begin(), g.damage.end(), 0.0);
        sim.step(p);
        const auto& I = sim.getElectrodeIonCurrent();
        if (k > warm) { sumScreen += I[0]; sumAccel += I[1]; nAvg++; }
        if (k % 100 == 0) {
            const double beam = Iinj - I[0] - I[1];
            std::fprintf(prog, "%d,%d,%.5f,%.6f,%.5f,%.2f,%.1f\n", k, sim.getIonCount(),
                         I[0] * 1e3, I[1] * 1e3, beam * 1e3, sim.getBeamDivergence(p),
                         sim.getSaddlePointPotential(p));
            std::fflush(prog);
            if (k % 500 == 0)
                std::printf("step %6d  ions %7d  I_accel %.4f mA  I_beam %.4f mA\n", k,
                            sim.getIonCount(), I[1] * 1e3, beam * 1e3);
            std::fflush(stdout);
        }
    }
    std::fclose(prog);

    // ── Erosion-rate map of the accel grid ──────────────────────────────
    // Volume removed per unit area in each (x, y) column of accel material
    // = sum(damage * dz) over the column, over the averaging time.
    const double T = steps * p.dt;                       // [s]
    const double toUmPerKh = 1e3 * 3.6e6 / T;            // mm over T -> um/khr
    const auto& am = g.originalGridMasks[1];
    std::vector<double> rate(static_cast<size_t>(nx) * ny, 0.0);
    std::vector<uint8_t> solid(static_cast<size_t>(nx) * ny, 0);
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            double d = 0; bool any = false, through = true;
            for (int iz = 0; iz < nz; iz++) {
                const size_t id = g.idx(ix, iy, iz);
                if (!am[id]) continue;
                any = true;
                d += g.damage[id] * dx;
            }
            // Column solid through the whole accel thickness = web (not hole/barrel)
            for (double z = za0 + 0.5 * dx; z < za1 - 0.5 * dx; z += dx)
                if (!am[g.idx(ix, iy, static_cast<int>(std::lround(z / dx)))]) { through = false; break; }
            rate[static_cast<size_t>(iy) * nx + ix] = d * toUmPerKh;
            solid[static_cast<size_t>(iy) * nx + ix] = any && through;
        }
    // Mirror symmetry of the cell (x -> Lx - x, y -> Ly - y): average the
    // four images to reduce Monte Carlo noise.
    std::vector<double> sym(rate.size(), 0.0);
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            const int jx = nx - 1 - ix, jy = ny - 1 - iy;
            auto at = [&](int a, int b) { return rate[static_cast<size_t>(b) * nx + a]; };
            sym[static_cast<size_t>(iy) * nx + ix] =
                0.25 * (at(ix, iy) + at(jx, iy) + at(ix, jy) + at(jx, jy));
        }

    FILE* f = std::fopen((out + "/rate_map.csv").c_str(), "w");
    std::fprintf(f, "x_mm,y_mm,rate_um_per_khr,rate_raw,web\n");
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            const size_t q = static_cast<size_t>(iy) * nx + ix;
            std::fprintf(f, "%.4f,%.4f,%.4f,%.4f,%d\n", ix * dx, iy * dx, sym[q], rate[q], solid[q]);
        }
    std::fclose(f);

    // B-B (hole - web - pit - groove - pit - web - hole): the groove between
    // the corner holes (0,0) and (Lx,0) runs along x = Lx/2 from the pit at
    // (Lx/2, Ly/6) through mid-groove (Lx/2, 0) to the mirror pit at
    // (Lx/2, -Ly/6). The path starts at the centre hole (Lx/2, Ly/2), goes
    // down to y = 0 and back up its mirror image: 2 x Ly/2 = 3.84 mm,
    // the hole spacing of the measured B-B scans.
    const int ixMid = static_cast<int>(std::lround(0.5 * Lx / dx));
    f = std::fopen((out + "/profile_BB.csv").c_str(), "w");
    std::fprintf(f, "s_mm,rate_um_per_khr,web\n");
    // Path: y from Ly/2 (centre hole) down to 0, then mirrored back up to Ly/2
    const int iyC = static_cast<int>(std::lround(0.5 * Ly / dx));
    for (int k = 0, iy = iyC; iy >= 0; iy--, k++) {
        const size_t q = static_cast<size_t>(iy) * nx + ixMid;
        std::fprintf(f, "%.4f,%.4f,%d\n", k * dx, sym[q], solid[q]);
    }
    for (int k = iyC + 1, iy = 1; iy <= iyC; iy++, k++) {
        const size_t q = static_cast<size_t>(iy) * nx + ixMid;
        std::fprintf(f, "%.4f,%.4f,%d\n", k * dx, sym[q], solid[q]);
    }
    std::fclose(f);

    // A-A: across the bridge between the corner holes (0,0) and (Lx,0),
    // along y = 0 from one hole centre to the other.
    f = std::fopen((out + "/profile_AA.csv").c_str(), "w");
    std::fprintf(f, "x_mm,rate_um_per_khr,web\n");
    for (int ix = 0; ix < nx; ix++)
        std::fprintf(f, "%.4f,%.4f,%d\n", ix * dx, sym[ix], solid[ix]);
    std::fclose(f);

    // Pit (triple point) and mid-groove rates
    auto rateAt = [&](double x, double y) {
        const int ix = std::clamp(static_cast<int>(std::lround(x / dx)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround(y / dx)), 0, ny - 1);
        // max over a small neighbourhood (pits are small)
        double m = 0;
        for (int a = -2; a <= 2; a++)
            for (int b = -2; b <= 2; b++) {
                const int jx = std::clamp(ix + a, 0, nx - 1), jy = std::clamp(iy + b, 0, ny - 1);
                if (solid[static_cast<size_t>(jy) * nx + jx]) m = std::max(m, sym[static_cast<size_t>(jy) * nx + jx]);
            }
        return m;
    };
    const double pit = rateAt(Lx / 2, Ly / 6), groove = rateAt(Lx / 2, 0.0);
    double webMax = 0;
    for (size_t q = 0; q < sym.size(); q++) if (solid[q]) webMax = std::max(webMax, sym[q]);

    const double Iscreen = sumScreen / nAvg, Iaccel = sumAccel / nAvg;
    const double Ibeam = Iinj - Iscreen - Iaccel;
    f = std::fopen((out + "/summary.txt").c_str(), "w");
    for (FILE* o : {stdout, f}) {
        std::fprintf(o, "n0 %.3g m^-3, Te %.1f eV, Va %.0f V, gap %.3f mm, dx %.3f mm, dt %.2f ns\n",
                     n0, Te, Va, gap, dx, dtNs);
        std::fprintf(o, "yield %s, angular %s, nGap %.2g, nDown %.2g, drift %.1f mm\n",
                     yieldModel.c_str(), angular.c_str(), nGap, nDown, drift);
        std::fprintf(o, "averaging time %.3g s (%d steps)\n", T, steps);
        std::fprintf(o, "beam current per cell %.4f mA = %.4f mA per hole (2 holes per cell)\n",
                     Ibeam * 1e3, Ibeam * 1e3 / 2);
        std::fprintf(o, "accel impingement per cell %.5f mA (%.3f%% of beam)\n", Iaccel * 1e3,
                     100 * Iaccel / Ibeam);
        std::fprintf(o, "pit rate %.2f um/khr, mid-groove rate %.2f um/khr, max web rate %.2f um/khr\n",
                     pit, groove, webMax);
    }
    std::fclose(f);
    return 0;
}
