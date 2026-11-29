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
//   --warm N       warm-up steps (default 2000)
//   --steps N      averaging steps (default 6000)
//   --farL MM      far-plume CEX source (default 0 = off): CEX ions created
//                  along an equivalent length MM of plume beyond the domain,
//                  half of them returning towards the grid. In a periodic
//                  cell the plume is flat, so ions born there cannot get
//                  back on their own; in the thruster the plume-scale
//                  potential returns them (Farnell 2007 "Region 4", the
//                  global CEX current). Goebel & Katz give an effective CEX
//                  collection length of ~30 mm.
//                  Rate = 1/2 (I_beam/e) n_down sigma(E_beam) L.
//   --farE EV      their axial energy towards the grid (default 2 = plume Te)
//   --farZ MM      injection plane, mm downstream of the accel face
//                  (default 2: beyond it the plume potential is flat)
//   --split K      split each new CEX ion into K ions of weight W/K
//                  (default 32): K times the statistics of CEX erosion
//   --dt NS        time step in ns (default 0.5)
//   --angular wei|yamamura|none   (default wei)
//   --yield eckstein|yt|legacy    (default eckstein)
//   --out DIR      output directory (default nstar_out)
//   --plumeV V     beam-plasma potential the plume electrons are referenced
//                  to (default 12 V; Goebel & Katz 2008 use 12 V at TH15,
//                  Wirz et al. 2008 15 V). The neutraliser pins it in the
//                  real thruster; a floating plume would sink towards the
//                  accel voltage and CEX ions would hit the grid far too
//                  slowly.
//   --snap N       every N steps write DIR/snap.bin for tools/live_nstar.py
//                  (potential slice, ion sample, damage so far)
//
// Writes DIR/hits.bin: every ion impact on the accel grid during the
// averaging phase (float32 x, y, z [mm], E [eV, physical], cos(theta),
// weight, origin), so erosion maps for other yield / angular models can be
// computed afterwards with benchmarks/nstar_rehit, without re-running.
// The last field is the ion's origin: 0 beam, 1 CEX born upstream of the
// accel exit (gap, apertures), 2 CEX born downstream in the domain,
// 3 far-plume source.
// Writes DIR/summary.txt, DIR/rate_map.csv (x, y, erosion rate um/khr,
// solid flag), DIR/profile_BB.csv and DIR/profile_AA.csv, and
// DIR/progress.csv (step, beam current, accel current, ...).
#include "core/Simulator3D.h"
#include "core/Constants.h"
#include "core/CollisionHandler.h"
#include <random>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace BEMCS;

int main(int argc, char** argv) {
    double n0 = 5.6e17, Te = 5.0, VD = 25.0, Vs = 1100.0, Va = -180.0;
    double gap = 0.306, dx = 0.03, drift = 6.0, upstream = 1.0;
    double nGap = 9e18, nDown = 7.5e17, dtNs = 0.5, plumeV = 12.0;
    int warm = 2000, steps = 6000, snapEvery = 0, split = 32;
    double farL = 0.0, farE = 2.0, farZ = 2.0;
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
        else if (arg("--plumeV")) plumeV = std::atof(argv[++i]);
        else if (arg("--snap")) snapEvery = std::atoi(argv[++i]);
        else if (arg("--split")) split = std::atoi(argv[++i]);
        else if (arg("--farL")) farL = std::atof(argv[++i]);
        else if (arg("--farE")) farE = std::atof(argv[++i]);
        else if (arg("--farZ")) farZ = std::atof(argv[++i]);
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
    p.plumeFloating = false;       // plume referenced to the beam plasma potential
    p.plumeV_V = plumeV;
    p.plumeTe_eV = 2.0;            // beam plasma Te (Goebel & Katz 2008)
    p.dt = dtNs * 1e-9;
    p.simMode = SimParams::Erosion;
    p.accelFactor = 1.0;
    p.cellFailThreshold = 1e30;    // accumulate damage, never remove cells
    p.rngSeed = 11;
    p.cexSplit = split;
    // Electron-induced SEE off: it does not change ion sputtering, and
    // secondaries accelerated onto the screen (~1.3 keV) would move several
    // cells per step with the artificial electron mass.
    p.seeFromElectrons = false;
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

    const auto tic = std::chrono::steady_clock::now();
    auto wall = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    };
    Simulator3D sim;
    sim.buildDomainFromMasks(p, masks, {Vs, Va});
    std::printf("NSTAR cell %.3f x %.3f x %.3f mm, %d x %d x %d nodes (%.2f M)\n", Lx, Ly, p.Lz,
                nx, ny, nz, probe.totalCells / 1e6);

    // Injected ion current (same formula as ParticleManager::injectIons)
    const double vB = std::sqrt(Q_E * Te / M_XE);
    const double Iinj = Q_E * 0.61 * n0 * vB * (Lx * 1e-3) * (Ly * 1e-3);

    // Resolution estimate: erosion rate that one CEX hit in one column
    // represents over the averaging window (Y ~ 0.4 at ~190 eV, oblique).
    {
        const double W = Iinj * p.dt / (Q_E * 500.0);
        const double atoms = gridMaterial(p.gridMaterial).numberDensity() * std::pow(dx * 1e-3, 3);
        const double depthPerHit_um = 0.4 * (W / split) / atoms * dx * 1e3;
        const double ratePerHit = depthPerHit_um / (steps * p.dt) * 3.6e6;
        std::printf("statistics: macro weight %.0f, CEX weight %.0f (split %d); one CEX hit per\n"
                    "  column = %.2f um/khr over %d steps -> a 25 um/khr pit needs ~%.0f hits/column,\n"
                    "  a 5.4 um/khr groove ~%.0f hits/column\n",
                    W, W / split, split, ratePerHit, steps, 25.0 / ratePerHit, 5.4 / ratePerHit);
    }

    // Beam current: flux of primary ions through a slab downstream of the
    // accel grid, I = q W sum(v_z) / slab thickness. (Not injected minus
    // collected: ~10% of injected ions start with v_z < 0 and are lost at
    // the plasma face.)
    const double zb0 = za1 + 1.0, zb1 = std::min(za1 + 3.0, p.Lz - 2 * dx);
    auto beamCurrent = [&]() {
        const ParticleArray& I = sim.getIons();
        double sv = 0;
        for (size_t i = 0; i < I.count; i++)
            if (I.alive[i] && I.species[i] == Species::Ion && I.z[i] >= zb0 && I.z[i] < zb1)
                sv += I.vz[i] * I.weight[i];
        return Q_E * sv / ((zb1 - zb0) * 1e-3);
    };
    double sumBeam = 0;

    // Far-plume CEX source (see --farL)
    std::mt19937 frng(97);
    std::uniform_real_distribution<double> fu(0.0, 1.0);
    std::normal_distribution<double> fn(0.0, 1.0);
    const double sigBeam = CollisionHandler::cexCrossSection(Vs + VD);
    const double vth = std::sqrt(K_B * p.neutralTemp_K / M_XE);
    const double vIn = std::sqrt(2.0 * farE * Q_E / M_XE);
    double farCarry = 0.0, farInjected = 0.0;
    auto farSource = [&](double Ibeam) {
        if (farL <= 0.0 || Ibeam <= 0.0) return;
        const double rate = 0.5 * (Ibeam / Q_E) * nDown * sigBeam * (farL * 1e-3);   // ions/s
        const double w = sim.getIons().count ? (Iinj * p.dt / (Q_E * 500.0)) / split : 1.0;
        farCarry += rate * p.dt / w;
        int nNew = static_cast<int>(farCarry);
        farCarry -= nNew;
        ParticleArray& ions = sim.getIonsMutable();
        for (int j = 0; j < nNew; j++) {
            ions.add(Lx * fu(frng), Ly * fu(frng), za1 + farZ, vth * fn(frng), vth * fn(frng),
                     -vIn + vth * fn(frng), Species::CEX_Ion, w, 3);
            farInjected += w;
        }
    };
    FILE* hitsFile = std::fopen((out + "/hits.bin").c_str(), "wb");

    // Live snapshot for tools/live_nstar.py (written to a temp file, then
    // renamed so the viewer never reads a half-written file).
    const int iySlice = static_cast<int>(std::lround(0.5 * Ly / dx));   // through the centre hole
    auto writeSnap = [&](int step) {
        const std::string tmp = out + "/snap.tmp", fin = out + "/snap.bin";
        FILE* sf = std::fopen(tmp.c_str(), "wb");
        if (!sf) return;
        const Grid3D& G = sim.getGrid();
        int32_t hdr[5] = {1, step, nx, ny, nz};
        double geo[8] = {dx, Lx, Ly, p.Lz, za0, za1, zs0, ts};
        std::fwrite(hdr, 4, 5, sf); std::fwrite(geo, 8, 8, sf);
        int32_t ph[2] = {warm, warm + steps};
        std::fwrite(ph, 4, 2, sf);
        std::vector<float> V(static_cast<size_t>(nz) * nx);
        std::vector<uint8_t> S(static_cast<size_t>(nz) * nx);
        for (int iz = 0; iz < nz; iz++)
            for (int ix = 0; ix < nx; ix++) {
                const size_t id = G.idx(ix, iySlice, iz);
                V[static_cast<size_t>(iz) * nx + ix] = static_cast<float>(G.V[id]);
                S[static_cast<size_t>(iz) * nx + ix] = G.isBound[id];
            }
        std::fwrite(V.data(), 4, V.size(), sf); std::fwrite(S.data(), 1, S.size(), sf);
        // Damage depth so far per (x, y) column of the accel grid [um]
        std::vector<float> D(static_cast<size_t>(nx) * ny, 0.0f);
        const auto& am = G.originalGridMasks[1];
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                double d = 0;
                for (int iz = static_cast<int>(za0 / dx); iz <= static_cast<int>(za1 / dx) + 1 && iz < nz; iz++) {
                    const size_t id = G.idx(ix, iy, iz);
                    if (am[id]) d += G.damage[id] * dx * 1e3;
                }
                D[static_cast<size_t>(iy) * nx + ix] = static_cast<float>(d);
            }
        std::fwrite(D.data(), 4, D.size(), sf);
        // Ion sample: all CEX ions plus up to 20,000 beam ions
        const ParticleArray& I = sim.getIons();
        size_t nBeam = 0;
        for (size_t i = 0; i < I.count; i++) if (I.alive[i] && I.species[i] == Species::Ion) nBeam++;
        const size_t stride = std::max<size_t>(1, nBeam / 20000);
        std::vector<float> P;
        size_t kb = 0;
        for (size_t i = 0; i < I.count; i++) {
            if (!I.alive[i]) continue;
            const bool cex = I.species[i] == Species::CEX_Ion;
            if (!cex && (kb++ % stride)) continue;
            const double E = 0.5 * M_XE * (I.vx[i] * I.vx[i] + I.vy[i] * I.vy[i] + I.vz[i] * I.vz[i]) / Q_E;
            P.insert(P.end(), {static_cast<float>(I.x[i]), static_cast<float>(I.y[i]),
                               static_cast<float>(I.z[i]), static_cast<float>(E), cex ? 1.0f : 0.0f});
        }
        int32_t np = static_cast<int32_t>(P.size() / 5);
        std::fwrite(&np, 4, 1, sf); std::fwrite(P.data(), 4, P.size(), sf);
        double tAvg = step > warm ? (step - warm) * p.dt : 0.0;
        std::fwrite(&tAvg, 8, 1, sf);
        std::fclose(sf);
        std::rename(tmp.c_str(), fin.c_str());
    };

    FILE* prog = std::fopen((out + "/progress.csv").c_str(), "w");
    std::fprintf(prog, "step,ions,cex_ions,electrons,I_screen_mA,I_accel_mA,I_beam_mA,div95_deg,saddle_V,plume_mean_V\n");
    double sumScreen = 0, sumAccel = 0; int nAvg = 0;
    Grid3D& g = sim.getGrid();

    for (int k = 1; k <= warm + steps; k++) {
        if (k == warm + 1) std::fill(g.damage.begin(), g.damage.end(), 0.0);
        sim.step(p);
        farSource(beamCurrent());
        const auto& I = sim.getElectrodeIonCurrent();
        const double beam = beamCurrent();
        if (k > warm) { sumScreen += I[0]; sumAccel += I[1]; sumBeam += beam; nAvg++; }
        if (k > warm) {
            // Record accel-grid impacts (incidence angle as in SputteringModel)
            const auto& H = sim.getLastIonHits();
            const auto& am = g.originalGridMasks[1];
            for (size_t h = 0; h < H.hitIndices.size(); h++) {
                const size_t id = g.idx(H.hitIx[h], H.hitIy[h], H.hitIz[h]);
                if (!am[id]) continue;
                double cosT = 1.0, nrm[3];
                if (g.surfaceNormal(H.hitIx[h], H.hitIy[h], H.hitIz[h], nrm)) {
                    const double vx = H.hitVx[h], vy = H.hitVy[h], vz = H.hitVz[h];
                    const double v = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (v > 0) cosT = std::clamp(-(vx * nrm[0] + vy * nrm[1] + vz * nrm[2]) / v, 0.0, 1.0);
                }
                const float rec[7] = {static_cast<float>(H.hitIx[h] * dx), static_cast<float>(H.hitIy[h] * dx),
                                      static_cast<float>(H.hitIz[h] * dx),
                                      static_cast<float>(H.hitEnergies_eV[h] * p.dimScaleFactor),
                                      static_cast<float>(cosT), static_cast<float>(H.hitWeight[h]),
                                      static_cast<float>(H.hitOrigin[h])};
                std::fwrite(rec, 4, 7, hitsFile);
            }
        }
        if (snapEvery > 0 && k % snapEvery == 0) writeSnap(k);
        if (k % 100 == 0) {
            // Actual mean potential over the last 2 mm of the domain
            double vs = 0; size_t vn = 0;
            for (int iz = static_cast<int>((p.Lz - 2.0) / dx); iz < nz; iz++)
                for (int iy = 0; iy < ny; iy++)
                    for (int ix = 0; ix < nx; ix++) {
                        const size_t id = g.idx(ix, iy, iz);
                        if (!g.isBound[id]) { vs += g.V[id]; vn++; }
                    }
            const ParticleArray& IA = sim.getIons();
            int ncex = 0;
            for (size_t i = 0; i < IA.count; i++) ncex += IA.alive[i] && IA.species[i] == Species::CEX_Ion;
            std::fprintf(prog, "%d,%d,%d,%d,%.5f,%.6f,%.5f,%.2f,%.1f,%.1f\n", k, sim.getIonCount(), ncex,
                         sim.getElectronCount(), I[0] * 1e3, I[1] * 1e3, beam * 1e3,
                         sim.getBeamDivergence(p), sim.getSaddlePointPotential(p), vn ? vs / vn : 0.0);
            std::fflush(prog);
            if (k % 500 == 0)
                std::printf("step %6d  ions %7d  I_accel %.4f mA  I_beam %.4f mA\n", k,
                            sim.getIonCount(), I[1] * 1e3, beam * 1e3);
            std::fflush(stdout);
        }
    }
    std::fclose(prog);
    std::fclose(hitsFile);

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

    FILE* info = std::fopen((out + "/run_info.txt").c_str(), "w");
    std::fprintf(info, "%d %d %.10g %.10g %.10g %.10g %d %.10g\n", nx, ny, dx, Lx, Ly, T, steps, p.dt);
    std::fclose(info);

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
    const double Ibeam = sumBeam / nAvg;
    (void)Iinj;
    f = std::fopen((out + "/summary.txt").c_str(), "w");
    for (FILE* o : {stdout, f}) {
        std::fprintf(o, "n0 %.3g m^-3, Te %.1f eV, Va %.0f V, gap %.3f mm, dx %.3f mm, dt %.2f ns\n",
                     n0, Te, Va, gap, dx, dtNs);
        std::fprintf(o, "yield %s, angular %s, nGap %.2g, nDown %.2g, drift %.1f mm, plume %.1f V\n",
                     yieldModel.c_str(), angular.c_str(), nGap, nDown, drift, plumeV);
        std::fprintf(o, "averaging time %.3g s (%d steps)\n", T, steps);
        std::fprintf(o, "beam current per cell %.4f mA = %.4f mA per hole (2 holes per cell)\n",
                     Ibeam * 1e3, Ibeam * 1e3 / 2);
        std::fprintf(o, "accel impingement per cell %.5f mA (%.3f%% of beam)\n", Iaccel * 1e3,
                     100 * Iaccel / Ibeam);
        if (farL > 0)
            std::fprintf(o, "far-plume CEX source: L %.1f mm, %.1f eV at %.1f mm, injected %.4g real ions"
                         " = %.5f mA average\n", farL, farE, farZ, farInjected,
                         farInjected * Q_E / ((warm + steps) * p.dt) * 1e3);
        std::fprintf(o, "pit rate %.2f um/khr, mid-groove rate %.2f um/khr, max web rate %.2f um/khr\n",
                     pit, groove, webMax);
        std::fprintf(o, "wall time %.0f s (%.2f h) for %d steps, %.2f M nodes, %d OpenMP threads\n",
                     wall(), wall() / 3600.0, warm + steps, probe.totalCells / 1e6,
#ifdef _OPENMP
                     omp_get_max_threads()
#else
                     1
#endif
                     );
    }
    std::fclose(f);
    return 0;
}
