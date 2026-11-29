// Recompute the NSTAR accel-grid erosion-rate map from the recorded impacts
// (DIR/hits.bin, written by nstar_erosion) for any sputter yield and angular
// model, using the same model functions as the simulation.
//
// usage: nstar_rehit DIR YIELD ANGULAR [SCALE] [--origins]
//   --origins  also write one rate map per ion origin
//              (DIR/rate_map_<YIELD>_<ANGULAR>_o<k>.csv, k = 0 beam,
//              1 CEX gap/apertures, 2 CEX downstream, 3 far-plume source)
//              and DIR/origins_<YIELD>_<ANGULAR>.txt with, per origin, the
//              impact current per cell [A] and sputtered atoms/s on the
//              downstream face and on the aperture walls (for calibration)
//   YIELD    eckstein | yt | legacy
//   ANGULAR  wei | yamamura | none
//   SCALE    optional factor on the yield (e.g. to bracket measured data)
// Writes DIR/rate_map_<YIELD>_<ANGULAR>.csv in the rate_map.csv format
// (web flags copied from DIR/rate_map.csv) and prints pit / groove rates.
#include "core/SputteringModel.h"
#include "core/Materials.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace BEMCS;

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: nstar_rehit DIR YIELD ANGULAR [SCALE]\n"); return 1; }
    const std::string dir = argv[1], ym = argv[2], am = argv[3];
    bool origins = false;
    double scale = 1.0;
    for (int i = 4; i < argc; i++) {
        if (!std::strcmp(argv[i], "--origins")) origins = true;
        else scale = std::atof(argv[i]);
    }

    int nx, ny, steps; double dx, Lx, Ly, T, dt;
    FILE* f = std::fopen((dir + "/run_info.txt").c_str(), "r");
    if (!f || std::fscanf(f, "%d %d %lf %lf %lf %lf %d %lf", &nx, &ny, &dx, &Lx, &Ly, &T, &steps, &dt) != 8) {
        std::fprintf(stderr, "cannot read run_info.txt\n"); return 1;
    }
    std::fclose(f);

    SimParams p;
    p.sputterYield = ym == "yt" ? SimParams::SputterYield::YamamuraTawara
                   : ym == "legacy" ? SimParams::SputterYield::Legacy : SimParams::SputterYield::EcksteinFit;
    p.sputterAngular = am == "yamamura" ? SimParams::SputterAngular::Yamamura
                     : am == "none" ? SimParams::SputterAngular::None : SimParams::SputterAngular::Wei;
    const double atoms = gridMaterial(p.gridMaterial).numberDensity() * std::pow(dx * 1e-3, 3);

    std::vector<double> depth(static_cast<size_t>(nx) * ny, 0.0);   // mm
    f = std::fopen((dir + "/hits.bin").c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open hits.bin\n"); return 1; }
    // Sputtered atoms on the downstream face vs the aperture walls (NSTAR
    // accel grid: downstream face at z = 2.197 mm in the benchmark cell)
    const double zFace = 1.0 + 0.381 + 0.306 + 0.510 - 0.04;
    double atomsFace = 0, atomsWall = 0;
    std::vector<std::vector<double>> depthO(4, std::vector<double>(static_cast<size_t>(nx) * ny, 0.0));
    double wO[4] = {0, 0, 0, 0}, faceO[4] = {0, 0, 0, 0}, wallO[4] = {0, 0, 0, 0};
    float r[7]; size_t n = 0;
    while (std::fread(r, 4, 7, f) == 7) {
        const int ix = std::clamp(static_cast<int>(std::lround(r[0] / dx)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround(r[1] / dx)), 0, ny - 1);
        const double Y = scale * SputteringModel::sputterYield(r[3], r[4], p);
        depth[static_cast<size_t>(iy) * nx + ix] += Y * r[5] / atoms * dx;
        (r[2] > zFace ? atomsFace : atomsWall) += Y * r[5];
        const int o = std::clamp(static_cast<int>(std::lround(r[6])), 0, 3);
        depthO[o][static_cast<size_t>(iy) * nx + ix] += Y * r[5] / atoms * dx;
        wO[o] += r[5];
        (r[2] > zFace ? faceO[o] : wallO[o]) += Y * r[5];
        n++;
    }
    std::fclose(f);

    // Rates, mirror-symmetrised as in nstar_erosion
    const double toUmPerKh = 1e3 * 3.6e6 / T;
    std::vector<double> sym(depth.size());
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            auto at = [&](int a, int b) { return depth[static_cast<size_t>(b) * nx + a]; };
            const int jx = nx - 1 - ix, jy = ny - 1 - iy;
            sym[static_cast<size_t>(iy) * nx + ix] =
                0.25 * (at(ix, iy) + at(jx, iy) + at(ix, jy) + at(jx, jy)) * toUmPerKh;
        }

    // Web flags from the run's rate_map.csv
    std::vector<int> web(depth.size(), 0);
    f = std::fopen((dir + "/rate_map.csv").c_str(), "r");
    char line[256];
    if (f && std::fgets(line, sizeof line, f)) {
        for (size_t q = 0; q < web.size() && std::fgets(line, sizeof line, f); q++) {
            double a, b, c, d; int w;
            if (std::sscanf(line, "%lf,%lf,%lf,%lf,%d", &a, &b, &c, &d, &w) == 5) web[q] = w;
        }
        std::fclose(f);
    }
    const std::string out = dir + "/rate_map_" + ym + "_" + am + ".csv";
    f = std::fopen(out.c_str(), "w");
    std::fprintf(f, "x_mm,y_mm,rate_um_per_khr,rate_raw,web\n");
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            const size_t q = static_cast<size_t>(iy) * nx + ix;
            std::fprintf(f, "%.4f,%.4f,%.4f,%.4f,%d\n", ix * dx, iy * dx, sym[q], depth[q] * toUmPerKh, web[q]);
        }
    std::fclose(f);

    // Pit = deepest point near the triple point, groove = value at the
    // bridge centre, both on a 3x3-averaged map (single cells are noisy)
    std::vector<double> sm(sym.size(), 0.0);
    for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nx; ix++) {
            double a = 0; int c = 0;
            for (int b = -1; b <= 1; b++)
                for (int d = -1; d <= 1; d++) {
                    const int jx = ix + d, jy = iy + b;
                    if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                    const size_t q = static_cast<size_t>(jy) * nx + jx;
                    if (!web[q]) continue;
                    a += sym[q]; c++;
                }
            sm[static_cast<size_t>(iy) * nx + ix] = c ? a / c : 0.0;
        }
    auto maxNear = [&](double x, double y) {
        double m = 0;
        for (int a = -2; a <= 2; a++)
            for (int b = -2; b <= 2; b++) {
                const int ix = std::clamp(static_cast<int>(std::lround(x / dx)) + a, 0, nx - 1);
                const int iy = std::clamp(static_cast<int>(std::lround(y / dx)) + b, 0, ny - 1);
                const size_t q = static_cast<size_t>(iy) * nx + ix;
                if (web[q]) m = std::max(m, sm[q]);
            }
        return m;
    };
    const size_t qg = static_cast<size_t>(0) * nx + static_cast<int>(std::lround(Lx / 2 / dx));
    if (origins) {
        for (int o = 0; o < 4; o++) {
            const std::string fo = dir + "/rate_map_" + ym + "_" + am + "_o" + std::to_string(o) + ".csv";
            FILE* g = std::fopen(fo.c_str(), "w");
            std::fprintf(g, "x_mm,y_mm,rate_um_per_khr,rate_raw,web\n");
            for (int iy = 0; iy < ny; iy++)
                for (int ix = 0; ix < nx; ix++) {
                    auto at = [&](int a, int b) { return depthO[o][static_cast<size_t>(b) * nx + a]; };
                    const int jx = nx - 1 - ix, jy = ny - 1 - iy;
                    const size_t q = static_cast<size_t>(iy) * nx + ix;
                    const double v = 0.25 * (at(ix, iy) + at(jx, iy) + at(ix, jy) + at(jx, jy)) * toUmPerKh;
                    std::fprintf(g, "%.4f,%.4f,%.5f,%.5f,%d\n", ix * dx, iy * dx, v, depthO[o][q] * toUmPerKh, web[q]);
                }
            std::fclose(g);
        }
        FILE* g = std::fopen((dir + "/origins_" + ym + "_" + am + ".txt").c_str(), "w");
        std::fprintf(g, "origin current_A_per_cell face_atoms_per_s wall_atoms_per_s\n");
        for (int o = 0; o < 4; o++)
            // faceO/wallO already include the yield scale (Y = scale * yield)
            std::fprintf(g, "%d %.6e %.6e %.6e\n", o, wO[o] * 1.602176634e-19 / T, faceO[o] / T,
                         wallO[o] / T);
        std::fclose(g);
    }

    // Sputtered mass per hole over 1 khr: atoms/s * 95.95 g/mol / NA, cell has 2 holes
    const double gPerKhPerHole = 3.6e6 / T * 95.95 / 6.02214076e23 / 2.0;
    std::printf("%s/%s x%.2f: %zu hits, pit %.2f um/khr, mid-groove %.2f um/khr, pit/groove %.2f; "
                "mass per hole per khr: face %.3g mg, walls %.3g mg (face/walls %.2f) -> %s\n",
                ym.c_str(), am.c_str(), scale, n, maxNear(Lx / 2, Ly / 6), sm[qg],
                maxNear(Lx / 2, Ly / 6) / std::max(sm[qg], 1e-12),
                atomsFace * gPerKhPerHole * 1e3, atomsWall * gPerKhPerHole * 1e3,
                atomsFace / std::max(atomsWall, 1e-30), out.c_str());
    return 0;
}
