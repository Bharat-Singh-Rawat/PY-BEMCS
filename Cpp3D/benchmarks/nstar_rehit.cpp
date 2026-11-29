// Recompute the NSTAR accel-grid erosion-rate map from the recorded impacts
// (DIR/hits.bin, written by nstar_erosion) for any sputter yield and angular
// model, using the same model functions as the simulation.
//
// usage: nstar_rehit DIR YIELD ANGULAR [SCALE]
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
#include <string>
#include <vector>

using namespace BEMCS;

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: nstar_rehit DIR YIELD ANGULAR [SCALE]\n"); return 1; }
    const std::string dir = argv[1], ym = argv[2], am = argv[3];
    const double scale = argc > 4 ? std::atof(argv[4]) : 1.0;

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
    float r[7]; size_t n = 0;
    while (std::fread(r, 4, 7, f) == 7) {
        const int ix = std::clamp(static_cast<int>(std::lround(r[0] / dx)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround(r[1] / dx)), 0, ny - 1);
        const double Y = scale * SputteringModel::sputterYield(r[3], r[4], p);
        depth[static_cast<size_t>(iy) * nx + ix] += Y * r[5] / atoms * dx;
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

    auto maxNear = [&](double x, double y) {
        double m = 0;
        for (int a = -2; a <= 2; a++)
            for (int b = -2; b <= 2; b++) {
                const int ix = std::clamp(static_cast<int>(std::lround(x / dx)) + a, 0, nx - 1);
                const int iy = std::clamp(static_cast<int>(std::lround(y / dx)) + b, 0, ny - 1);
                const size_t q = static_cast<size_t>(iy) * nx + ix;
                if (web[q]) m = std::max(m, sym[q]);
            }
        return m;
    };
    const size_t qg = static_cast<size_t>(0) * nx + static_cast<int>(std::lround(Lx / 2 / dx));
    std::printf("%s/%s x%.2f: %zu hits, pit %.2f um/khr, mid-groove %.2f um/khr -> %s\n", ym.c_str(),
                am.c_str(), scale, n, maxNear(Lx / 2, Ly / 6), web[qg] ? sym[qg] : 0.0, out.c_str());
    return 0;
}
