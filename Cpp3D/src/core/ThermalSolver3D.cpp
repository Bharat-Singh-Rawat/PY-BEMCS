#include "core/ThermalSolver3D.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

namespace BEMCS {

void ThermalSolver3D::advance(Grid3D& grid, const ParticleManager::HitInfo& hits,
                              double mass, const SimParams& params) {
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const double hx = grid.dx * 1e-3, hy = grid.dy * 1e-3, hz = grid.dz * 1e-3;
    const GridMaterial& mat = gridMaterial(params.gridMaterial);
    const double C = mat.massDensity * mat.cp * hx * hy * hz;         // [J/K]
    const double Gx = mat.k * hy * hz / hx;                           // [W/K]
    const double Gy = mat.k * hx * hz / hy;
    const double Gz = mat.k * hx * hy / hz;
    const double Ax = hy * hz, Ay = hx * hz, Az = hx * hy;            // face areas
    const double Dt = params.dt * params.accelFactor;                 // [s]
    const double epsSig = params.emissivity * SIGMA_SB;
    const double Ta4 = std::pow(T_AMBIENT, 4);

    auto material = [&](int ix, int iy, int iz) -> bool {
        return iz > 0 && grid.isBound[grid.idx(ix, iy, iz)];
    };

    // Energy deposited by ion impacts this step.
    heat_.assign(grid.totalCells, 0.0);
    const double eScale = Q_E * params.accelFactor;
    for (size_t h = 0; h < hits.hitIndices.size(); h++) {
        size_t id = grid.idx(hits.hitIx[h], hits.hitIy[h], hits.hitIz[h]);
        const double W = h < hits.hitWeight.size() ? hits.hitWeight[h] : params.macroWeight;
        heat_[id] += hits.hitEnergies_eV[h] * eScale * W;
    }
    (void)mass;

    // ── Compact system over material cells ─────────────────────────────
    std::vector<int> map(grid.totalCells, -1);
    cells_.clear();
    for (int iz = 1; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++)
                if (material(ix, iy, iz)) {
                    size_t id = grid.idx(ix, iy, iz);
                    map[id] = static_cast<int>(cells_.size());
                    cells_.push_back(id);
                }
    const int M = static_cast<int>(cells_.size());
    if (M == 0) return;

    nbr_.assign(6 * M, -1); nbrG_.assign(6 * M, 0.0);
    sumG_.assign(M, 0.0); aExp_.assign(M, 0.0);
    told_.resize(M); t_.resize(M); diag_.resize(M); rhs_.resize(M);
    r_.resize(M); z_.resize(M); p_.resize(M); ap_.resize(M);

    for (int k = 0; k < M; k++) {
        const size_t id = cells_[k];
        const int iz = static_cast<int>(id / (nx * ny));
        const int iy = static_cast<int>((id / nx) % ny);
        const int ix = static_cast<int>(id % nx);
        const int off[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        const double G[6] = {Gx, Gx, Gy, Gy, Gz, Gz};
        const double A[6] = {Ax, Ax, Ay, Ay, Az, Az};
        for (int f = 0; f < 6; f++) {
            int jx = ix + off[f][0], jy = iy + off[f][1], jz = iz + off[f][2];
            // Outside the domain: x/y symmetry plane or far z boundary
            // (adiabatic).
            if (jx < 0 || jy < 0 || jz < 0 || jx >= nx || jy >= ny || jz >= nz) continue;
            int j = map[grid.idx(jx, jy, jz)];
            if (j >= 0) { nbr_[6 * k + f] = j; nbrG_[6 * k + f] = G[f]; sumG_[k] += G[f]; }
            else        { aExp_[k] += A[f]; }
        }
        told_[k] = grid.T_map[id];
        t_[k] = told_[k];
    }

    // y = A x with A = diag_ - Dt * G (off-diagonal conduction couplings)
    auto apply = [&](const std::vector<double>& x, std::vector<double>& y) {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < M; k++) {
            double s = diag_[k] * x[k];
            for (int f = 0; f < 6; f++) {
                int j = nbr_[6 * k + f];
                if (j >= 0) s -= Dt * nbrG_[6 * k + f] * x[j];
            }
            y[k] = s;
        }
    };

    // ── Newton on the radiation term, PCG for each linear system ───────
    for (int newton = 0; newton < 8; newton++) {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < M; k++) {
            const double Ts = t_[k], Ts3 = Ts * Ts * Ts;
            const double rad = Dt * epsSig * aExp_[k];
            diag_[k] = C + Dt * sumG_[k] + 4.0 * rad * Ts3;
            rhs_[k]  = C * told_[k] + rad * (3.0 * Ts3 * Ts + Ta4) + heat_[cells_[k]];
        }
        std::vector<double> tPrev = t_;

        apply(t_, ap_);
        double rz = 0.0, bn = 0.0, rn = 0.0;
        for (int k = 0; k < M; k++) {
            r_[k] = rhs_[k] - ap_[k];
            z_[k] = r_[k] / diag_[k];
            p_[k] = z_[k];
            rz += r_[k] * z_[k]; bn += rhs_[k] * rhs_[k]; rn += r_[k] * r_[k];
        }
        const double target = 1e-12 * std::sqrt(bn);
        for (int it = 0; it < 2000 && std::sqrt(rn) > target; it++) {
            apply(p_, ap_);
            double pAp = 0.0;
            for (int k = 0; k < M; k++) pAp += p_[k] * ap_[k];
            if (pAp <= 0.0) break;
            const double alpha = rz / pAp;
            double rzNew = 0.0; rn = 0.0;
            for (int k = 0; k < M; k++) {
                t_[k] += alpha * p_[k];
                r_[k] -= alpha * ap_[k];
                z_[k] = r_[k] / diag_[k];
                rzNew += r_[k] * z_[k]; rn += r_[k] * r_[k];
            }
            const double beta = rzNew / rz;
            rz = rzNew;
            for (int k = 0; k < M; k++) p_[k] = z_[k] + beta * p_[k];
        }

        double maxChange = 0.0;
        for (int k = 0; k < M; k++) {
            t_[k] = std::max(t_[k], 1.0);
            maxChange = std::max(maxChange, std::abs(t_[k] - tPrev[k]));
        }
        if (maxChange < 1e-4) break;
    }

    for (int k = 0; k < M; k++) grid.T_map[cells_[k]] = t_[k];
    std::vector<double>& T = grid.T_map;

    // Non-material nodes keep the ambient temperature.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(grid.totalCells); i++) {
        const int iz = i / (nx * ny);
        if (!(iz > 0 && grid.isBound[i])) T[i] = T_AMBIENT;
    }
}

void ThermalSolver3D::updateGridTemps(Grid3D& grid) {
    for (size_t gi = 0; gi < grid.gridMasks.size(); gi++) {
        double sum = 0.0;
        int count = 0;
        for (size_t i = 0; i < grid.totalCells; i++) {
            if (grid.gridMasks[gi][i]) {
                sum += grid.T_map[i];
                count++;
            }
        }
        grid.gridTemps[gi] = (count > 0) ? sum / count : T_AMBIENT;
    }
}

} // namespace BEMCS
