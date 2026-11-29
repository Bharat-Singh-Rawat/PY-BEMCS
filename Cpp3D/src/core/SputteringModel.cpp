#include "core/SputteringModel.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

namespace BEMCS {

namespace {
// Reduced energy with the Lindhard screening length [YT96 eq. 22]
double reducedEnergy(double E, double Z1, double M1, double Z2, double M2) {
    const double z23 = std::pow(Z1, 2.0 / 3.0) + std::pow(Z2, 2.0 / 3.0);
    return 0.03255 / (Z1 * Z2 * std::sqrt(z23)) * M2 / (M1 + M2) * E;
}
// Thomas-Fermi reduced nuclear stopping [YT96 eq. 4]
double snThomasFermi(double eps) {
    const double r = std::sqrt(eps);
    return 3.441 * r * std::log(eps + 2.718) /
           (1.0 + 6.355 * r + eps * (6.882 * r - 1.708));
}
// Kr-C reduced nuclear stopping [Eckstein & Preuss 2003 eq. 2]
double snKrC(double eps) {
    return 0.5 * std::log(1.0 + 1.2288 * eps) /
           (eps + 0.1728 * std::sqrt(eps) + 0.008 * std::pow(eps, 0.1504));
}
} // namespace

double SputteringModel::thresholdYamamuraTawara(const Projectile& ion, const GridMaterial& m) {
    // [YT96 eqs. 18-19]
    const double M1 = ion.M_amu, M2 = m.M_amu;
    const double gamma = 4.0 * M1 * M2 / ((M1 + M2) * (M1 + M2));
    const double ratio = (M1 >= M2) ? 6.7 / gamma : (1.0 + 5.7 * M1 / M2) / gamma;
    return ratio * m.Us;
}

double SputteringModel::yieldYamamuraTawara(double E, const Projectile& ion, const GridMaterial& m) {
    const double Z1 = ion.Z, M1 = ion.M_amu, Z2 = m.Z, M2 = m.M_amu;
    const double Eth = thresholdYamamuraTawara(ion, m);
    if (E <= Eth) return 0.0;
    const double z23 = std::pow(Z1, 2.0 / 3.0) + std::pow(Z2, 2.0 / 3.0);
    const double eps = reducedEnergy(E, Z1, M1, Z2, M2);
    // Nuclear stopping cross-section [YT96 eq. 21]
    const double Sn = 84.78 * Z1 * Z2 / std::sqrt(z23) * M1 / (M1 + M2) * snThomasFermi(eps);
    // Lindhard electronic stopping coefficient [YT96 eq. 20]
    const double ke = 0.079 * std::pow(M1 + M2, 1.5) / (std::pow(M1, 1.5) * std::sqrt(M2)) *
                      std::pow(Z1, 2.0 / 3.0) * std::sqrt(Z2) / std::pow(z23, 0.75);
    const double Gamma = m.W / (1.0 + std::pow(M1 / 7.0, 3.0));              // eq. 16
    const double q = M2 / M1;                                                 // eq. 17
    const double alpha = (M1 <= M2) ? 0.249 * std::pow(q, 0.56) + 0.0035 * std::pow(q, 1.5)
                                    : 0.0875 * std::pow(q, -0.15) + 0.165 * q;
    return 0.042 * m.Q * alpha / m.Us * Sn / (1.0 + Gamma * ke * std::pow(eps, 0.3)) *
           std::pow(1.0 - std::sqrt(Eth / E), m.s);                           // eq. 15
}

double SputteringModel::yieldEcksteinXe(double E, const GridMaterial& m) {
    // Y = Q sn_KrC(eps) (E/Eth - 1)^mu / (lambda/w + (E/Eth - 1)^mu)
    // with the Yim (2017) xenon fit for this material.
    if (E <= m.xeEth) return 0.0;
    const Projectile& xe = projectile(IonGas::Xenon);
    const double eps = reducedEnergy(E, xe.Z, xe.M_amu, m.Z, m.M_amu);
    const double w = eps + 0.1728 * std::sqrt(eps) + 0.008 * std::pow(eps, 0.1504);
    const double x = std::pow(E / m.xeEth - 1.0, m.xeMu);
    return m.xeQ * snKrC(eps) * x / (m.xeLambda / w + x);
}

double SputteringModel::yieldLegacy(double E) {
    return std::min(1.05e-4 * std::pow(std::max(E - 30.0, 0.0), 1.5), 1.0);
}

double SputteringModel::angularWei(double theta, const GridMaterial& m) {
    // Y'(theta) = 1/sqrt(1 + b^2 tan^2) exp(1/2 a^2 [1 - 1/(1 + b^2 tan^2)])
    // with b = beta/alpha, a = a/alpha [YIM17 eq. 10, Table 7]
    if (theta >= 0.5 * PI) return 0.0;
    const double t = std::tan(theta);
    const double u = 1.0 + m.weiBetaOverAlpha * m.weiBetaOverAlpha * t * t;
    return std::exp(0.5 * m.weiAOverAlpha * m.weiAOverAlpha * (1.0 - 1.0 / u)) / std::sqrt(u);
}

double SputteringModel::angularYamamura(double theta, double f, double thetaOpt) {
    // (cos theta)^-f exp[f cos(thetaOpt) (1 - 1/cos theta)]
    const double c = std::cos(theta);
    if (c <= 1e-6) return 0.0;
    return std::pow(c, -f) * std::exp(f * std::cos(thetaOpt) * (1.0 - 1.0 / c));
}

double SputteringModel::sputterYield(double E, double cosTheta, const SimParams& p) {
    const GridMaterial& m = gridMaterial(p.gridMaterial);
    double Y0;
    switch (p.sputterYield) {
        case SimParams::SputterYield::Legacy:
            Y0 = yieldLegacy(E); break;
        case SimParams::SputterYield::YamamuraTawara:
            Y0 = yieldYamamuraTawara(E, projectile(IonGas::Xenon), m); break;
        default:
            Y0 = yieldEcksteinXe(E, m); break;
    }
    if (Y0 <= 0.0) return 0.0;
    const double theta = std::acos(std::clamp(cosTheta, 0.0, 1.0));
    switch (p.sputterAngular) {
        case SimParams::SputterAngular::None:
            return Y0;
        case SimParams::SputterAngular::Yamamura:
            // Xe-Mo fit from 30 keV data (Yamamura, IPPJ-AM-26)
            return Y0 * angularYamamura(theta, 2.58, 76.7 * PI / 180.0);
        default:
            return Y0 * angularWei(theta, m);
    }
}

bool SputteringModel::accumulateDamage(Grid3D& grid,
                                        const ParticleManager::HitInfo& hits,
                                        const SimParams& params) {
    if (hits.hitIndices.empty()) return false;

    const double cellVol_m3 = (grid.dx * 1e-3) * (grid.dy * 1e-3) * (grid.dz * 1e-3);
    const double atomsPerCell = gridMaterial(params.gridMaterial).numberDensity() * cellVol_m3;

    for (size_t h = 0; h < hits.hitIndices.size(); h++) {
        double E_eV = hits.hitEnergies_eV[h];
        // Evaluate the yield at the physical ion energy. Under Dim. Scaling
        // the simulated voltages (and thus E_eV) are divided by s, so each
        // macro-ion represents a physical ion with s× higher kinetic energy.
        // Using E_eV * s preserves the real per-hit yield curve.
        int ix = hits.hitIx[h];
        int iy = hits.hitIy[h];
        int iz = hits.hitIz[h];
        size_t id = grid.idx(ix, iy, iz);

        // Incidence angle from the local surface normal (normal incidence
        // if the impact node has no vacuum nearby)
        double cosTheta = 1.0, n[3];
        if (h < hits.hitVx.size() && grid.surfaceNormal(ix, iy, iz, n)) {
            const double vx = hits.hitVx[h], vy = hits.hitVy[h], vz = hits.hitVz[h];
            const double v = std::sqrt(vx * vx + vy * vy + vz * vz);
            if (v > 0.0) cosTheta = std::clamp(-(vx * n[0] + vy * n[1] + vz * n[2]) / v, 0.0, 1.0);
        }
        double Y = sputterYield(E_eV * params.dimScaleFactor, cosTheta, params);

        // Each macro-ion stands for macroWeight real ions, and accelFactor
        // compresses that many steps' worth of real time into one. damage is
        // the fraction of the cell's atoms sputtered away, so the rate no
        // longer depends on dt (macroWeight is proportional to dt).
        const double W = h < hits.hitWeight.size() ? hits.hitWeight[h] : params.macroWeight;
        grid.damage[id] += Y * W * params.accelFactor / atomsPerCell;
    }

    // Check for broken cells
    bool anyRemoved = false;
    for (size_t i = 0; i < grid.totalCells; i++) {
        if (grid.damage[i] >= params.cellFailThreshold && grid.isBound[i]) {
            grid.isBound[i] = 0;
            grid.damage[i] = 0.0;

            // Update grid masks
            for (auto& mask : grid.gridMasks) {
                if (i < mask.size()) mask[i] = 0;
            }
            anyRemoved = true;
        }
    }

    return anyRemoved;
}

double SputteringModel::maxDamage(const Grid3D& grid) const {
    double maxD = 0.0;
    for (size_t i = 0; i < grid.totalCells; i++) {
        if (grid.damage[i] > maxD) maxD = grid.damage[i];
    }
    return maxD;
}

} // namespace BEMCS
