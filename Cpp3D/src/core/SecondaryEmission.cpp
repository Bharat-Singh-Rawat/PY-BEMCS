#include "core/SecondaryEmission.h"
#include "core/Constants.h"
#include <algorithm>
#include <cmath>

namespace BEMCS {
namespace SEE {

double ionPotentialBaragiola(double Ei, double phi) {
    return std::max(0.0, 0.032 * (0.78 * Ei - 2.0 * phi));
}

double ionPotential(IonGas gas, const GridMaterial& m) {
    const double meas = gas == IonGas::Xenon ? m.gammaXe
                      : gas == IonGas::Krypton ? m.gammaKr : m.gammaAr;
    if (meas >= 0.0) return meas;
    return ionPotentialBaragiola(projectile(gas).ionization_eV, m.workFunction_eV);
}

double ionKinetic(double v) {
    constexpr double a = 0.5e-5, vth = 3.0e4;
    return v > vth ? a * (v - vth) : 0.0;
}

double vaughan(double E, double theta, const GridMaterial& m) {
    constexpr double E0 = 12.5, ks = 1.0;
    const double dmax = m.vaughanDeltaMax * (1.0 + ks * theta * theta / (2.0 * PI));
    const double Emax = m.vaughanEmax_eV * (1.0 + ks * theta * theta / PI);
    if (E <= E0) return 0.0;
    const double w = (E - E0) / (Emax - E0);
    const double k = w < 1.0 ? 0.62 : 0.25;
    return dmax * std::pow(w * std::exp(1.0 - w), k);
}

double chungEverhartEnergy(double phi, double U, double Emax) {
    // CDF F(E) = 1 - 3 s^2 + 2 s^3, s = phi/(E + phi). Solving the cubic
    // gives s = 1/2 - sin(asin(1 - 2u)/3) with u = 1 - F (u = 1 -> E = 0,
    // u -> 0 -> E -> inf). Truncate at Emax by drawing F in [0, F(Emax)].
    const double sMax = phi / (Emax + phi);
    const double Fmax = 1.0 - 3.0 * sMax * sMax + 2.0 * sMax * sMax * sMax;
    const double u = 1.0 - std::clamp(U, 0.0, 1.0) * Fmax;
    const double s = 0.5 - std::sin(std::asin(std::clamp(1.0 - 2.0 * u, -1.0, 1.0)) / 3.0);
    return phi * (1.0 / s - 1.0);
}

} // namespace SEE
} // namespace BEMCS
