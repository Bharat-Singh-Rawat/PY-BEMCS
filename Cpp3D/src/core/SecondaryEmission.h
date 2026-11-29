#pragma once
#include "Materials.h"
#include <random>

namespace BEMCS {

// ============================================================================
// Secondary electron emission models
//
// Ion-induced
//  Potential emission, Baragiola (Surf. Sci. 90, 240 (1979)):
//      gamma_p = 0.032 (0.78 E_i - 2 phi),  0 if 0.78 E_i < 2 phi
//  Measured low-energy yields on the clean surface are used instead where
//  available (GridMaterial::gammaXe/Kr/Ar): for Xe+ the formula sits at its
//  cut-off and is very sensitive to phi.
//  Kinetic emission (optional): gamma_k = a (v - v_th), v > v_th.
//
// Electron-induced, Vaughan (IEEE Trans. Electron Dev. 36, 1963 (1989)):
//      delta = delta_max(theta) (w e^(1-w))^k,
//      w = (E - E0)/(E_max(theta) - E0),  k = 0.62 (w < 1), 0.25 (w > 1),
//      delta_max(theta) = delta_max0 (1 + theta^2 / 2pi),
//      E_max(theta)     = E_max0     (1 + theta^2 / pi),  E0 = 12.5 eV
//
// Emitted energy, Chung & Everhart (J. Appl. Phys. 45, 707 (1974)):
//      f(E) ~ E / (E + phi)^4  (peak phi/3, median phi), cut at 50 eV
// ============================================================================
namespace SEE {

double ionPotentialBaragiola(double ionization_eV, double workFunction_eV);
// Potential-emission yield of this ion on this material (measured if known)
double ionPotential(IonGas gas, const GridMaterial& m);
// Kinetic emission for ion speed v [m/s]
double ionKinetic(double v);
// Electron-induced yield at energy E [eV] and incidence angle theta [rad]
double vaughan(double E, double theta, const GridMaterial& m);
// Sample an emitted energy [eV] from Chung-Everhart, U uniform in (0, 1]
double chungEverhartEnergy(double phi, double U, double Emax = 50.0);

} // namespace SEE
} // namespace BEMCS
