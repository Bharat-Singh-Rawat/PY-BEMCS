#include "core/Materials.h"
#include "core/Constants.h"

namespace BEMCS {

namespace {
// name, Z, M, rho, cp, k,
// Us, Q, W, s                         [YT96 Table 1]
// xeQ, xeLambda, xeMu, xeEth          [YIM17: Mo Table 4 max. likelihood; C, Ti Table 5]
// weiB, weiA                          [YIM17 Table 7]
// workFunction, gamma Xe/Kr/Ar (measured, -1 = none), Vaughan deltaMax, Emax
const GridMaterial kMaterials[] = {
    {"Molybdenum", 42, 95.95, 10280.0, 250.0, 138.0,
     6.82, 0.85, 2.39, 2.8,
     18.4, 1.7, 2.2, 14.2,
     1.07, 1.90,
     4.6, 0.022, 0.069, 0.122, 1.14, 500.0},
    // Fine-grain isotropic graphite; density and conductivity vary by grade
    {"Graphite", 6, 12.011, 1800.0, 710.0, 100.0,
     7.37, 1.70, 1.84, 2.5,
     4.0, 0.8, 1.8, 21.0,
     0.88, 2.20,
     5.0, -1, -1, -1, 1.06, 400.0},
    {"Titanium", 22, 47.867, 4506.0, 523.0, 21.9,
     4.85, 0.54, 2.57, 2.5,
     6.0, 56.0, 3.0, 7.0,
     1.18, 2.41,
     4.33, -1, -1, -1, 1.21, 250.0},
};

// First ionization energies (NIST)
const Projectile kProjectiles[] = {
    {"Xe", 54, 131.293, 12.1298},
    {"Kr", 36, 83.798, 13.9996},
    {"Ar", 18, 39.948, 15.7596},
};
} // namespace

double GridMaterial::numberDensity() const {
    return massDensity / (M_amu * 1e-3) * AVOGADRO;
}

const GridMaterial& gridMaterial(GridMaterialId id) {
    return kMaterials[static_cast<int>(id)];
}

const Projectile& projectile(IonGas gas) {
    return kProjectiles[static_cast<int>(gas)];
}

} // namespace BEMCS
