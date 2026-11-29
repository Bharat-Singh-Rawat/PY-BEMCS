#pragma once
// ============================================================================
// Grid materials and projectile ions for the sputtering and secondary-
// electron-emission models.
//
// Sources (see Cpp3D/README.md, "Sputtering and secondary emission"):
//  [YT96]  Y. Yamamura, H. Tawara, "Energy dependence of ion-induced sputtering
//          yields from monatomic solids at normal incidence", At. Data Nucl.
//          Data Tables 62, 149 (1996); report version NIFS-DATA-23 (1995),
//          Table 1 (Us, Q, W, s).
//  [YIM17] J. T. Yim, "A survey of xenon ion sputter yield data and fits
//          relevant to electric propulsion spacecraft integration",
//          IEPC-2017-060 (NASA NTRS 20170009068): Eckstein-formula fits to
//          Xe data (Table 5) and Wei angular fits (Table 7).
// ============================================================================

namespace BEMCS {

enum class GridMaterialId : int { Molybdenum = 0, Graphite = 1, Titanium = 2 };
enum class IonGas : int { Xenon = 0, Krypton = 1, Argon = 2 };

struct Projectile {
    const char* name;
    double Z, M_amu;
    double ionization_eV;    // first ionization energy (potential emission)
};

struct GridMaterial {
    const char* name;
    double Z, M_amu;
    double massDensity;      // [kg/m^3]
    // Thermal (typical room-temperature values; graphite varies by grade)
    double cp, k;            // [J/(kg K)], [W/(m K)]

    // Yamamura-Tawara [YT96 Table 1]
    double Us, Q, W, s;

    // Eckstein formula fitted to xenon data [YIM17: Mo Table 4 maximum
    // likelihood, C and Ti Table 5]; Q, lambda, mu,
    // Eth [eV]. Valid for Xe only.
    double xeQ, xeLambda, xeMu, xeEth;

    // Wei angular form fitted to low-energy xenon data [YIM17 Table 7]
    double weiBetaOverAlpha, weiAOverAlpha;

    // Electron emission
    //  workFunction: Mo 4.6 eV and Ti 4.33 eV (Lin & Joy, Surf. Interface
    //    Anal. 37, 895 (2005) Table 1 / CRC); graphite ~5 eV
    //  gammaXe/Kr/Ar: measured ion-induced yields on the clean surface at
    //    low energy (Hagstrum, Phys. Rev. 104, 672 (1956), Mo); < 0 = none,
    //    use the Baragiola formula
    //  Vaughan deltaMax, Emax: Lin & Joy (2005) Table 1
    double workFunction_eV;
    double gammaXe, gammaKr, gammaAr;
    double vaughanDeltaMax, vaughanEmax_eV;

    double numberDensity() const;    // atoms per m^3
};

const GridMaterial& gridMaterial(GridMaterialId id);
const Projectile& projectile(IonGas gas);

} // namespace BEMCS
