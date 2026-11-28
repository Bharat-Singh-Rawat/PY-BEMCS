#pragma once
#include "Grid3D.h"
#include "ParticleManager.h"

namespace BEMCS {

// ============================================================================
// Grid thermal model
//
// Material cells are solid electrode nodes (isBound, excluding the z=0
// plasma plane). Each step advances
//
//   C dT/dt = sum_faces k A/h (T_j - T) - eps sigma A_exp (T^4 - T_amb^4) + P
//
// over a physical interval dt * accelFactor with backward Euler, so it is
// stable for any accelFactor. Radiation leaves only through faces that touch
// vacuum (A_exp), conduction acts between neighbouring material cells, and
// the x/y symmetry faces are adiabatic. P is the kinetic energy of the ions
// that hit the cell, scaled by macroWeight and accelFactor like erosion.
// The T^4 term is linearised about the current iterate (Newton), and each
// linear system (SPD) is solved with Jacobi-preconditioned CG over the
// material cells only.
// ============================================================================
class ThermalSolver3D {
public:
    void advance(Grid3D& grid, const ParticleManager::HitInfo& hits,
                 double mass, const SimParams& params);

    void updateGridTemps(Grid3D& grid);

    static constexpr double T_AMBIENT = 300.0;  // [K]

private:
    std::vector<double> heat_;   // deposited energy per cell this step [J]
    // Compact material-cell system (rebuilt every call; cells can erode).
    std::vector<size_t> cells_;          // grid index of each material cell
    std::vector<int>    nbr_;            // 6 neighbour slots per cell (-1 = none)
    std::vector<double> nbrG_;           // conductance of each slot [W/K]
    std::vector<double> sumG_, aExp_, told_, t_, diag_, rhs_, r_, z_, p_, ap_;
};

} // namespace BEMCS
