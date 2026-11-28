#pragma once
#include "Grid3D.h"
#include "Particle.h"

namespace BEMCS {

// ============================================================================
// 3D Poisson solver (Jacobi-preconditioned conjugate gradient)
//
// Solves  -lap(V) + c(V) = rho/eps0  for V on the free (non-Dirichlet) nodes.
//
// Boundary conditions:
//  - Dirichlet: solid electrodes and the z=0 plasma face (grid.isBound), and
//    the z=Lz plane unless grid.downstreamNeumann. Their values are moved to
//    the right-hand side, so the operator on the free nodes is symmetric
//    positive definite and CG is valid.
//  - Neumann (mirror ghost nodes): the x/y faces, which are symmetry planes
//    of a periodic aperture array, and z=Lz if downstreamNeumann. Rows on
//    these faces are scaled by the node's volume fraction (1/2 per face)
//    to keep the operator symmetric (a finite-volume half cell).
//
// Boltzmann electrons, n_e = n0 exp((min(V,Vp) - Vp)/Te), are handled with
// Newton's method: each Newton step linearises the exponential, which adds a
// positive term to the diagonal and keeps the system SPD.
// ============================================================================
class PoissonSolver3D {
public:
    struct Stats {
        int    newtonIters = 0;   // Newton iterations performed
        int    cgIters     = 0;   // total CG iterations
        double relResidual = 0.0; // final relative CG residual of last solve
        double maxDeltaV   = 0.0; // largest |dV| in the last Newton step [V]
        bool   converged   = false;
    };

    // Linear Poisson solve (no Boltzmann electrons). tol is relative.
    void solve(Grid3D& grid, const SimParams& params, int maxIter = 2000,
               double tol = 1e-8);

    // Nonlinear Poisson-Boltzmann solve. outerIter = max Newton iterations,
    // cgIter = max CG iterations per Newton step. Stops early once the
    // largest potential update is below 1e-4 * Te.
    void solveWithBoltzmann(Grid3D& grid, const SimParams& params,
                            int outerIter = 8, int cgIter = 1000);

    const Stats& lastStats() const { return stats_; }

private:
    // y = A x on all nodes. Free nodes: w * (-lap(x) + c x), with Dirichlet
    // neighbours treated as 0 (their values are in the RHS). Fixed nodes: x.
    void applyOperator(const Grid3D& grid, const std::vector<double>& c,
                       const std::vector<double>& x,
                       std::vector<double>& y) const;

    // RHS for free nodes: w * src + w * sum(a_j * V_fixed_j) over Dirichlet
    // neighbours. Fixed nodes: V_fixed. src is in V/m^2.
    void buildRHS(const Grid3D& grid, const std::vector<double>& src,
                  std::vector<double>& b) const;

    // Returns the number of iterations used.
    int conjugateGradient(const Grid3D& grid, const std::vector<double>& c,
                          const std::vector<double>& b,
                          std::vector<double>& x, int maxIter, double tol);

    std::vector<double> r_, p_, Ap_, z_, diag_, c_, src_, b_;
    Stats stats_;
};

} // namespace BEMCS
