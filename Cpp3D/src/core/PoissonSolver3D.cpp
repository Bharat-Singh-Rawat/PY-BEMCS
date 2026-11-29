#include "core/PoissonSolver3D.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace BEMCS {

namespace {
struct Coeffs {
    double ax, ay, az;
};
inline Coeffs coeffs(const Grid3D& g) {
    double hx = g.dx * 1e-3, hy = g.dy * 1e-3, hz = g.dz * 1e-3;
    return {1.0 / (hx * hx), 1.0 / (hy * hy), 1.0 / (hz * hz)};
}
// Neighbour index along one axis with mirror (Neumann) reflection at faces.
inline int lo(int i)        { return i > 0 ? i - 1 : i + 1; }
inline int hi(int i, int n) { return i < n - 1 ? i + 1 : i - 1; }
} // namespace

void PoissonSolver3D::applyOperator(const Grid3D& g, const std::vector<double>& c,
                                     const std::vector<double>& x,
                                     std::vector<double>& y) const {
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    const Coeffs k = coeffs(g);
    const double d0 = 2.0 * (k.ax + k.ay + k.az);
#if defined(_MSC_VER) && !defined(__clang__)

    #pragma omp parallel for schedule(static)
#else

    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                const size_t id = g.idx(ix, iy, iz);
                if (g.isFixed(iz, id)) { y[id] = x[id]; continue; }

                auto val = [&](int jx, int jy, int jz) -> double {
                    size_t j = g.idx(jx, jy, jz);
                    return g.isFixed(jz, j) ? 0.0 : x[j];
                };
                double nb = k.ax * (val(lo(ix), iy, iz) + val(hi(ix, nx), iy, iz))
                          + k.ay * (val(ix, lo(iy), iz) + val(ix, hi(iy, ny), iz))
                          + k.az * (val(ix, iy, lo(iz)) + val(ix, iy, hi(iz, nz)));
                double w = g.nodeVolumeFraction(ix, iy, iz);
                y[id] = w * ((d0 + c[id]) * x[id] - nb);
            }
        }
    }
}

void PoissonSolver3D::buildRHS(const Grid3D& g, const std::vector<double>& src,
                                std::vector<double>& b) const {
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    const Coeffs k = coeffs(g);
#if defined(_MSC_VER) && !defined(__clang__)

    #pragma omp parallel for schedule(static)
#else

    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                const size_t id = g.idx(ix, iy, iz);
                if (g.isFixed(iz, id)) { b[id] = g.V_fixed[id]; continue; }

                auto bc = [&](int jx, int jy, int jz) -> double {
                    size_t j = g.idx(jx, jy, jz);
                    return g.isFixed(jz, j) ? g.V_fixed[j] : 0.0;
                };
                double nb = k.ax * (bc(lo(ix), iy, iz) + bc(hi(ix, nx), iy, iz))
                          + k.ay * (bc(ix, lo(iy), iz) + bc(ix, hi(iy, ny), iz))
                          + k.az * (bc(ix, iy, lo(iz)) + bc(ix, iy, hi(iz, nz)));
                b[id] = g.nodeVolumeFraction(ix, iy, iz) * (src[id] + nb);
            }
        }
    }
}

int PoissonSolver3D::conjugateGradient(const Grid3D& g, const std::vector<double>& c,
                                        const std::vector<double>& b,
                                        std::vector<double>& x, int maxIter,
                                        double tol) {
    const size_t N = g.totalCells;
    const int n = static_cast<int>(N);
    r_.resize(N); p_.resize(N); Ap_.resize(N); z_.resize(N); diag_.resize(N);

    // Jacobi preconditioner and initial residual. Dirichlet rows are
    // identity and x already equals b there, so their residual is zero.
    const Coeffs k = coeffs(g);
    const double d0 = 2.0 * (k.ax + k.ay + k.az);
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int iz = 0; iz < g.nz; iz++)
        for (int iy = 0; iy < g.ny; iy++)
            for (int ix = 0; ix < g.nx; ix++) {
                size_t id = g.idx(ix, iy, iz);
                diag_[id] = g.isFixed(iz, id) ? 1.0
                          : g.nodeVolumeFraction(ix, iy, iz) * (d0 + c[id]);
            }

    applyOperator(g, c, x, Ap_);
    double bnorm2 = 0.0, rz = 0.0, rnorm2 = 0.0;
    #pragma omp parallel for reduction(+:bnorm2,rz,rnorm2) schedule(static)
    for (int i = 0; i < n; i++) {
        r_[i] = b[i] - Ap_[i];
        z_[i] = r_[i] / diag_[i];
        p_[i] = z_[i];
        rz += r_[i] * z_[i];
        rnorm2 += r_[i] * r_[i];
        const int iz = i / (g.nx * g.ny);
        if (!g.isFixed(iz, static_cast<size_t>(i))) bnorm2 += b[i] * b[i];
    }
    // Relative tolerance against the free-node RHS (which includes the
    // Dirichlet contributions, so it is non-zero even for Laplace problems).
    double bnorm = std::sqrt(bnorm2);
    if (bnorm == 0.0) bnorm = 1.0;
    const double target = tol * bnorm;

    int iter = 0;
    double rnorm = std::sqrt(rnorm2);
    stats_.relResidual = rnorm / bnorm;
    while (iter < maxIter && rnorm > target) {
        applyOperator(g, c, p_, Ap_);
        double pAp = 0.0;
        #pragma omp parallel for reduction(+:pAp) schedule(static)
        for (int i = 0; i < n; i++) pAp += p_[i] * Ap_[i];
        if (pAp <= 0.0) break;  // operator is SPD; guards against round-off
        const double alpha = rz / pAp;

        double rzNew = 0.0;
        rnorm2 = 0.0;
        #pragma omp parallel for reduction(+:rzNew,rnorm2) schedule(static)
        for (int i = 0; i < n; i++) {
            x[i]  += alpha * p_[i];
            r_[i] -= alpha * Ap_[i];
            z_[i]  = r_[i] / diag_[i];
            rzNew  += r_[i] * z_[i];
            rnorm2 += r_[i] * r_[i];
        }
        const double beta = rzNew / rz;
        rz = rzNew;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) p_[i] = z_[i] + beta * p_[i];

        rnorm = std::sqrt(rnorm2);
        iter++;
    }
    stats_.relResidual = rnorm / bnorm;
    stats_.converged = rnorm <= target;
    return iter;
}

void PoissonSolver3D::solve(Grid3D& grid, const SimParams& /*params*/,
                             int maxIter, double tol) {
    const size_t N = grid.totalCells;
    c_.assign(N, 0.0);
    src_.resize(N);
    b_.resize(N);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(N); i++) src_[i] = grid.rho[i] / EPS_0;

    for (int iz = 0; iz < grid.nz; iz++)
        for (int iy = 0; iy < grid.ny; iy++)
            for (int ix = 0; ix < grid.nx; ix++) {
                size_t id = grid.idx(ix, iy, iz);
                if (grid.isFixed(iz, id)) grid.V[id] = grid.V_fixed[id];
            }

    buildRHS(grid, src_, b_);
    stats_ = Stats{};
    stats_.cgIters = conjugateGradient(grid, c_, b_, grid.V, maxIter, tol);
    grid.computeEField();
}

void PoissonSolver3D::solveWithBoltzmann(Grid3D& grid, const SimParams& params,
                                          int outerIter, int cgIter) {
    const size_t N = grid.totalCells;
    const int n = static_cast<int>(N);
    const double Te = params.electronTemp_eV;       // [eV] == [V] per e
    const double n0 = params.plasmaDensity;
    const double vPlasma = params.grids.empty()
        ? 1000.0 + params.plasmaOffset_V
        : params.grids[0].voltage_V + params.plasmaOffset_V;
    const double kE = Q_E * n0 / EPS_0;              // e n0 / eps0  [V/m^2]

    c_.resize(N); src_.resize(N); b_.resize(N);
    std::vector<double> Vprev(N);

    // Dirichlet values are imposed exactly (no relaxation), so an RF change
    // to V_fixed takes effect immediately.
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int iz = 0; iz < grid.nz; iz++)
        for (int iy = 0; iy < grid.ny; iy++)
            for (int ix = 0; ix < grid.nx; ix++) {
                size_t id = grid.idx(ix, iy, iz);
                if (grid.isFixed(iz, id)) grid.V[id] = grid.V_fixed[id];
            }

    stats_ = Stats{};
    int totalCG = 0;
    for (int it = 0; it < outerIter; it++) {
        // Newton linearisation of rho_e(V) = -e n0 exp((min(V,Vp)-Vp)/Te):
        //   -lap V = rho_i/eps0 - kE*e(Vk) - kE*e(Vk)/Te * (V - Vk)
        //   => (-lap + c) V = rho_i/eps0 - kE*e(Vk) + c*Vk,  c = kE*e(Vk)/Te
        // (c = 0 where V >= Vp, where the density is capped at n0).
        // Plume electrons downstream of the last grid, n = n_inf exp((V-Vp)/Te),
        // capped at exp(3) n_inf (~20x, ample for quasi-neutrality inside the
        // beam) and held constant above the cap, like the upstream electrons.
        // A cap of exp(20) let the density jump ~5e8-fold where the potential
        // was well above Vp (e.g. when the beam front first reaches the
        // downstream boundary with the plume referenced to a fixed Vp); the
        // Newton step then overshot and produced ~1e9 V/m field spikes.
        const double kP = Q_E * grid.plumeDensity / EPS_0;
        const double TeP = grid.plumeTe, VP = grid.plumeV;
        const int izPlume = static_cast<int>(std::ceil(grid.plumeZStart_mm / grid.dz));
        const int nxy = grid.nx * grid.ny;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            const double V = grid.V[i];
            const double e = std::exp((std::min(V, vPlasma) - vPlasma) / Te);
            double c = (V < vPlasma) ? kE * e / Te : 0.0;
            double s = grid.rho[i] / EPS_0 - kE * e;
            if (kP > 0.0 && i / nxy >= izPlume) {
                const double x = (V - VP) / TeP;
                constexpr double xCap = 3.0;
                const double ep = std::exp(std::min(x, xCap));
                s -= kP * ep;
                if (x < xCap) c += kP * ep / TeP;
            }
            c_[i]   = c;
            src_[i] = s + c * V;
            Vprev[i] = V;
        }
        buildRHS(grid, src_, b_);   // c_ is ignored on Dirichlet rows

        // 1e-6 relative: well below the particle noise in rho; tighter
        // tolerances change no diagnostic but cost ~2.5x more CG iterations.
        totalCG += conjugateGradient(grid, c_, b_, grid.V, cgIter, 1e-6);

        double maxDV = 0.0;
        #pragma omp parallel for reduction(max:maxDV) schedule(static)
        for (int i = 0; i < n; i++)
            maxDV = std::max(maxDV, std::abs(grid.V[i] - Vprev[i]));

        stats_.newtonIters = it + 1;
        stats_.maxDeltaV = maxDV;
        const bool cgOk = stats_.converged;   // set by conjugateGradient
        stats_.converged = cgOk && maxDV < 1e-4 * Te;
        if (stats_.converged) break;
    }
    stats_.cgIters = totalCG;
    grid.computeEField();
}

} // namespace BEMCS
