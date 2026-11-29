#include "geometry/CadDomain.h"
#include "geometry/Voxelizer.h"
#include "core/Grid3D.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>

namespace BEMCS {

bool buildCadDomain(const SurfaceMesh& meshIn, const CadDomainOptions& opt,
                    SimParams& p, CadDomain& out, std::string& error) {
    out = CadDomain{};
    if (meshIn.empty()) { error = "No geometry imported."; return false; }
    if (opt.bodyVoltage.empty()) {
        error = "No electrode voltages assigned. In the import dialog, select each "
                "electrode (body or face) and click Set Voltage.";
        return false;
    }

    int nBodies = 0;
    for (const auto& t : meshIn.triangles) nBodies = std::max(nBodies, t.bodyId + 1);
    std::set<int> allBodies;
    for (const auto& t : meshIn.triangles) allBodies.insert(t.bodyId);

    // Per-body z ranges (before any mirroring)
    std::vector<Vec3> lo(nBodies, Vec3(1e30, 1e30, 1e30)), hi(nBodies, Vec3(-1e30, -1e30, -1e30));
    for (const auto& t : meshIn.triangles) {
        if (t.bodyId < 0) continue;
        for (int v : t.vertices) {
            const Vec3& q = meshIn.vertices[v];
            Vec3& a = lo[t.bodyId]; Vec3& b = hi[t.bodyId];
            a.x = std::min(a.x, q.x); a.y = std::min(a.y, q.y); a.z = std::min(a.z, q.z);
            b.x = std::max(b.x, q.x); b.y = std::max(b.y, q.y); b.z = std::max(b.z, q.z);
        }
    }

    struct El { std::vector<int> bodies; double z0, z1, V; };
    std::vector<El> el;
    for (const auto& [b, V] : opt.bodyVoltage) {
        if (b < 0 || b >= nBodies || lo[b].z > hi[b].z) continue;
        el.push_back({{b}, lo[b].z, hi[b].z, V});
    }
    if (el.empty()) { error = "The bodies with voltages have no geometry."; return false; }
    out.skippedBodies = static_cast<int>(allBodies.size()) - static_cast<int>(el.size());

    // Beam direction: the emitter must be upstream (lower z) of the
    // electrode stack. If it is downstream, mirror the geometry in z.
    SurfaceMesh mesh = meshIn;
    double emZ0 = opt.emitLo.z, emZ1 = opt.emitHi.z;
    if (opt.hasEmitter) {
        double mid = 0.0;
        for (const auto& e : el) mid += 0.5 * (e.z0 + e.z1);
        mid /= el.size();
        if (0.5 * (emZ0 + emZ1) > mid) {
            out.mirroredZ = true;
            const double t = emZ0; emZ0 = -emZ1; emZ1 = -t;
            for (auto& v : mesh.vertices) v.z = -v.z;
            for (auto& e : el) { double z0 = -e.z1, z1 = -e.z0; e.z0 = z0; e.z1 = z1; }
            for (int b = 0; b < nBodies; b++) {
                double z0 = -hi[b].z, z1 = -lo[b].z; lo[b].z = z0; hi[b].z = z1;
            }
        }
    }

    // Order along the beam, merge overlapping same-voltage bodies
    std::sort(el.begin(), el.end(), [](const El& a, const El& b) { return a.z0 < b.z0; });
    std::vector<El> merged;
    for (auto& e : el) {
        if (!merged.empty() && e.z0 < merged.back().z1) {
            El& m = merged.back();
            if (std::abs(e.V - m.V) > 1e-9) {
                std::ostringstream s;
                s << "Bodies " << m.bodies.front() << " (" << m.V << " V) and " << e.bodies.front()
                  << " (" << e.V << " V) overlap along the beam axis (z) but have different "
                     "voltages. Electrodes must be stacked along z.";
                error = s.str();
                return false;
            }
            m.bodies.insert(m.bodies.end(), e.bodies.begin(), e.bodies.end());
            m.z1 = std::max(m.z1, e.z1);
            continue;
        }
        merged.push_back(e);
    }

    // Domain: electrodes' x/y box, plasma upstream, drift downstream
    double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
    for (const auto& e : merged)
        for (int b : e.bodies) {
            x0 = std::min(x0, lo[b].x); x1 = std::max(x1, hi[b].x);
            y0 = std::min(y0, lo[b].y); y1 = std::max(y1, hi[b].y);
        }
    if (opt.useBox) { x0 = opt.boxX0; x1 = opt.boxX1; y0 = opt.boxY0; y1 = opt.boxY1; }
    p.Lx = x1 - x0;
    p.Ly = y1 - y0;
    if (p.Lx <= 0 || p.Ly <= 0) { error = "Electrodes have zero transverse extent."; return false; }

    // Upstream plasma length: from the emitter if it lies upstream of the
    // first electrode (by at least 3 cells), else the default.
    auto cell = [&](double Lz) {
        return opt.cellSize_mm > 0 ? opt.cellSize_mm
                                   : std::max(std::min({p.Lx, p.Ly, Lz}) / 100.0, 0.01);
    };
    double zStart = merged.front().z0 - opt.upstream_mm;
    if (opt.hasEmitter) {
        const double zE = emZ1;   // emitter side facing the electrodes
        const double hE = cell(merged.back().z1 + opt.drift_mm - zE);
        if (merged.front().z0 - zE >= 3.0 * hE) { zStart = zE; out.emitterSetsUpstream = true; }
    }
    p.Lz = merged.back().z1 + opt.drift_mm - zStart;
    const double h = cell(p.Lz);
    p.dx = p.dy = p.dz = h;

    const long long cells = static_cast<long long>(p.Lx / h + 2) * static_cast<long long>(p.Ly / h + 2) *
                            static_cast<long long>(p.Lz / h + 2);
    if (cells > opt.maxCells) {
        std::ostringstream s;
        s << "Domain " << p.Lx << " x " << p.Ly << " x " << p.Lz << " mm at " << h
          << " mm cells needs ~" << cells / 1000000.0 << " M cells (limit "
          << opt.maxCells / 1000000.0 << " M). Increase the cell size in Mesh > Meshing Options, "
             "or import a smaller section of the grids.";
        error = s.str();
        return false;
    }

    p.firstGridZ_mm = merged.front().z0 - zStart;
    p.grids.clear();
    for (size_t k = 0; k < merged.size(); k++) {
        GridOptic g;
        g.voltage_V = merged[k].V;
        g.thickness_mm = merged[k].z1 - merged[k].z0;
        g.gap_mm = (k + 1 < merged.size()) ? merged[k + 1].z0 - merged[k].z1 : 1.0;
        p.grids.push_back(g);
    }
    p.injectFullCrossSection = true;
    p.injectBox = false;
    if (opt.hasEmitter) {
        // Emitter footprint in domain coordinates, clipped to the domain
        const double ex0 = std::max(opt.emitLo.x, x0) - x0, ex1 = std::min(opt.emitHi.x, x1) - x0;
        const double ey0 = std::max(opt.emitLo.y, y0) - y0, ey1 = std::min(opt.emitHi.y, y1) - y0;
        const double frac = (ex1 > ex0 && ey1 > ey0) ? (ex1 - ex0) * (ey1 - ey0) / (p.Lx * p.Ly) : 0.0;
        if (frac <= 0.0) {
            error = "The emitter does not overlap the simulation domain in x/y.";
            return false;
        }
        if (frac < 0.99) {
            p.injectBox = true;
            p.injectX0 = ex0; p.injectX1 = ex1; p.injectY0 = ey0; p.injectY1 = ey1;
            out.emitterLimitsInjection = true;
        }
    }

    // Voxelise each body on the PIC grid, OR bodies of one electrode together
    Grid3D probe; probe.initialize(p);
    VoxelGridSpec spec;
    spec.nx = probe.nx; spec.ny = probe.ny; spec.nz = probe.nz;
    spec.dx = probe.dx; spec.dy = probe.dy; spec.dz = probe.dz;
    spec.origin = Vec3(x0, y0, zStart);
    auto all = voxelizeBodies(mesh, spec, nBodies);
    for (const auto& e : merged) {
        std::vector<uint8_t> m(probe.totalCells, 0);
        for (int b : e.bodies)
            for (size_t i = 0; i < m.size() && i < all[b].size(); i++) m[i] |= all[b][i];
        out.masks.push_back(std::move(m));
        out.voltages.push_back(e.V);
        out.bodies.push_back(e.bodies);
    }
    return true;
}

} // namespace BEMCS
