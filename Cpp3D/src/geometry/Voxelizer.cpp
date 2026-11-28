#include "geometry/Voxelizer.h"
#include <algorithm>
#include <cmath>

namespace BEMCS {

std::vector<std::vector<uint8_t>> voxelizeBodies(const SurfaceMesh& mesh,
                                                 const VoxelGridSpec& g,
                                                 int numBodies) {
    const size_t N = static_cast<size_t>(g.nx) * g.ny * g.nz;
    std::vector<std::vector<uint8_t>> masks(numBodies, std::vector<uint8_t>(N, 0));
    if (g.nx < 1 || g.ny < 1 || g.nz < 1) return masks;

    // Irrational sub-cell offsets keep rays off edges and vertices.
    const double ey = 1.234567e-4 * g.dy, ez = 2.718281e-4 * g.dz;
    const int rows = g.ny * g.nz;

    for (int b = 0; b < numBodies; b++) {
        // Bucket triangles of this body by the rows they can intersect.
        std::vector<std::vector<int>> bucket(rows);
        for (int t = 0; t < static_cast<int>(mesh.triangles.size()); t++) {
            const Triangle& tr = mesh.triangles[t];
            if (tr.bodyId != b) continue;
            const Vec3& a = mesh.vertices[tr.vertices[0]];
            const Vec3& c = mesh.vertices[tr.vertices[1]];
            const Vec3& d = mesh.vertices[tr.vertices[2]];
            const double y0 = std::min({a.y, c.y, d.y}) - g.origin.y;
            const double y1 = std::max({a.y, c.y, d.y}) - g.origin.y;
            const double z0 = std::min({a.z, c.z, d.z}) - g.origin.z;
            const double z1 = std::max({a.z, c.z, d.z}) - g.origin.z;
            int iy0 = std::max(0, static_cast<int>(std::ceil((y0 - ey) / g.dy)));
            int iy1 = std::min(g.ny - 1, static_cast<int>(std::floor((y1 - ey) / g.dy)));
            int iz0 = std::max(0, static_cast<int>(std::ceil((z0 - ez) / g.dz)));
            int iz1 = std::min(g.nz - 1, static_cast<int>(std::floor((z1 - ez) / g.dz)));
            for (int iz = iz0; iz <= iz1; iz++)
                for (int iy = iy0; iy <= iy1; iy++) bucket[iz * g.ny + iy].push_back(t);
        }

        std::vector<uint8_t>& mask = masks[b];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int r = 0; r < rows; r++) {
            if (bucket[r].empty()) continue;
            const int iy = r % g.ny, iz = r / g.ny;
            const double py = g.origin.y + iy * g.dy + ey;
            const double pz = g.origin.z + iz * g.dz + ez;
            std::vector<double> xs;
            xs.reserve(bucket[r].size());
            for (int t : bucket[r]) {
                const Triangle& tr = mesh.triangles[t];
                const Vec3& A = mesh.vertices[tr.vertices[0]];
                const Vec3& B = mesh.vertices[tr.vertices[1]];
                const Vec3& C = mesh.vertices[tr.vertices[2]];
                // 2D barycentric test in the (y, z) projection.
                const double d = (B.y - A.y) * (C.z - A.z) - (C.y - A.y) * (B.z - A.z);
                if (d == 0.0) continue;                       // edge-on triangle
                const double u = ((py - A.y) * (C.z - A.z) - (C.y - A.y) * (pz - A.z)) / d;
                const double v = ((B.y - A.y) * (pz - A.z) - (py - A.y) * (B.z - A.z)) / d;
                if (u < 0.0 || v < 0.0 || u + v > 1.0) continue;
                xs.push_back(A.x + u * (B.x - A.x) + v * (C.x - A.x));
            }
            if (xs.size() < 2) continue;
            std::sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                int ix0 = std::max(0, static_cast<int>(std::ceil((xs[k] - g.origin.x) / g.dx)));
                int ix1 = std::min(g.nx - 1, static_cast<int>(std::floor((xs[k + 1] - g.origin.x) / g.dx)));
                const size_t base = static_cast<size_t>(iz) * g.ny * g.nx + static_cast<size_t>(iy) * g.nx;
                for (int ix = ix0; ix <= ix1; ix++) mask[base + ix] = 1;
            }
        }
    }
    return masks;
}

} // namespace BEMCS
