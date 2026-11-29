#pragma once
#include "Mesh3D.h"
#include <cstdint>
#include <vector>

namespace BEMCS {

// ============================================================================
// Scanline voxelizer for closed triangle surfaces (one mask per CAD body).
//
// For every (iy, iz) row of grid nodes a ray is cast along +x and its
// crossings with the body's triangles are sorted; nodes between successive
// crossing pairs are inside (even-odd rule). Triangles are bucketed by the
// rows their (y, z) bounding box covers, so each row only tests nearby
// triangles: cost ~ O(rows * triangles-per-row) instead of O(nodes * triangles).
//
// The ray is offset by a tiny irrational fraction of a cell in y and z, so it
// never passes exactly through a mesh edge or vertex (where a naive test
// counts a crossing twice and produces streaks of flipped voxels).
//
// Grid node (ix, iy, iz) sits at origin + (ix*dx, iy*dy, iz*dz) [mm].
// ============================================================================
struct VoxelGridSpec {
    int nx = 0, ny = 0, nz = 0;
    double dx = 0, dy = 0, dz = 0;
    Vec3 origin;    // world position of node (0,0,0) [mm]
};

// Returns one mask (size nx*ny*nz, index iz*ny*nx + iy*nx + ix) per body id
// in [0, numBodies). Triangles with bodyId outside that range are ignored.
std::vector<std::vector<uint8_t>> voxelizeBodies(const SurfaceMesh& mesh,
                                                 const VoxelGridSpec& g,
                                                 int numBodies);

} // namespace BEMCS
