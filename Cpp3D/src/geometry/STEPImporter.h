#pragma once
#include "Mesh3D.h"
#include <array>
#include <string>

namespace BEMCS {

// ============================================================================
// STEP File Importer using OpenCASCADE Technology (OCCT)
//
// Reads CAD geometry from STEP files and converts to triangulated
// surface mesh for use in the PIC simulation.
// ============================================================================
class STEPImporter {
public:
    // Import a STEP file and return triangulated surface mesh
    // Units are converted to mm.
    // meshDeflection controls tessellation quality (smaller = finer)
    // meshDeflection: chordal tolerance [mm]. angularDeflection [rad]: if
    // <= 0, 0.5 * meshDeflection (previous behaviour). Small holes in large
    // grids need a small chordal and a moderate angular tolerance, e.g.
    // (0.005, 0.1), or the triangle count explodes.
    bool import(const std::string& filePath, SurfaceMesh& outMesh,
                double meshDeflection = 0.1, double angularDeflection = -1.0);

    // Only tessellate solids whose bounding box intersects this box [mm].
    // Large assemblies (whole thrusters) otherwise produce meshes too big
    // to hold in memory at aperture-resolving tolerances. Body ids still
    // count every solid in the file, so they are stable across regions.
    void setRegion(double x0, double x1, double y0, double y1, double z0, double z1) {
        region_ = {x0, x1, y0, y1, z0, z1};
        useRegion_ = true;
    }
    void clearRegion() { useRegion_ = false; useClip_ = false; }

    // Additionally cut every selected solid down to a box before meshing
    // (OpenCASCADE boolean common). The box [x0,x1]x[y0,y1]x[z0,z1] is
    // rotated by rotDeg about the z-axis line through (cx, cy) to place it in
    // the CAD frame. Use it
    // to take a small section of a large perforated grid: meshing a plate
    // face with thousands of holes is very slow, a section with a dozen is
    // instant. Implies setRegion() with the box's bounding region.
    void setClipBox(double x0, double x1, double y0, double y1, double z0, double z1,
                    double rotDeg = 0.0, double cx = 0.0, double cy = 0.0);

    // Get last error message
    const std::string& getError() const { return lastError_; }

    // Supported file extensions
    static bool isSupported(const std::string& filePath);

private:
    std::string lastError_;
    bool useRegion_ = false;
    std::array<double, 6> region_{};
    bool useClip_ = false;
    std::array<double, 9> clip_{};
};

} // namespace BEMCS
