#include "geometry/STEPImporter.h"
#include <algorithm>
#include <cmath>
#include <cctype>

#ifdef USE_OCCT
#include <STEPControl_Reader.hxx>
#include <BRep_Tool.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <IMeshTools_Parameters.hxx>
#include <BRepBndLib.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <gp_Trsf.hxx>
#include <gp_Ax1.hxx>
#include <Bnd_Box.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Solid.hxx>
#include <TopoDS_Shape.hxx>
#include <Poly_Triangulation.hxx>
#include <TopLoc_Location.hxx>
#include <gp_Pnt.hxx>
#include <gp_Vec.hxx>
#include <Standard_Handle.hxx>
#include <TopExp.hxx>
#include <TopoDS_Edge.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_DataMapOfShapeInteger.hxx>
#include <TopTools_ListOfShape.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <GCPnts_TangentialDeflection.hxx>
#endif

namespace BEMCS {

bool STEPImporter::isSupported(const std::string& filePath) {
    std::string ext = filePath.substr(filePath.find_last_of('.') + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == "step" || ext == "stp");
}

void STEPImporter::setClipBox(double x0, double x1, double y0, double y1, double z0,
                              double z1, double rotDeg, double cx, double cy) {
    clip_ = {x0, x1, y0, y1, z0, z1, rotDeg, cx, cy};
    useClip_ = true;
    // Region: bounding square of the rotated box around (cx, cy)
    double R = 0.0;
    for (double x : {x0, x1})
        for (double y : {y0, y1}) R = std::max(R, std::hypot(x - cx, y - cy));
    if (rotDeg == 0.0) setRegion(x0, x1, y0, y1, z0, z1);
    else setRegion(cx - R, cx + R, cy - R, cy + R, z0, z1);
}

bool STEPImporter::import(const std::string& filePath, SurfaceMesh& outMesh,
                           double meshDeflection, double angularDeflection) {
    outMesh.clear();

#ifdef USE_OCCT
    // ── Read STEP file ─────────────────────────────────────────────────
    STEPControl_Reader reader;
    IFSelect_ReturnStatus status = reader.ReadFile(filePath.c_str());

    if (status != IFSelect_RetDone) {
        lastError_ = "Failed to read STEP file: " + filePath;
        return false;
    }

    reader.TransferRoots();
    TopoDS_Shape shape = reader.OneShape();

    if (shape.IsNull()) {
        lastError_ = "No valid shape found in STEP file";
        return false;
    }

    // ── Tessellate the shape (or only the solids in the region) ────────
    const double angDefl = angularDeflection > 0.0 ? angularDeflection : meshDeflection * 0.5;
    auto inRegion = [&](const TopoDS_Shape& sh) {
        if (!useRegion_) return true;
        Bnd_Box box;
        BRepBndLib::Add(sh, box);
        if (box.IsVoid()) return false;
        double x0, y0, z0, x1, y1, z1;
        box.Get(x0, y0, z0, x1, y1, z1);
        return !(x1 < region_[0] || x0 > region_[1] || y1 < region_[2] || y0 > region_[3] ||
                 z1 < region_[4] || z0 > region_[5]);
    };
    if (!useRegion_) {
        BRepMesh_IncrementalMesh mesher(shape, meshDeflection, Standard_False,
                                        angDefl, Standard_True);
        mesher.Perform();
        if (!mesher.IsDone()) {
            lastError_ = "Tessellation failed";
            return false;
        }
    }

    // ── Extract triangulated faces ─────────────────────────────────────
    // Iterate by solid first to track body IDs, then faces within each solid.
    // If the shape has no solids (e.g. a shell), fall back to flat face iteration.
    int globalVertexOffset = 0;
    int cadFaceIndex = 0;
    int cadEdgeIndex = 0;
    TopTools_DataMapOfShapeInteger faceIndex;   // face shape -> cadFaceIndex

    auto extractFace = [&](const TopoDS_Face& face, int bodyIdx) {
        TopLoc_Location location;
        Handle(Poly_Triangulation) triangulation =
            BRep_Tool::Triangulation(face, location);

        if (triangulation.IsNull()) return;

        int nbNodes = triangulation->NbNodes();
        int nbTris = triangulation->NbTriangles();

        for (int i = 1; i <= nbNodes; i++) {
            gp_Pnt pt = triangulation->Node(i);
            pt.Transform(location.Transformation());
            outMesh.vertices.push_back(Vec3(pt.X(), pt.Y(), pt.Z()));
        }

        for (int i = 1; i <= nbTris; i++) {
            int n1, n2, n3;
            triangulation->Triangle(i).Get(n1, n2, n3);

            Triangle tri;
            tri.vertices[0] = globalVertexOffset + n1 - 1;
            tri.vertices[1] = globalVertexOffset + n2 - 1;
            tri.vertices[2] = globalVertexOffset + n3 - 1;

            const Vec3& v0 = outMesh.vertices[tri.vertices[0]];
            const Vec3& v1 = outMesh.vertices[tri.vertices[1]];
            const Vec3& v2 = outMesh.vertices[tri.vertices[2]];
            Vec3 e1 = v1 - v0;
            Vec3 e2 = v2 - v0;
            tri.normal = e1.cross(e2).normalized();

            if (face.Orientation() == TopAbs_REVERSED) {
                std::swap(tri.vertices[1], tri.vertices[2]);
                tri.normal = tri.normal * -1.0;
            }

            tri.faceId = cadFaceIndex;
            tri.bodyId = bodyIdx;
            outMesh.triangles.push_back(tri);
        }

        faceIndex.Bind(face, cadFaceIndex);
        globalVertexOffset += nbNodes;
        cadFaceIndex++;
    };

    // Edges of a solid as polylines, with the faces that share them
    auto extractEdges = [&](const TopoDS_Shape& solid, int bodyIdx) {
        TopTools_IndexedDataMapOfShapeListOfShape edgeFaces;
        TopExp::MapShapesAndAncestors(solid, TopAbs_EDGE, TopAbs_FACE, edgeFaces);
        for (int i = 1; i <= edgeFaces.Extent(); i++) {
            const TopoDS_Edge& edge = TopoDS::Edge(edgeFaces.FindKey(i));
            if (BRep_Tool::Degenerated(edge)) continue;
            EdgeCurve ec;
            try {
                BRepAdaptor_Curve curve(edge);
                GCPnts_TangentialDeflection disc(curve, angDefl, meshDeflection);
                for (int k = 1; k <= disc.NbPoints(); k++) {
                    gp_Pnt pt = disc.Value(k);
                    ec.points.push_back(Vec3(pt.X(), pt.Y(), pt.Z()));
                }
            } catch (...) {
                continue;
            }
            if (ec.points.size() < 2) continue;
            for (TopTools_ListOfShape::Iterator it(edgeFaces.FindFromIndex(i)); it.More(); it.Next())
                if (faceIndex.IsBound(it.Value())) ec.faceIds.push_back(faceIndex.Find(it.Value()));
            ec.edgeId = cadEdgeIndex++;
            ec.bodyId = bodyIdx;
            outMesh.edges.push_back(std::move(ec));
        }
    };

    // Check if there are solids in the shape
    bool hasSolids = false;
    for (TopExp_Explorer solidExp(shape, TopAbs_SOLID); solidExp.More();
         solidExp.Next()) {
        hasSolids = true;
        break;
    }

    if (hasSolids) {
        int bodyIndex = 0;
        for (TopExp_Explorer solidExp(shape, TopAbs_SOLID); solidExp.More();
             solidExp.Next(), bodyIndex++) {
            TopoDS_Shape solid = solidExp.Current();
            if (!inRegion(solid)) continue;   // bodyIndex still advances
            if (useClip_) {
                // Box in the rotated frame, rotated back into the CAD frame.
                TopoDS_Shape box = BRepPrimAPI_MakeBox(gp_Pnt(clip_[0], clip_[2], clip_[4]),
                                                       gp_Pnt(clip_[1], clip_[3], clip_[5])).Shape();
                if (clip_[6] != 0.0) {
                    gp_Trsf rot;
                    rot.SetRotation(gp_Ax1(gp_Pnt(clip_[7], clip_[8], 0.0), gp_Dir(0, 0, 1)),
                                    clip_[6] * M_PI / 180.0);
                    box = BRepBuilderAPI_Transform(box, rot, Standard_True).Shape();
                }
                BRepAlgoAPI_Common common(solid, box);
                if (!common.IsDone()) continue;
                solid = common.Shape();
                if (solid.IsNull()) continue;
            }
            if (useRegion_) {
                // No interior vertices on faces: a perforated grid plate is one
                // planar face with thousands of holes, and interior refinement
                // to a fine deflection exhausts memory. The voxeliser only
                // needs the boundary to be accurate.
                IMeshTools_Parameters prm;
                prm.Deflection = meshDeflection;
                prm.Angle = angDefl;
                prm.Relative = Standard_False;
                prm.InParallel = Standard_True;
                prm.InternalVerticesMode = Standard_False;
                prm.ControlSurfaceDeflection = Standard_False;
                BRepMesh_IncrementalMesh m(solid, prm);
            }
            for (TopExp_Explorer faceExp(solid, TopAbs_FACE); faceExp.More();
                 faceExp.Next()) {
                extractFace(TopoDS::Face(faceExp.Current()), bodyIndex);
            }
            extractEdges(solid, bodyIndex);
        }
    } else {
        // No solids — iterate faces directly, all body 0
        for (TopExp_Explorer faceExp(shape, TopAbs_FACE); faceExp.More();
             faceExp.Next()) {
            extractFace(TopoDS::Face(faceExp.Current()), 0);
        }
    }

    if (outMesh.triangles.empty()) {
        lastError_ = "No triangles extracted from STEP file";
        return false;
    }

    return true;

#else
    lastError_ = "OpenCASCADE not available. Rebuild with -DUSE_OCCT=ON";
    return false;
#endif
}

} // namespace BEMCS
