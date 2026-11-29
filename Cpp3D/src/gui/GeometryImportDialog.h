#pragma once
#include "geometry/STEPImporter.h"
#include "geometry/Mesh3D.h"
#include <QDialog>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QPushButton>
#include <QLabel>
#include <QComboBox>
#include <QTreeWidget>
#include <QMap>
#include <QSet>
#include <QCheckBox>
#include <QGroupBox>
#include <QStringList>
#include <map>

#ifdef USE_VTK
#include <QVTKOpenGLNativeWidget.h>
#include <vtkSmartPointer.h>
#include <vtkRenderer.h>
#include <vtkActor.h>
#include <vtkPolyData.h>
#include <vtkCellPicker.h>
#include <vtkIntArray.h>
#include <vtkPlane.h>
#endif

namespace BEMCS {

// ============================================================================
// Geometry Import Dialog
//
// - Browse and select STEP files, set tessellation quality and units
// - Optionally import only a section of a large grid set
// - Preview in 3D; click bodies, faces or edges to select them
//   (Ctrl/Shift+click adds to the selection, dragging rotates the view)
// - Assign a potential (electrode voltage) or mark the selection as the
//   particle emitter
// - Cut view along XZ/XY/YZ to see inner faces
// ============================================================================
class GeometryImportDialog : public QDialog {
    Q_OBJECT

public:
    enum class Pick { Body = 0, Face = 1, Edge = 2 };

    explicit GeometryImportDialog(QWidget* parent = nullptr);

    const SurfaceMesh& getMesh() const { return importedMesh_; }
    bool hasValidMesh() const { return !importedMesh_.empty(); }

    double getVoltage() const;
    double getDeflection() const;
    double getScaleFactor() const;

    // Electrode voltage per CAD body. A conductor is one equipotential, so a
    // potential set on a face or edge applies to the solid it belongs to; a
    // potential set on the body itself takes precedence. Bodies whose faces
    // and edges disagree get the most common value, with a note in warnings.
    std::map<int, double> getBodyVoltages(QStringList* warnings = nullptr) const;

    // Bounding box [mm] of everything marked as emitter. False if none.
    bool getEmitterBox(Vec3& lo, Vec3& hi) const;

    // Section import: when enabled, only this box (mm, in the frame after
    // the optional rotation) was imported, and the simulation domain's side
    // walls should sit exactly on it. Returns false if no section was used.
    bool getSectionBox(double& x0, double& x1, double& y0, double& y1) const;

private slots:
    void browseFile();
    void doImport();
    void onAssignVoltage();
    void onSetEmitter();
    void onClearAssignment();
    void onTreeSelectionChanged();
    void onSelectionModeChanged();
    void onCutPlaneToggled(bool enabled);
    void onCutPlaneAxisChanged(int index);

private:
    Pick pickMode() const;
    void rebuildTree();
    void refreshTreeLabels();
    void buildPreviewMesh();
    void refreshColors();          // assignments + selection -> preview colours
    void updateClipPlane();
    void selectFromPick(int id, bool additive);
    void syncTreeFromSelection();

    // Assignment bookkeeping (ids in the current pick mode)
    QMap<int, double>& voltageMap(Pick m);
    QSet<int>& emitterSet(Pick m);
    QString assignmentText(Pick m, int id) const;
    // Effective potential of a face / edge for colouring (own, else body's)
    bool facePotential(int faceId, double& V) const;
    bool edgePotential(int edgeId, double& V) const;

    QLineEdit*       editFilePath_;
    QDoubleSpinBox*  spinDeflection_;
    QDoubleSpinBox*  spinVoltage_;
    QDoubleSpinBox*  spinScale_;
    QComboBox*       comboUnits_;

    // Optional section import (box, beam-axis range, lattice rotation)
    QGroupBox*       sectionGroup_;
    QDoubleSpinBox*  spinSecX0_; QDoubleSpinBox* spinSecX1_;
    QDoubleSpinBox*  spinSecY0_; QDoubleSpinBox* spinSecY1_;
    QDoubleSpinBox*  spinSecZ0_; QDoubleSpinBox* spinSecZ1_;
    QDoubleSpinBox*  spinSecRot_;
    QDoubleSpinBox*  spinSecRotX_; QDoubleSpinBox* spinSecRotY_;
    bool sectionUsed_ = false;
    double sectionBox_[4] = {0, 0, 0, 0};

    QLabel*          lblStatus_;
    QPushButton*     btnImport_;
    QPushButton*     btnApply_;

    SurfaceMesh importedMesh_;
    STEPImporter importer_;

    // Selection
    QComboBox*   comboSelectionMode_;   // Body / Face / Edge
    QTreeWidget* faceTree_;
    QLabel*      lblSelection_;
    QPushButton* btnAssignVoltage_;
    QPushButton* btnSetEmitter_;
    QPushButton* btnClear_;
    QSet<int>    selected_;             // ids in the current pick mode

    // Assignments, per entity kind
    QMap<int, double> bodyV_, faceV_, edgeV_;
    QSet<int> emitBodies_, emitFaces_, emitEdges_;

    // Topology lookups
    QMap<int, QSet<int>> bodyToFaces_;
    QMap<int, int> faceToBody_;
    QMap<int, int> edgeIndex_;          // edgeId -> index in importedMesh_.edges

    // Cut plane controls
    QCheckBox*   chkCutPlane_;
    QComboBox*   comboCutAxis_;

    // 3D preview with picking
#ifdef USE_VTK
    QVTKOpenGLNativeWidget* previewWidget_;
    vtkSmartPointer<vtkRenderer> previewRenderer_;
    vtkSmartPointer<vtkActor> meshActor_;
    vtkSmartPointer<vtkActor> edgeActor_;
    vtkSmartPointer<vtkPolyData> previewPolyData_;
    vtkSmartPointer<vtkPolyData> edgePolyData_;
    vtkSmartPointer<vtkCellPicker> cellPicker_;
    vtkSmartPointer<vtkPlane> clipPlane_;
    int pressPos_[2] = {0, 0};

    void setupPickerCallback();
    void onClick(int x, int y, bool additive);
    void applyClipToMapper();
#else
    void applyClipToMapper() {}
#endif

    bool ignoreTreeSelection_ = false;
};

} // namespace BEMCS
