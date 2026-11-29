#include "gui/GeometryImportDialog.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QFormLayout>
#include <QGroupBox>
#include <QFileDialog>
#include <QMessageBox>
#include <QApplication>
#include <QInputDialog>
#include <QHeaderView>
#include <QSplitter>
#include <QGridLayout>
#include <QLabel>
#include <cmath>

#ifdef USE_VTK
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkCellArray.h>
#include <vtkTriangle.h>
#include <vtkPoints.h>
#include <vtkUnsignedCharArray.h>
#include <vtkCellData.h>
#include <vtkCamera.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkCallbackCommand.h>
#include <vtkClipPolyData.h>
#include <vtkPolyLine.h>
#include <vtkDataArray.h>
#include <vtkCommand.h>
#endif

namespace BEMCS {

// ── HSV color helper (reused in build & highlight) ────────────────────
static void hsvColor(int id, unsigned char rgb[3]) {
    double hue = std::fmod(id * 0.618033988749895, 1.0);
    double s = 0.55, v = 0.85;
    int hi = static_cast<int>(hue * 6.0) % 6;
    double f = hue * 6.0 - hi;
    double p = v * (1.0 - s);
    double q = v * (1.0 - f * s);
    double t = v * (1.0 - (1.0 - f) * s);
    double r, g, b;
    switch (hi) {
        case 0: r=v; g=t; b=p; break;
        case 1: r=q; g=v; b=p; break;
        case 2: r=p; g=v; b=t; break;
        case 3: r=p; g=q; b=v; break;
        case 4: r=t; g=p; b=v; break;
        default:r=v; g=p; b=q; break;
    }
    rgb[0] = static_cast<unsigned char>(r * 255);
    rgb[1] = static_cast<unsigned char>(g * 255);
    rgb[2] = static_cast<unsigned char>(b * 255);
}

GeometryImportDialog::GeometryImportDialog(QWidget* parent)
    : QDialog(parent) {
    setWindowTitle("Import STEP Geometry");
    setMinimumSize(1100, 750);

    auto mainLay = new QVBoxLayout(this);

    // ── File selection ─────────────────────────────────────────────────
    auto fileGroup = new QGroupBox("STEP File");
    auto fileLay = new QHBoxLayout();
    editFilePath_ = new QLineEdit();
    editFilePath_->setPlaceholderText("Select a .step/.stp/.STEP/.STP file...");
    auto btnBrowse = new QPushButton("Browse...");
    connect(btnBrowse, &QPushButton::clicked, this, &GeometryImportDialog::browseFile);
    fileLay->addWidget(editFilePath_);
    fileLay->addWidget(btnBrowse);
    fileGroup->setLayout(fileLay);
    mainLay->addWidget(fileGroup);

    // ── Import settings ────────────────────────────────────────────────
    auto settingsGroup = new QGroupBox("Import Settings");
    auto formLay = new QFormLayout();

    spinDeflection_ = new QDoubleSpinBox();
    spinDeflection_->setRange(0.001, 10.0);
    spinDeflection_->setValue(0.1);
    spinDeflection_->setSingleStep(0.01);
    spinDeflection_->setDecimals(3);
    spinDeflection_->setToolTip("Tessellation quality. Smaller = finer mesh.");
    formLay->addRow("Tessellation Deflection:", spinDeflection_);

    comboUnits_ = new QComboBox();
    comboUnits_->addItems({"Millimeters (mm)", "Meters (m)", "Inches (in)"});
    connect(comboUnits_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            [this](int idx) {
                double scales[] = {1.0, 1000.0, 25.4};
                spinScale_->setValue(scales[idx]);
            });
    formLay->addRow("Input Units:", comboUnits_);

    spinScale_ = new QDoubleSpinBox();
    spinScale_->setRange(0.001, 100000.0);
    spinScale_->setValue(1.0);
    spinScale_->setSingleStep(1.0);
    spinScale_->setDecimals(3);
    spinScale_->setToolTip("Scale factor to convert to mm");
    formLay->addRow("Scale Factor (→ mm):", spinScale_);

    spinVoltage_ = new QDoubleSpinBox();
    spinVoltage_->setRange(-10000, 50000);
    spinVoltage_->setValue(0);
    spinVoltage_->setSingleStep(100);
    spinVoltage_->setDecimals(0);
    spinVoltage_->setSuffix(" V");
    formLay->addRow("Default Voltage:", spinVoltage_);
    spinVoltage_->setToolTip("Starting value offered by Set Voltage");

    settingsGroup->setLayout(formLay);
    mainLay->addWidget(settingsGroup);

    // ── Optional section import ────────────────────────────────────────
    // Large perforated grids (thousands of holes) are slow to mesh and far
    // too big to simulate whole. Import a box with a few apertures instead;
    // with its x/y faces on mirror planes of the hole lattice, the domain's
    // symmetric side walls make it stand for the whole array.
    sectionGroup_ = new QGroupBox("Import a section only (recommended for large grids)");
    sectionGroup_->setCheckable(true);
    sectionGroup_->setChecked(false);
    auto secLay = new QGridLayout();
    auto mk = [](double v, double lo = -1e5, double hi = 1e5) {
        auto s = new QDoubleSpinBox();
        s->setRange(lo, hi); s->setDecimals(3); s->setValue(v); s->setSuffix(" mm");
        return s;
    };
    spinSecX0_ = mk(-3); spinSecX1_ = mk(3);
    spinSecY0_ = mk(-3); spinSecY1_ = mk(3);
    spinSecZ0_ = mk(-1e4); spinSecZ1_ = mk(1e4);
    spinSecRot_ = mk(0, -360, 360); spinSecRot_->setSuffix(" °");
    spinSecRotX_ = mk(0); spinSecRotY_ = mk(0);
    secLay->addWidget(new QLabel("X:"), 0, 0);  secLay->addWidget(spinSecX0_, 0, 1);
    secLay->addWidget(new QLabel("to"), 0, 2);  secLay->addWidget(spinSecX1_, 0, 3);
    secLay->addWidget(new QLabel("Y:"), 1, 0);  secLay->addWidget(spinSecY0_, 1, 1);
    secLay->addWidget(new QLabel("to"), 1, 2);  secLay->addWidget(spinSecY1_, 1, 3);
    secLay->addWidget(new QLabel("Z (beam):"), 2, 0); secLay->addWidget(spinSecZ0_, 2, 1);
    secLay->addWidget(new QLabel("to"), 2, 2);  secLay->addWidget(spinSecZ1_, 2, 3);
    secLay->addWidget(new QLabel("Rotate:"), 3, 0); secLay->addWidget(spinSecRot_, 3, 1);
    secLay->addWidget(new QLabel("about"), 3, 2);
    auto rotC = new QHBoxLayout(); rotC->addWidget(spinSecRotX_); rotC->addWidget(spinSecRotY_);
    secLay->addLayout(rotC, 3, 3);
    sectionGroup_->setToolTip(
        "Cut every solid to this box before meshing (as examples/cad_beam_extraction does).\n"
        "X/Y are in the frame after rotating the geometry about the beam axis through\n"
        "the given centre, so a hexagonal hole lattice can be lined up with the box.\n"
        "Z keeps only solids in that beam-axis range (leaves out chambers, magnets...).");
    // Fields only take space when the section import is switched on
    auto secBody = new QWidget();
    secBody->setLayout(secLay);
    secBody->setVisible(false);
    auto secOuter = new QVBoxLayout();
    secOuter->setContentsMargins(0, 0, 0, 0);
    secOuter->addWidget(secBody);
    sectionGroup_->setLayout(secOuter);
    connect(sectionGroup_, &QGroupBox::toggled, secBody, &QWidget::setVisible);
    mainLay->addWidget(sectionGroup_);

    // ── Import button & status ─────────────────────────────────────────
    btnImport_ = new QPushButton("Import && Preview");
    btnImport_->setObjectName("primary");
    connect(btnImport_, &QPushButton::clicked, this, &GeometryImportDialog::doImport);
    mainLay->addWidget(btnImport_);

    lblStatus_ = new QLabel("No file imported.");
    lblStatus_->setWordWrap(true);
    mainLay->addWidget(lblStatus_);

    // ── Splitter: 3D Preview (left) | Face/Body Tree (right) ──────────
    auto splitter = new QSplitter(Qt::Horizontal);

#ifdef USE_VTK
    // 3D Preview widget with cut plane controls
    auto previewGroup = new QGroupBox("3D Preview (click to select)");
    auto previewLay = new QVBoxLayout();

    // Cut plane toolbar
    auto cutRow = new QHBoxLayout();
    chkCutPlane_ = new QCheckBox("Cut Plane");
    chkCutPlane_->setToolTip("Clip geometry in half to reveal inner faces");
    connect(chkCutPlane_, &QCheckBox::toggled,
            this, &GeometryImportDialog::onCutPlaneToggled);
    cutRow->addWidget(chkCutPlane_);

    comboCutAxis_ = new QComboBox();
    comboCutAxis_->addItems({"XZ (cut along Y)", "XY (cut along Z)", "YZ (cut along X)"});
    comboCutAxis_->setEnabled(false);
    connect(comboCutAxis_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &GeometryImportDialog::onCutPlaneAxisChanged);
    cutRow->addWidget(comboCutAxis_);
    cutRow->addStretch();
    previewLay->addLayout(cutRow);

    previewWidget_ = new QVTKOpenGLNativeWidget();
    previewWidget_->setMinimumSize(400, 300);

    auto renWin = vtkSmartPointer<vtkGenericOpenGLRenderWindow>::New();
    previewWidget_->setRenderWindow(renWin);

    previewRenderer_ = vtkSmartPointer<vtkRenderer>::New();
    previewRenderer_->SetBackground(0.12, 0.12, 0.18);
    previewRenderer_->SetBackground2(0.22, 0.22, 0.32);
    previewRenderer_->GradientBackgroundOn();
    renWin->AddRenderer(previewRenderer_);

    meshActor_ = vtkSmartPointer<vtkActor>::New();
    previewRenderer_->AddActor(meshActor_);
    edgeActor_ = vtkSmartPointer<vtkActor>::New();
    previewRenderer_->AddActor(edgeActor_);

    cellPicker_ = vtkSmartPointer<vtkCellPicker>::New();
    cellPicker_->SetTolerance(0.005);

    clipPlane_ = vtkSmartPointer<vtkPlane>::New();

    previewLay->addWidget(previewWidget_);
    previewGroup->setLayout(previewLay);
    splitter->addWidget(previewGroup);

    setupPickerCallback();
#endif

    // ── Selection & assignment ────────────────────────────────────────
    auto faceGroup = new QGroupBox("Boundaries && Emitter");
    auto faceLay = new QVBoxLayout();

    auto modeRow = new QHBoxLayout();
    modeRow->addWidget(new QLabel("Select:"));
    comboSelectionMode_ = new QComboBox();
    comboSelectionMode_->addItems({"Body", "Face", "Edge"});
    comboSelectionMode_->setCurrentIndex(0);
    comboSelectionMode_->setToolTip(
        "Body: whole solids (an electrode plate)\n"
        "Face: individual CAD faces\n"
        "Edge: CAD edges, e.g. an aperture rim");
    connect(comboSelectionMode_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &GeometryImportDialog::onSelectionModeChanged);
    modeRow->addWidget(comboSelectionMode_);
    modeRow->addStretch();
    faceLay->addLayout(modeRow);

    auto hint = new QLabel("Click in the 3D view to select · Ctrl/Shift+click to add · "
                           "drag to rotate");
    hint->setWordWrap(true);
    hint->setStyleSheet("color: gray; font-size: 11px;");
    faceLay->addWidget(hint);

    faceTree_ = new QTreeWidget();
    faceTree_->setHeaderLabels({"Body", "Assignment"});
    faceTree_->header()->setStretchLastSection(true);
    faceTree_->setMinimumHeight(120);
    faceTree_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    connect(faceTree_, &QTreeWidget::itemSelectionChanged,
            this, &GeometryImportDialog::onTreeSelectionChanged);
    faceLay->addWidget(faceTree_);

    lblSelection_ = new QLabel("Nothing selected");
    faceLay->addWidget(lblSelection_);

    auto faceBtnRow = new QHBoxLayout();
    btnAssignVoltage_ = new QPushButton("Set Potential…");
    btnAssignVoltage_->setEnabled(false);
    btnAssignVoltage_->setToolTip("Fixed potential (electrode). A conductor is one "
                                  "equipotential: setting it on a face or edge sets the "
                                  "whole solid.");
    connect(btnAssignVoltage_, &QPushButton::clicked, this, &GeometryImportDialog::onAssignVoltage);
    faceBtnRow->addWidget(btnAssignVoltage_);

    btnSetEmitter_ = new QPushButton("Set as Emitter");
    btnSetEmitter_->setEnabled(false);
    btnSetEmitter_->setToolTip(
        "Particle source. Sets the beam direction, starts the plasma at the emitter if it\n"
        "lies upstream of the first electrode, and injects ions only over its x/y footprint\n"
        "(e.g. pick one aperture rim to extract through that hole only).");
    connect(btnSetEmitter_, &QPushButton::clicked, this, &GeometryImportDialog::onSetEmitter);
    faceBtnRow->addWidget(btnSetEmitter_);

    btnClear_ = new QPushButton("Clear");
    btnClear_->setEnabled(false);
    btnClear_->setToolTip("Remove potential and emitter assignments from the selection");
    connect(btnClear_, &QPushButton::clicked, this, &GeometryImportDialog::onClearAssignment);
    faceBtnRow->addWidget(btnClear_);

    faceLay->addLayout(faceBtnRow);
    faceGroup->setLayout(faceLay);
    splitter->addWidget(faceGroup);

    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 2);
    mainLay->addWidget(splitter, 1);

    // ── Dialog buttons ─────────────────────────────────────────────────
    btnApply_ = new QPushButton("Apply to Simulation");
    btnApply_->setEnabled(false);
    btnApply_->setObjectName("primary");
    connect(btnApply_, &QPushButton::clicked, this, &QDialog::accept);

    auto btnCancel = new QPushButton("Cancel");
    connect(btnCancel, &QPushButton::clicked, this, &QDialog::reject);

    auto btnRow = new QHBoxLayout();
    btnRow->addWidget(btnApply_);
    btnRow->addWidget(btnCancel);
    mainLay->addLayout(btnRow);
}

GeometryImportDialog::Pick GeometryImportDialog::pickMode() const {
    return static_cast<Pick>(comboSelectionMode_->currentIndex());
}

void GeometryImportDialog::browseFile() {
    QString path = QFileDialog::getOpenFileName(
        this, "Select STEP File", QString(),
        "STEP Files (*.step *.stp *.STEP *.STP *.Step);;All Files (*)");

    if (!path.isEmpty()) {
        editFilePath_->setText(path);
    }
}

void GeometryImportDialog::doImport() {
    QString path = editFilePath_->text();
    if (path.isEmpty()) {
        QMessageBox::warning(this, "No File", "Please select a STEP file first.");
        return;
    }

    lblStatus_->setText("Importing...");
    QApplication::processEvents();

    // Section: the importer works in CAD units, the dialog in mm.
    double scale = spinScale_->value();
    sectionUsed_ = sectionGroup_->isChecked();
    const double rotDeg = spinSecRot_->value();
    const double rotX = spinSecRotX_->value(), rotY = spinSecRotY_->value();
    importer_.clearRegion();
    if (sectionUsed_) {
        sectionBox_[0] = spinSecX0_->value(); sectionBox_[1] = spinSecX1_->value();
        sectionBox_[2] = spinSecY0_->value(); sectionBox_[3] = spinSecY1_->value();
        if (sectionBox_[1] <= sectionBox_[0] || sectionBox_[3] <= sectionBox_[2] ||
            spinSecZ1_->value() <= spinSecZ0_->value()) {
            QMessageBox::warning(this, "Section", "Each section range needs max > min.");
            lblStatus_->setText("No file imported.");
            return;
        }
        // Small margin so grid nodes on the box faces are classified correctly
        const double mg = 0.2;
        importer_.setClipBox((sectionBox_[0] - mg) / scale, (sectionBox_[1] + mg) / scale,
                             (sectionBox_[2] - mg) / scale, (sectionBox_[3] + mg) / scale,
                             spinSecZ0_->value() / scale, spinSecZ1_->value() / scale,
                             -rotDeg, rotX / scale, rotY / scale);
    }

    // Finer tolerances for sections: holes must stay round at cell scale
    bool ok = sectionUsed_
        ? importer_.import(path.toStdString(), importedMesh_,
                           std::min(spinDeflection_->value(), 0.02), 0.1)
        : importer_.import(path.toStdString(), importedMesh_,
                           spinDeflection_->value());

    if (!ok) {
        lblStatus_->setText("Import failed: " +
                            QString::fromStdString(importer_.getError()));
        btnApply_->setEnabled(false);
        return;
    }

    // Apply scale factor
    if (std::abs(scale - 1.0) > 1e-6) {
        for (auto& v : importedMesh_.vertices) {
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
        }
        for (auto& e : importedMesh_.edges)
            for (auto& v : e.points) { v.x *= scale; v.y *= scale; v.z *= scale; }
    }

    // Rotate into the section frame (same convention as the CLI example)
    if (sectionUsed_ && rotDeg != 0.0) {
        const double c = std::cos(rotDeg * M_PI / 180.0), sn = std::sin(rotDeg * M_PI / 180.0);
        auto rotate = [&](Vec3& v) {
            const double x = v.x - rotX, y = v.y - rotY;
            v.x = rotX + c * x - sn * y;
            v.y = rotY + sn * x + c * y;
        };
        for (auto& v : importedMesh_.vertices) rotate(v);
        for (auto& e : importedMesh_.edges)
            for (auto& v : e.points) rotate(v);
    }
    if (importedMesh_.empty()) {
        lblStatus_->setText("Import produced no geometry. Check the section box.");
        btnApply_->setEnabled(false);
        return;
    }

    // Topology lookups; a new import starts with no assignments
    bodyToFaces_.clear(); faceToBody_.clear(); edgeIndex_.clear();
    for (const auto& tri : importedMesh_.triangles) {
        bodyToFaces_[tri.bodyId].insert(tri.faceId);
        faceToBody_[tri.faceId] = tri.bodyId;
    }
    for (int i = 0; i < static_cast<int>(importedMesh_.edges.size()); i++)
        edgeIndex_[importedMesh_.edges[i].edgeId] = i;
    bodyV_.clear(); faceV_.clear(); edgeV_.clear();
    emitBodies_.clear(); emitFaces_.clear(); emitEdges_.clear();
    selected_.clear();

    // Show statistics
    Vec3 minPt, maxPt;
    importedMesh_.getBoundingBox(minPt, maxPt);

    // Count unique faces and bodies
    QSet<int> uniqueFaces, uniqueBodies;
    for (const auto& tri : importedMesh_.triangles) {
        uniqueFaces.insert(tri.faceId);
        uniqueBodies.insert(tri.bodyId);
    }

    QString status;
    status += QString("Import successful!\n");
    status += QString("Vertices: %1  |  Triangles: %2\n")
                  .arg(importedMesh_.vertices.size())
                  .arg(importedMesh_.triangles.size());
    status += QString("CAD Bodies: %1  |  Faces: %2  |  Edges: %3\n")
                  .arg(uniqueBodies.size()).arg(uniqueFaces.size())
                  .arg(importedMesh_.edges.size());
    status += QString("Bounding Box: (%1, %2, %3) to (%4, %5, %6) mm")
                  .arg(minPt.x, 0, 'f', 2).arg(minPt.y, 0, 'f', 2)
                  .arg(minPt.z, 0, 'f', 2)
                  .arg(maxPt.x, 0, 'f', 2).arg(maxPt.y, 0, 'f', 2)
                  .arg(maxPt.z, 0, 'f', 2);
    lblStatus_->setText(status);
    btnApply_->setEnabled(true);

    rebuildTree();
    btnAssignVoltage_->setEnabled(true);
    btnSetEmitter_->setEnabled(true);
    btnClear_->setEnabled(true);

    buildPreviewMesh();
}

bool GeometryImportDialog::getSectionBox(double& x0, double& x1, double& y0, double& y1) const {
    if (!sectionUsed_ || importedMesh_.empty()) return false;
    x0 = sectionBox_[0]; x1 = sectionBox_[1]; y0 = sectionBox_[2]; y1 = sectionBox_[3];
    return true;
}

double GeometryImportDialog::getVoltage() const {
    return spinVoltage_->value();
}

double GeometryImportDialog::getDeflection() const {
    return spinDeflection_->value();
}

double GeometryImportDialog::getScaleFactor() const {
    return spinScale_->value();
}

// ── Assignment bookkeeping ────────────────────────────────────────────

QMap<int, double>& GeometryImportDialog::voltageMap(Pick m) {
    return m == Pick::Body ? bodyV_ : m == Pick::Face ? faceV_ : edgeV_;
}

QSet<int>& GeometryImportDialog::emitterSet(Pick m) {
    return m == Pick::Body ? emitBodies_ : m == Pick::Face ? emitFaces_ : emitEdges_;
}

QString GeometryImportDialog::assignmentText(Pick m, int id) const {
    const QMap<int, double>& vm = m == Pick::Body ? bodyV_ : m == Pick::Face ? faceV_ : edgeV_;
    const QSet<int>& em = m == Pick::Body ? emitBodies_ : m == Pick::Face ? emitFaces_ : emitEdges_;
    QStringList parts;
    if (vm.contains(id)) parts << QString("Potential %1 V").arg(vm[id], 0, 'f', 0);
    if (em.contains(id)) parts << "Emitter";
    if (m == Pick::Body && !vm.contains(id)) {
        // Show potentials that reach the body through its faces / edges
        QSet<double> vs;
        for (int f : bodyToFaces_.value(id)) if (faceV_.contains(f)) vs.insert(faceV_[f]);
        for (const auto& e : importedMesh_.edges)
            if (e.bodyId == id && edgeV_.contains(e.edgeId)) vs.insert(edgeV_[e.edgeId]);
        if (vs.size() == 1) parts << QString("Potential %1 V (via face/edge)").arg(*vs.begin(), 0, 'f', 0);
        else if (vs.size() > 1) parts << "Mixed potentials";
    }
    return parts.isEmpty() ? QString("—") : parts.join(" · ");
}

bool GeometryImportDialog::facePotential(int faceId, double& V) const {
    if (faceV_.contains(faceId)) { V = faceV_[faceId]; return true; }
    auto b = faceToBody_.find(faceId);
    if (b != faceToBody_.end() && bodyV_.contains(*b)) { V = bodyV_[*b]; return true; }
    return false;
}

bool GeometryImportDialog::edgePotential(int edgeId, double& V) const {
    if (edgeV_.contains(edgeId)) { V = edgeV_[edgeId]; return true; }
    auto it = edgeIndex_.find(edgeId);
    if (it == edgeIndex_.end()) return false;
    int b = importedMesh_.edges[*it].bodyId;
    if (bodyV_.contains(b)) { V = bodyV_[b]; return true; }
    return false;
}

std::map<int, double> GeometryImportDialog::getBodyVoltages(QStringList* warnings) const {
    std::map<int, double> out;
    std::map<int, std::map<double, int>> votes;   // body -> V -> count
    for (auto it = faceV_.cbegin(); it != faceV_.cend(); ++it)
        if (faceToBody_.contains(it.key())) votes[faceToBody_[it.key()]][it.value()]++;
    for (auto it = edgeV_.cbegin(); it != edgeV_.cend(); ++it) {
        auto e = edgeIndex_.find(it.key());
        if (e != edgeIndex_.end()) votes[importedMesh_.edges[*e].bodyId][it.value()]++;
    }
    for (const auto& [body, vs] : votes) {
        if (bodyV_.contains(body)) continue;
        auto best = std::max_element(vs.begin(), vs.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
        out[body] = best->first;
        if (vs.size() > 1 && warnings)
            *warnings << QString("Body %1: its faces/edges have %2 different potentials; "
                                 "using %3 V for the whole solid.")
                             .arg(body).arg(vs.size()).arg(best->first);
    }
    for (auto it = bodyV_.cbegin(); it != bodyV_.cend(); ++it) out[it.key()] = it.value();
    return out;
}

bool GeometryImportDialog::getEmitterBox(Vec3& lo, Vec3& hi) const {
    lo = Vec3(1e30, 1e30, 1e30); hi = Vec3(-1e30, -1e30, -1e30);
    bool any = false;
    auto add = [&](const Vec3& q) {
        lo.x = std::min(lo.x, q.x); lo.y = std::min(lo.y, q.y); lo.z = std::min(lo.z, q.z);
        hi.x = std::max(hi.x, q.x); hi.y = std::max(hi.y, q.y); hi.z = std::max(hi.z, q.z);
        any = true;
    };
    for (const auto& t : importedMesh_.triangles)
        if (emitFaces_.contains(t.faceId) || emitBodies_.contains(t.bodyId))
            for (int v : t.vertices) add(importedMesh_.vertices[v]);
    for (const auto& e : importedMesh_.edges)
        if (emitEdges_.contains(e.edgeId))
            for (const auto& q : e.points) add(q);
    return any;
}

// ── Tree ──────────────────────────────────────────────────────────────

void GeometryImportDialog::rebuildTree() {
    ignoreTreeSelection_ = true;
    faceTree_->clear();
    if (!importedMesh_.empty()) {
        const Pick m = pickMode();
        QMap<int, int> count;
        QString header;
        if (m == Pick::Body) {
            header = "Body";
            for (const auto& t : importedMesh_.triangles) count[t.bodyId]++;
        } else if (m == Pick::Face) {
            header = "Face";
            for (const auto& t : importedMesh_.triangles) count[t.faceId]++;
        } else {
            header = "Edge";
            for (const auto& e : importedMesh_.edges) count[e.edgeId] = static_cast<int>(e.points.size());
        }
        faceTree_->setHeaderLabels({header, "Assignment"});
        for (auto it = count.cbegin(); it != count.cend(); ++it) {
            auto item = new QTreeWidgetItem(faceTree_);
            const int id = it.key();
            if (m == Pick::Body)
                item->setText(0, QString("Body %1 (%2 faces)").arg(id).arg(bodyToFaces_.value(id).size()));
            else if (m == Pick::Face)
                item->setText(0, QString("Face %1 (body %2)").arg(id).arg(faceToBody_.value(id)));
            else
                item->setText(0, QString("Edge %1 (body %2)").arg(id)
                                     .arg(importedMesh_.edges[edgeIndex_[id]].bodyId));
            item->setData(0, Qt::UserRole, id);
            item->setText(1, assignmentText(m, id));
        }
        faceTree_->resizeColumnToContents(0);
    }
    ignoreTreeSelection_ = false;
    syncTreeFromSelection();
}

void GeometryImportDialog::refreshTreeLabels() {
    const Pick m = pickMode();
    for (int i = 0; i < faceTree_->topLevelItemCount(); i++) {
        auto item = faceTree_->topLevelItem(i);
        item->setText(1, assignmentText(m, item->data(0, Qt::UserRole).toInt()));
    }
}

void GeometryImportDialog::syncTreeFromSelection() {
    ignoreTreeSelection_ = true;
    QTreeWidgetItem* first = nullptr;
    for (int i = 0; i < faceTree_->topLevelItemCount(); i++) {
        auto item = faceTree_->topLevelItem(i);
        bool sel = selected_.contains(item->data(0, Qt::UserRole).toInt());
        item->setSelected(sel);
        if (sel && !first) first = item;
    }
    if (first) faceTree_->scrollToItem(first);
    ignoreTreeSelection_ = false;

    static const char* names[] = {"body", "face", "edge"};
    const char* n = names[static_cast<int>(pickMode())];
    lblSelection_->setText(selected_.isEmpty() ? QString("Nothing selected")
                         : QString("%1 %2%3 selected").arg(selected_.size()).arg(n)
                               .arg(selected_.size() == 1 ? "" : "s"));
    refreshColors();
}

void GeometryImportDialog::onTreeSelectionChanged() {
    if (ignoreTreeSelection_) return;
    selected_.clear();
    for (auto* item : faceTree_->selectedItems())
        selected_.insert(item->data(0, Qt::UserRole).toInt());
    syncTreeFromSelection();
}

void GeometryImportDialog::onSelectionModeChanged() {
    selected_.clear();
    rebuildTree();
}

void GeometryImportDialog::selectFromPick(int id, bool additive) {
    if (!additive) selected_.clear();
    if (id >= 0) {
        if (additive && selected_.contains(id)) selected_.remove(id);
        else selected_.insert(id);
    }
    syncTreeFromSelection();
}

// ── Assignment actions ────────────────────────────────────────────────

void GeometryImportDialog::onAssignVoltage() {
    if (selected_.isEmpty()) {
        QMessageBox::information(this, "No Selection",
            "Select a body, face or edge first (click it in the 3D view or in the list).");
        return;
    }
    const Pick m = pickMode();
    auto& vm = voltageMap(m);
    double defV = spinVoltage_->value();
    if (selected_.size() == 1 && vm.contains(*selected_.begin())) defV = vm[*selected_.begin()];

    bool ok = false;
    double V = QInputDialog::getDouble(this, "Set Potential",
        QString("Potential for %1 selected item(s) [V]:").arg(selected_.size()),
        defV, -50000, 50000, 1, &ok);
    if (!ok) return;
    for (int id : selected_) vm[id] = V;
    refreshTreeLabels();
    refreshColors();
}

void GeometryImportDialog::onSetEmitter() {
    if (selected_.isEmpty()) {
        QMessageBox::information(this, "No Selection",
            "Select the emitting body, face or edge first (click it in the 3D view).");
        return;
    }
    auto& em = emitterSet(pickMode());
    for (int id : selected_) em.insert(id);
    refreshTreeLabels();
    refreshColors();
}

void GeometryImportDialog::onClearAssignment() {
    const Pick m = pickMode();
    for (int id : selected_) { voltageMap(m).remove(id); emitterSet(m).remove(id); }
    refreshTreeLabels();
    refreshColors();
}

// ── Cut plane ─────────────────────────────────────────────────────────

void GeometryImportDialog::onCutPlaneToggled(bool enabled) {
    comboCutAxis_->setEnabled(enabled);
    applyClipToMapper();
}

void GeometryImportDialog::onCutPlaneAxisChanged(int /*index*/) {
    applyClipToMapper();
}

void GeometryImportDialog::updateClipPlane() {
#ifdef USE_VTK
    if (importedMesh_.empty()) return;
    Vec3 minPt, maxPt;
    importedMesh_.getBoundingBox(minPt, maxPt);
    const double cx = (minPt.x + maxPt.x) * 0.5;
    const double cy = (minPt.y + maxPt.y) * 0.5;
    const double cz = (minPt.z + maxPt.z) * 0.5;
    switch (comboCutAxis_->currentIndex()) {
        case 0: clipPlane_->SetOrigin(0, cy, 0); clipPlane_->SetNormal(0, -1, 0); break;
        case 1: clipPlane_->SetOrigin(0, 0, cz); clipPlane_->SetNormal(0, 0, -1); break;
        case 2: clipPlane_->SetOrigin(cx, 0, 0); clipPlane_->SetNormal(-1, 0, 0); break;
    }
#endif
}

// ── 3D preview ────────────────────────────────────────────────────────

#ifdef USE_VTK
void GeometryImportDialog::applyClipToMapper() {
    if (!previewPolyData_) return;
    const bool clip = chkCutPlane_->isChecked();
    if (clip) updateClipPlane();

    auto makeMapper = [&](vtkPolyData* pd) {
        auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
        if (clip) {
            auto clipper = vtkSmartPointer<vtkClipPolyData>::New();
            clipper->SetInputData(pd);
            clipper->SetClipFunction(clipPlane_);
            clipper->Update();
            mapper->SetInputConnection(clipper->GetOutputPort());
        } else {
            mapper->SetInputData(pd);
        }
        mapper->SetScalarModeToUseCellData();
        mapper->SelectColorArray("Colors");
        return mapper;
    };

    meshActor_->SetMapper(makeMapper(previewPolyData_));
    meshActor_->GetProperty()->SetEdgeVisibility(false);
    meshActor_->GetProperty()->SetAmbient(0.3);
    meshActor_->GetProperty()->SetDiffuse(0.7);
    meshActor_->GetProperty()->SetSpecular(0.2);

    if (edgePolyData_) {
        edgeActor_->SetMapper(makeMapper(edgePolyData_));
        const bool edgeMode = pickMode() == Pick::Edge;
        edgeActor_->GetProperty()->SetLineWidth(edgeMode ? 3.5f : 1.2f);
        edgeActor_->GetProperty()->SetLighting(false);
        // Keep edges visible on top of the faces they bound
        edgeActor_->GetMapper()->SetResolveCoincidentTopologyToPolygonOffset();
    }
    previewWidget_->renderWindow()->Render();
}
#endif

void GeometryImportDialog::buildPreviewMesh() {
#ifdef USE_VTK
    if (importedMesh_.empty()) return;

    auto points = vtkSmartPointer<vtkPoints>::New();
    for (const auto& v : importedMesh_.vertices) points->InsertNextPoint(v.x, v.y, v.z);

    auto cells = vtkSmartPointer<vtkCellArray>::New();
    auto faceIds = vtkSmartPointer<vtkIntArray>::New();
    faceIds->SetName("CadFaceId");
    auto bodyIds = vtkSmartPointer<vtkIntArray>::New();
    bodyIds->SetName("CadBodyId");
    for (const auto& tri : importedMesh_.triangles) {
        vtkIdType ids[3] = {tri.vertices[0], tri.vertices[1], tri.vertices[2]};
        cells->InsertNextCell(3, ids);
        faceIds->InsertNextValue(tri.faceId);
        bodyIds->InsertNextValue(tri.bodyId);
    }
    previewPolyData_ = vtkSmartPointer<vtkPolyData>::New();
    previewPolyData_->SetPoints(points);
    previewPolyData_->SetPolys(cells);
    previewPolyData_->GetCellData()->AddArray(faceIds);
    previewPolyData_->GetCellData()->AddArray(bodyIds);

    // Edges: one polyline cell per CAD edge
    auto epts = vtkSmartPointer<vtkPoints>::New();
    auto lines = vtkSmartPointer<vtkCellArray>::New();
    auto edgeIds = vtkSmartPointer<vtkIntArray>::New();
    edgeIds->SetName("CadEdgeId");
    for (const auto& e : importedMesh_.edges) {
        lines->InsertNextCell(static_cast<int>(e.points.size()));
        for (const auto& q : e.points) lines->InsertCellPoint(epts->InsertNextPoint(q.x, q.y, q.z));
        edgeIds->InsertNextValue(e.edgeId);
    }
    edgePolyData_ = vtkSmartPointer<vtkPolyData>::New();
    edgePolyData_->SetPoints(epts);
    edgePolyData_->SetLines(lines);
    edgePolyData_->GetCellData()->AddArray(edgeIds);

    refreshColors();
    previewRenderer_->ResetCamera();
    previewWidget_->renderWindow()->Render();
#endif
}

void GeometryImportDialog::refreshColors() {
#ifdef USE_VTK
    if (!previewPolyData_) return;
    const Pick m = pickMode();
    const bool hasSel = !selected_.isEmpty();
    const unsigned char selC[3] = {255, 230, 60};      // selection: yellow
    const unsigned char emitC[3] = {176, 92, 230};     // emitter: purple
    auto potC = [](double V, unsigned char c[3]) {     // potential: warm / cool
        if (V > 0)      { c[0] = 255; c[1] = 140; c[2] = 40; }
        else if (V < 0) { c[0] = 60;  c[1] = 140; c[2] = 255; }
        else            { c[0] = 150; c[1] = 150; c[2] = 160; }
    };

    auto colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
    colors->SetNumberOfComponents(3);
    colors->SetName("Colors");
    for (const auto& t : importedMesh_.triangles) {
        unsigned char c[3];
        double V;
        const bool sel = hasSel && ((m == Pick::Body && selected_.contains(t.bodyId)) ||
                                    (m == Pick::Face && selected_.contains(t.faceId)));
        if (sel) { c[0] = selC[0]; c[1] = selC[1]; c[2] = selC[2]; }
        else if (emitFaces_.contains(t.faceId) || emitBodies_.contains(t.bodyId))
            { c[0] = emitC[0]; c[1] = emitC[1]; c[2] = emitC[2]; }
        else if (facePotential(t.faceId, V)) potC(V, c);
        else {
            hsvColor(m == Pick::Body ? t.bodyId : t.faceId, c);
            // Unassigned geometry: muted, so assignments stand out
            for (int k = 0; k < 3; k++) c[k] = static_cast<unsigned char>(c[k] * 0.6 + 40);
        }
        if (hasSel && !sel && m != Pick::Edge)
            for (int k = 0; k < 3; k++) c[k] = static_cast<unsigned char>(c[k] * 0.55);
        colors->InsertNextTypedTuple(c);
    }
    previewPolyData_->GetCellData()->SetScalars(colors);
    previewPolyData_->Modified();

    if (edgePolyData_) {
        auto ec = vtkSmartPointer<vtkUnsignedCharArray>::New();
        ec->SetNumberOfComponents(3);
        ec->SetName("Colors");
        for (const auto& e : importedMesh_.edges) {
            unsigned char c[3] = {25, 25, 30};
            double V;
            if (m == Pick::Edge && selected_.contains(e.edgeId)) { c[0] = selC[0]; c[1] = selC[1]; c[2] = selC[2]; }
            else if (emitEdges_.contains(e.edgeId)) { c[0] = emitC[0]; c[1] = emitC[1]; c[2] = emitC[2]; }
            else if (edgeV_.contains(e.edgeId)) potC(edgeV_[e.edgeId], c);
            else if (m == Pick::Edge && edgePotential(e.edgeId, V)) potC(V, c);
            else if (m == Pick::Edge) { c[0] = 225; c[1] = 225; c[2] = 230; }
            ec->InsertNextTypedTuple(c);
        }
        edgePolyData_->GetCellData()->SetScalars(ec);
        edgePolyData_->Modified();
    }
    applyClipToMapper();
#endif
}

// ── Picking ───────────────────────────────────────────────────────────

#ifdef USE_VTK
void GeometryImportDialog::setupPickerCallback() {
    auto* interactor = previewWidget_->renderWindow()->GetInteractor();
    if (!interactor) return;

    // Select on click (press and release at the same spot); a drag rotates
    // the camera as usual and leaves the selection alone.
    auto press = vtkSmartPointer<vtkCallbackCommand>::New();
    press->SetClientData(this);
    press->SetCallback([](vtkObject* caller, unsigned long, void* data, void*) {
        auto* self = static_cast<GeometryImportDialog*>(data);
        auto* iren = static_cast<vtkRenderWindowInteractor*>(caller);
        self->pressPos_[0] = iren->GetEventPosition()[0];
        self->pressPos_[1] = iren->GetEventPosition()[1];
    });
    auto release = vtkSmartPointer<vtkCallbackCommand>::New();
    release->SetClientData(this);
    release->SetCallback([](vtkObject* caller, unsigned long, void* data, void*) {
        auto* self = static_cast<GeometryImportDialog*>(data);
        auto* iren = static_cast<vtkRenderWindowInteractor*>(caller);
        const int* p = iren->GetEventPosition();
        if (std::abs(p[0] - self->pressPos_[0]) > 3 || std::abs(p[1] - self->pressPos_[1]) > 3)
            return;
        self->onClick(p[0], p[1], iren->GetControlKey() || iren->GetShiftKey());
    });
    // Priority > 0 so we see the press before the camera style grabs it
    interactor->AddObserver(vtkCommand::LeftButtonPressEvent, press, 1.0f);
    interactor->AddObserver(vtkCommand::LeftButtonReleaseEvent, release, 1.0f);
}

void GeometryImportDialog::onClick(int x, int y, bool additive) {
    if (!previewPolyData_) return;
    const Pick m = pickMode();
    cellPicker_->InitializePickList();
    cellPicker_->PickFromListOn();
    if (m == Pick::Edge) {
        if (!edgeActor_->GetMapper()) return;
        cellPicker_->AddPickList(edgeActor_);
        cellPicker_->SetTolerance(0.008);
    } else {
        cellPicker_->AddPickList(meshActor_);
        cellPicker_->SetTolerance(0.0005);
    }

    int id = -1;
    if (cellPicker_->Pick(x, y, 0, previewRenderer_) && cellPicker_->GetCellId() >= 0) {
        // Read the id from the picked dataset (the clipped output when the
        // cut plane is on, whose cell numbering differs from the input)
        const char* arr = m == Pick::Edge ? "CadEdgeId" : m == Pick::Face ? "CadFaceId" : "CadBodyId";
        vtkDataSet* ds = cellPicker_->GetDataSet();
        vtkDataArray* a = ds ? ds->GetCellData()->GetArray(arr) : nullptr;
        if (a && cellPicker_->GetCellId() < a->GetNumberOfTuples())
            id = static_cast<int>(a->GetTuple1(cellPicker_->GetCellId()));
    }
    if (id < 0 && additive) return;      // Ctrl-click on empty space: keep selection
    selectFromPick(id, additive);
}
#endif

} // namespace BEMCS
