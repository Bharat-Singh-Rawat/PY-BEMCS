#include "gui/ControlPanel.h"
#include <cmath>
#include <QScrollArea>
#include <QHBoxLayout>
#include <QButtonGroup>
#include <QFrame>
#include <QRegularExpression>
#include <QStyle>

namespace BEMCS {

ControlPanel::ControlPanel(QWidget* parent) : QWidget(parent) {
    setupUI();
}

QHBoxLayout* ControlPanel::createSpinRow(const QString& label,
                                          QDoubleSpinBox*& spin,
                                          double min, double max, double val,
                                          double step, int decimals) {
    auto row = new QHBoxLayout();
    auto lbl = new QLabel(label);
    lbl->setFixedWidth(140);
    spin = new QDoubleSpinBox();
    spin->setRange(min, max);
    spin->setValue(val);
    spin->setSingleStep(step);
    spin->setDecimals(decimals);
    row->addWidget(lbl);
    row->addWidget(spin);
    return row;
}

void ControlPanel::addGridUI(double v, double t, double gap, double r,
                              double cham) {
    int idx = static_cast<int>(gridWidgets_.size()) + 1;
    GridWidget gw;
    gw.group = new QGroupBox(QString("Grid %1").arg(idx));
    auto lay = new QVBoxLayout();

    QHBoxLayout* row;
    row = createSpinRow("DC Voltage (V):", gw.voltage, -5000, 15000, v, 100, 0);
    lay->addLayout(row);
    row = createSpinRow("Thickness (mm):", gw.thickness, 0.1, 10, t, 0.1, 1);
    lay->addLayout(row);
    row = createSpinRow("Gap to Next (mm):", gw.gap, 0.1, 10, gap, 0.1, 1);
    lay->addLayout(row);
    row = createSpinRow("Hole Radius (mm):", gw.radius, 0.1, 10, r, 0.1, 1);
    lay->addLayout(row);
    row = createSpinRow("Chamfer (deg):", gw.chamfer, 0, 45, cham, 1, 0);
    lay->addLayout(row);

    gw.group->setLayout(lay);
    gridsLayout_->insertWidget(gridsLayout_->count() - 1, gw.group);
    gridWidgets_.push_back(gw);

    // Update RF grid combo
    comboRFGrid_->clear();
    for (size_t i = 0; i < gridWidgets_.size(); i++) {
        comboRFGrid_->addItem(QString("Grid %1").arg(i + 1));
    }
}

void ControlPanel::removeGridUI() {
    if (gridWidgets_.size() > 1) {
        auto gw = gridWidgets_.back();
        gw.group->deleteLater();
        gridWidgets_.pop_back();

        comboRFGrid_->clear();
        for (size_t i = 0; i < gridWidgets_.size(); i++) {
            comboRFGrid_->addItem(QString("Grid %1").arg(i + 1));
        }
    }
}

void ControlPanel::setupUI() {
    auto scrollArea = new QScrollArea();
    scrollArea->setWidgetResizable(true);
    scrollArea->setFixedWidth(372);
    scrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    auto panel = new QWidget();
    auto mainLay = new QVBoxLayout(panel);

    // ── 1. MULTI-GRID OPTICS ───────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>1. MULTI-GRID OPTICS</b>"));
    gridsLayout_ = new QVBoxLayout();

    auto btnRow = new QHBoxLayout();
    auto btnAdd = new QPushButton("+ Add Grid");
    auto btnRem = new QPushButton("- Remove Grid");
    connect(btnAdd, &QPushButton::clicked, [this]() {
        addGridUI(0, 1.0, 1.0, 1.0, 0);
    });
    connect(btnRem, &QPushButton::clicked, [this]() { removeGridUI(); });
    btnRow->addWidget(btnAdd);
    btnRow->addWidget(btnRem);
    gridsLayout_->addLayout(btnRow);

    mainLay->addLayout(gridsLayout_);

    // Initialize RF combo before adding grids
    comboRFGrid_ = new QComboBox();
    addGridUI(1650, 1.0, 1.0, 1.0, 0);
    addGridUI(-350, 1.0, 1.0, 0.6, 0);

    mainLay->addSpacing(10);

    // ── 2. RF CO-EXTRACTION ────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>2. RF CO-EXTRACTION</b>"));
    chkRF_ = new QCheckBox("Enable RF Modulated Potential");
    mainLay->addWidget(chkRF_);

    auto rfRow = new QHBoxLayout();
    rfRow->addWidget(new QLabel("Apply RF to:"));
    rfRow->addWidget(comboRFGrid_);
    mainLay->addLayout(rfRow);

    QHBoxLayout* row;
    row = createSpinRow("Frequency (MHz):", spinRFFreq_, 0.1, 100, 13.56, 0.1, 2);
    mainLay->addLayout(row);
    row = createSpinRow("Amplitude (V):", spinRFAmp_, 0, 5000, 500, 50, 0);
    mainLay->addLayout(row);

    mainLay->addSpacing(10);

    // ── 3. PLASMA & SPUTTERING ─────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>3. PLASMA & SPUTTERING</b>"));
    row = createSpinRow("Plasma Dens (m-3):", spinPlasmaDens_, 1e15, 1e19, 1e17, 1e16, 0);
    mainLay->addLayout(row);
    row = createSpinRow("Upstream Te (eV):", spinTeUp_, 0.1, 20, 3.0, 0.5, 1);
    mainLay->addLayout(row);
    row = createSpinRow("Ion Temp (eV):", spinTi_, 0.1, 10, 2.0, 0.5, 1);
    mainLay->addLayout(row);
    row = createSpinRow("Neutral Temp (K):", spinTn_, 100, 2000, 300, 100, 0);
    mainLay->addLayout(row);
    row = createSpinRow("Neutral Dens (m-3):", spinNeutralDens_, 1e18, 1e22, 1e20, 1e19, 0);
    mainLay->addLayout(row);
    row = createSpinRow("Accel. Factor:", spinAccel_, 1, 1e16, 1, 1e12, 0);
    spinAccel_->setToolTip("Time acceleration for grid erosion and heating.\n"
                           "Each PIC step advances sputter damage and grid temperature\n"
                           "by dt x this factor. At 1 a step is ~1 ns of real time, so\n"
                           "damage stays ~1e-13 of a cell and the grids warm by microkelvin;\n"
                           "the Sputtering / Temperature maps then show the pattern but\n"
                           "not visible wear. Try 1e9 (1 s per step) to 1e12 for erosion\n"
                           "you can watch. It does not change the ion optics.");
    mainLay->addLayout(row);
    row = createSpinRow("Cell Fail Thresh:", spinThresh_, 0.01, 10, 1.0, 0.1, 2);
    spinThresh_->setToolTip("A cell is removed once this fraction of its atoms\n"
                            "has been sputtered away (1.0 = whole voxel).");
    mainLay->addLayout(row);

    // Surface physics models (core/Materials.h, SputteringModel, SecondaryEmission)
    auto comboRow = [&](const QString& label, QComboBox*& combo, const QStringList& items,
                        const QString& tip) {
        auto r = new QHBoxLayout();
        r->addWidget(new QLabel(label));
        combo = new QComboBox();
        combo->addItems(items);
        combo->setToolTip(tip);
        r->addWidget(combo, 1);
        mainLay->addLayout(r);
    };
    comboRow("Grid Material:", comboMaterial_, {"Molybdenum", "Graphite", "Titanium"},
             "Sets the sputter constants, atom density, electron emission\n"
             "and thermal properties of the grids.");
    comboRow("Sputter Yield:", comboSputterYield_,
             {"Eckstein (Xe fit, Yim 2017)", "Yamamura-Tawara 1996", "Legacy fit"},
             "Energy dependence at normal incidence.\n"
             "Eckstein: fitted to measured Xe data down to ~15 eV (recommended).\n"
             "Yamamura-Tawara: analytic; threshold 47 eV for Xe-Mo.\n"
             "Legacy: 1.05e-4 (E - 30)^1.5, the original Xe-Mo fit.");
    comboRow("Sputter Angle:", comboSputterAngle_,
             {"Wei (Xe fit, Yim 2017)", "Yamamura (Xe-Mo, 30 keV fit)", "None (normal)"},
             "Incidence-angle dependence; the angle is taken from the\n"
             "local surface normal at each impact.");
    comboRow("Secondary e-:", comboSEE_, {"Analytic", "Constant (0.02)"},
             "Analytic: measured/Baragiola ion-induced yield, Vaughan\n"
             "electron-induced yield, Chung-Everhart energies.\n"
             "Constant: 2% per ion impact, 2 eV electrons (original).");

    mainLay->addSpacing(10);

    // ── 4. DOMAIN SETTINGS ─────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>4. 3D DOMAIN</b>"));
    row = createSpinRow("Lx transv. (mm):", spinLx_, 0.1, 200, 3, 0.5, 1);
    mainLay->addLayout(row);
    row = createSpinRow("Ly transv. (mm):", spinLy_, 0.1, 100, 3, 0.5, 1);
    mainLay->addLayout(row);
    row = createSpinRow("Lz beam (mm):", spinLz_, 0.1, 200, 10, 0.5, 1);
    mainLay->addLayout(row);
    row = createSpinRow("Cell Size (mm):", spinDx_, 0.001, 1.0, 0.05, 0.001, 4);
    mainLay->addLayout(row);

    // dt and batch controls
    row = createSpinRow("Timestep dt (ns):", spinDt_, 0.1, 100.0, 1.0, 0.5, 1);
    spinDt_->setToolTip("Simulation timestep. Keep below ~1 ns for stability at 1650 V / 0.05 mm cells.\n"
                        "Increase to see extraction in fewer steps (may reduce accuracy).");
    mainLay->addLayout(row);

    auto batchRow = new QHBoxLayout();
    auto lblBatch = new QLabel("Steps/Frame:"); lblBatch->setFixedWidth(140);
    spinBatchSteps_ = new QSpinBox();
    spinBatchSteps_->setRange(1, 500);
    spinBatchSteps_->setValue(10);
    spinBatchSteps_->setToolTip("Physics steps computed per render frame.\n"
                                "Increase to advance simulation faster visually.");
    batchRow->addWidget(lblBatch);
    batchRow->addWidget(spinBatchSteps_);
    mainLay->addLayout(batchRow);

    // Dimensional scaling for Debye length resolution
    auto scaleRow = new QHBoxLayout();
    auto lblScale = new QLabel("Dim. Scaling:"); lblScale->setFixedWidth(140);
    comboDimScale_ = new QComboBox();
    comboDimScale_->addItems({"1x (Physical)", "10x (Resolve Debye)", "100x (Fine Debye)"});
    comboDimScale_->setToolTip(
        "Self-similar PIC scaling (shrink the problem by s).\n"
        "Lengths, voltages and temperatures / s; plasma and neutral\n"
        "densities * s; timestep / sqrt(s). E-field, perveance, Debye\n"
        "length / feature size and CEX collisionality are preserved.\n"
        "Sputter, SEE and CEX cross-sections use the physical energy.");
    scaleRow->addWidget(lblScale);
    scaleRow->addWidget(comboDimScale_);
    mainLay->addLayout(scaleRow);

    mainLay->addSpacing(10);

    // ── 5. NEUTRALIZER ─────────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>5. NEUTRALIZER</b>"));
    auto neutRow0 = new QHBoxLayout();
    auto lblNM = new QLabel("Mode:"); lblNM->setFixedWidth(140);
    comboNeutMode_ = new QComboBox();
    comboNeutMode_->addItems({"Off (plume fluid)", "Match beam current", "Fixed rate"});
    comboNeutMode_->setToolTip(
        "Off: downstream electrons are a Boltzmann fluid (not drawn as particles).\n"
        "Match beam current: particle electrons are emitted at the beam-ion current\n"
        "  leaving the domain, so the plume is neutralised self-consistently.\n"
        "Fixed rate: a fixed number of macro-electrons per step.\n"
        "With a particle neutralizer the downstream boundary floats and the plume\n"
        "fluid is off. Changes take effect at Build Domain.");
    neutRow0->addWidget(lblNM);
    neutRow0->addWidget(comboNeutMode_);
    mainLay->addLayout(neutRow0);

    auto neutRow1 = new QHBoxLayout();
    auto lblNR = new QLabel("Inject Rate:"); lblNR->setFixedWidth(140);
    spinNeutRate_ = new QSpinBox();
    spinNeutRate_->setRange(1, 1000);
    spinNeutRate_->setValue(30);
    spinNeutRate_->setToolTip("Macro-electrons injected per step (Fixed rate mode).");
    spinNeutRate_->setEnabled(false);
    neutRow1->addWidget(lblNR);
    neutRow1->addWidget(spinNeutRate_);
    mainLay->addLayout(neutRow1);
    connect(comboNeutMode_, &QComboBox::currentIndexChanged, this,
            [this](int i) { spinNeutRate_->setEnabled(i == 2); });

    row = createSpinRow("Electron Temp (eV):", spinNeutTemp_, 0.1, 50, 2.0, 0.5, 1);
    mainLay->addLayout(row);

    row = createSpinRow("Z position (mm):", spinNeutZ_, 0.0, 200, 0.0, 0.5, 2);
    spinNeutZ_->setSpecialValueText("Auto");
    spinNeutZ_->setToolTip("Where neutralizer electrons are emitted.\n"
                           "Auto = along the beam, at the beam ions downstream of the\n"
                           "grids (the simulated electrons are ~2400x heavier than\n"
                           "real ones, too slow to spread from one plane).\n"
                           "A value > 0 emits on that plane; values outside the\n"
                           "downstream region are clamped (see the log after Build).");
    mainLay->addLayout(row);

    row = createSpinRow("Radius (mm):", spinNeutR_, 0.0, 100, 0.0, 0.1, 2);
    spinNeutR_->setSpecialValueText("Auto");
    spinNeutR_->setToolTip("With an explicit Z position: emission radius about the\n"
                           "beam axis. Auto = at the beam ions' transverse positions\n"
                           "on that plane; a value > 0 emits uniformly over that disc\n"
                           "(clamped to the domain half-width).");
    mainLay->addLayout(row);

    mainLay->addSpacing(10);

    // ── 6. SIMULATION MODE ─────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>6. SIMULATION MODE</b>"));
    comboSimMode_ = new QComboBox();
    comboSimMode_->addItems({"Both (Thermal + Erosion)", "Thermal Only", "Erosion Only"});
    mainLay->addWidget(comboSimMode_);

    mainLay->addSpacing(15);

    // ── CONTROL BUTTONS ────────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>RUN</b>"));
    auto runRow = new QHBoxLayout();
    auto btnBuild = new QPushButton("Build Domain");
    btnBuild->setToolTip("Build the 3D grid and solve the initial field");
    connect(btnBuild, &QPushButton::clicked, this, &ControlPanel::buildDomainRequested);
    runRow->addWidget(btnBuild);

    btnStartStop_ = new QPushButton("Start");
    btnStartStop_->setObjectName("primary");
    btnStartStop_->setToolTip("Start or pause the simulation");
    connect(btnStartStop_, &QPushButton::clicked, [this]() {
        setRunning(!isRunning_);
        emit startStopToggled(isRunning_);
    });
    runRow->addWidget(btnStartStop_);
    mainLay->addLayout(runRow);

    auto btnImport = new QPushButton("Import STEP Geometry…");
    connect(btnImport, &QPushButton::clicked, this, &ControlPanel::importGeometryRequested);
    mainLay->addWidget(btnImport);

    auto btnMesh = new QPushButton("Meshing Options…");
    connect(btnMesh, &QPushButton::clicked, this, &ControlPanel::meshSettingsRequested);
    mainLay->addWidget(btnMesh);

    auto utilRow = new QHBoxLayout();
    auto btnReset = new QPushButton("Reset");
    connect(btnReset, &QPushButton::clicked, this, &ControlPanel::resetRequested);
    auto btnExport = new QPushButton("Export Data");
    connect(btnExport, &QPushButton::clicked, this, &ControlPanel::exportDataRequested);
    utilRow->addWidget(btnReset);
    utilRow->addWidget(btnExport);
    mainLay->addLayout(utilRow);

    mainLay->addSpacing(10);

    // ── VIEW CONTROLS ──────────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>VIEW CONTROLS</b>"));

    // Segmented control: Front (XY) / Side (XZ) / 3D (iso)
    auto viewRow = new QHBoxLayout();
    viewRow->setSpacing(2);
    auto btnXY = new QPushButton("Front");
    auto btnXZ = new QPushButton("Side");
    auto btnIso = new QPushButton("3D");
    auto viewGroup = new QButtonGroup(this);
    for (auto* b : {btnXY, btnXZ, btnIso}) {
        b->setObjectName("segment");
        b->setCheckable(true);
        viewGroup->addButton(b);
    }
    btnIso->setChecked(true);
    connect(btnXY, &QPushButton::clicked, this, &ControlPanel::viewXYRequested);
    connect(btnXZ, &QPushButton::clicked, this, &ControlPanel::viewXZRequested);
    connect(btnIso, &QPushButton::clicked, this, &ControlPanel::viewIsoRequested);
    viewRow->addWidget(btnXY);
    viewRow->addWidget(btnXZ);
    viewRow->addWidget(btnIso);
    mainLay->addLayout(viewRow);

    auto chkParticles = new QCheckBox("Show Particles");
    chkParticles->setChecked(true);
    connect(chkParticles, &QCheckBox::toggled, this, &ControlPanel::showParticlesChanged);
    mainLay->addWidget(chkParticles);

    auto chkPotential = new QCheckBox("Show Potential Field");
    chkPotential->setChecked(true);
    connect(chkPotential, &QCheckBox::toggled, this, &ControlPanel::showPotentialChanged);
    mainLay->addWidget(chkPotential);

    auto chkTemp = new QCheckBox("Show Temperature");
    connect(chkTemp, &QCheckBox::toggled, this, &ControlPanel::showTemperatureChanged);
    mainLay->addWidget(chkTemp);

    auto chkDamage = new QCheckBox("Show Damage Map");
    connect(chkDamage, &QCheckBox::toggled, this, &ControlPanel::showDamageChanged);
    mainLay->addWidget(chkDamage);

    auto sliceRow = new QHBoxLayout();
    sliceRow->addWidget(new QLabel("Slice:"));
    auto comboSlice = new QComboBox();
    comboSlice->addItems({"XY (Z-slice)", "XZ (Y-slice)", "YZ (X-slice)"});
    comboSlice->setCurrentIndex(1);   // along the beam axis
    connect(comboSlice, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &ControlPanel::slicePlaneChanged);
    sliceRow->addWidget(comboSlice);
    mainLay->addLayout(sliceRow);

    QDoubleSpinBox* spinSlice;
    row = createSpinRow("Slice Position:", spinSlice, 0, 1, 0.5, 0.05, 2);
    connect(spinSlice, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, &ControlPanel::slicePositionChanged);
    mainLay->addLayout(row);

    // Cut plane controls
    auto chkCut = new QCheckBox("Cut Plane (Half Section)");
    connect(chkCut, &QCheckBox::toggled, this, &ControlPanel::cutPlaneToggled);
    mainLay->addWidget(chkCut);

    auto cutAxisRow = new QHBoxLayout();
    cutAxisRow->addWidget(new QLabel("Cut Axis:"));
    auto comboCutAxis = new QComboBox();
    comboCutAxis->addItems({"X", "Y", "Z"});
    connect(comboCutAxis, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &ControlPanel::cutAxisChanged);
    cutAxisRow->addWidget(comboCutAxis);
    mainLay->addLayout(cutAxisRow);

    mainLay->addSpacing(10);

    // ── DIAGNOSTICS ────────────────────────────────────────────────────
    mainLay->addWidget(new QLabel("<b>DIAGNOSTICS</b>"));
    lblIteration_  = new QLabel("Iteration: 0");
    lblIonCount_   = new QLabel("Ions: 0");
    lblElecCount_  = new QLabel("Electrons: 0");
    lblDivergence_ = new QLabel("Beam Div: --");
    lblSaddlePot_  = new QLabel("Saddle Pot: --");
    lblMeanEnergy_ = new QLabel("Mean E: --");
    lblGridTemps_  = new QLabel("Grid Temps: --");

    mainLay->addWidget(lblIteration_);
    mainLay->addWidget(lblIonCount_);
    mainLay->addWidget(lblElecCount_);
    mainLay->addWidget(lblDivergence_);
    mainLay->addWidget(lblSaddlePot_);
    mainLay->addWidget(lblMeanEnergy_);
    mainLay->addWidget(lblGridTemps_);

    mainLay->addStretch();

    groupIntoCards(mainLay);
    mainLay->setContentsMargins(12, 4, 12, 12);
    mainLay->setSpacing(4);

    scrollArea->setWidget(panel);

    auto outerLay = new QVBoxLayout(this);
    outerLay->setContentsMargins(0, 0, 0, 0);
    outerLay->addWidget(scrollArea);
}

// Re-flow the flat column of widgets into macOS-style cards: every
// "<b>N. TITLE</b>" header label becomes a small grey title, and the widgets
// and rows that follow it (up to the next header) move into a white rounded
// QFrame#card. Spacer items between sections are dropped.
void ControlPanel::groupIntoCards(QVBoxLayout* lay) {
    std::vector<QLayoutItem*> items;
    while (lay->count() > 0) items.push_back(lay->takeAt(0));

    auto prettyTitle = [](QString t) {
        t.remove(QRegularExpression("<[^>]*>"));
        t.remove(QRegularExpression("^\\s*\\d+\\.\\s*"));
        QStringList words = t.toLower().split(' ', Qt::SkipEmptyParts);
        for (auto& w : words) {
            if (w == "&" || w == "rf" || w == "3d") { w = w.toUpper(); continue; }
            w[0] = w[0].toUpper();
            int dash = w.indexOf('-');
            if (dash >= 0 && dash + 1 < w.size()) w[dash + 1] = w[dash + 1].toUpper();
        }
        return words.join(' ');
    };

    QVBoxLayout* cardLay = nullptr;
    for (QLayoutItem* it : items) {
        auto* lbl = it->widget() ? qobject_cast<QLabel*>(it->widget()) : nullptr;
        if (lbl && lbl->text().startsWith("<b>")) {
            lbl->setText(prettyTitle(lbl->text()));
            lbl->setObjectName("cardTitle");
            lay->addWidget(lbl);
            delete it;
            auto* card = new QFrame();
            card->setObjectName("card");
            cardLay = new QVBoxLayout(card);
            cardLay->setContentsMargins(12, 10, 12, 10);
            cardLay->setSpacing(6);
            lay->addWidget(card);
            continue;
        }
        if (it->spacerItem() && it->spacerItem()->expandingDirections() == 0) {
            delete it;               // fixed spacing between old sections
            continue;
        }
        // addItem() would not reparent widgets into the card; addWidget()
        // and addLayout() do.
        QLayout* target = (cardLay && !it->spacerItem()) ? static_cast<QLayout*>(cardLay) : lay;
        auto* box = static_cast<QBoxLayout*>(target);
        if (QWidget* w = it->widget()) {
            box->addWidget(w);
            delete it;
        } else if (QLayout* l = it->layout()) {
            l->setParent(nullptr);
            box->addLayout(l);
        } else {
            target->addItem(it);
        }
    }
}

SimParams ControlPanel::getParams() const {
    SimParams p;

    // Grid optics
    for (const auto& gw : gridWidgets_) {
        GridOptic g;
        g.voltage_V     = gw.voltage->value();
        g.thickness_mm  = gw.thickness->value();
        g.gap_mm        = gw.gap->value();
        g.hole_radius_mm = gw.radius->value();
        g.chamfer_deg   = gw.chamfer->value();
        p.grids.push_back(g);
    }

    // Plasma
    p.plasmaDensity   = spinPlasmaDens_->value();
    p.electronTemp_eV = spinTeUp_->value();
    p.ionTemp_eV      = spinTi_->value();
    p.neutralTemp_K   = spinTn_->value();
    p.neutralDensity  = spinNeutralDens_->value();
    p.accelFactor     = spinAccel_->value();
    p.cellFailThreshold = spinThresh_->value();

    // RF
    p.rfEnable      = chkRF_->isChecked();
    p.rfGridIndex   = comboRFGrid_->currentIndex();
    p.rfFreqMHz     = spinRFFreq_->value();
    p.rfAmplitudeV  = spinRFAmp_->value();

    // Neutralizer
    // 0 = Off, 1 = Match beam current, 2 = Fixed rate
    const int neutMode   = comboNeutMode_->currentIndex();
    p.neutRate           = (neutMode == 2) ? spinNeutRate_->value() : 0;
    p.neutCurrentBalance = (neutMode == 1);
    p.neutElectronTemp = spinNeutTemp_->value();
    // GUI 0 ("Auto") -> SimParams auto sentinel; it stays <= 0 after scaling.
    p.neutX_mm = spinNeutZ_->value() > 0.0 ? spinNeutZ_->value() : -1.0;
    p.neutR_mm = spinNeutR_->value() > 0.0 ? spinNeutR_->value() : -1.0;

    // Domain (physical values — scaling applied below)
    p.Lx = spinLx_->value();
    p.Ly = spinLy_->value();
    p.Lz = spinLz_->value();
    p.dx = spinDx_->value();
    p.dy = spinDx_->value();
    p.dz = spinDx_->value();

    // Sim mode
    p.gridMaterial = static_cast<GridMaterialId>(comboMaterial_->currentIndex());
    p.sputterYield = static_cast<SimParams::SputterYield>(comboSputterYield_->currentIndex());
    p.sputterAngular = static_cast<SimParams::SputterAngular>(comboSputterAngle_->currentIndex());
    p.seeModel = comboSEE_->currentIndex() == 0 ? SimParams::SEEModel::Analytic
                                                : SimParams::SEEModel::Constant;

    int modeIdx = comboSimMode_->currentIndex();
    p.simMode = (modeIdx == 0) ? SimParams::Both
              : (modeIdx == 1) ? SimParams::Thermal
              : SimParams::Erosion;

    p.dt = spinDt_->value() * 1e-9; // convert ns → s

    // ── Dimensional scaling for Debye-length resolution ─────────────────
    // Self-similar electrostatic PIC scaling by s: L -> L/s, V -> V/s keeps
    // E = -grad V. Poisson then needs rho -> s*rho (n -> s*n); the Debye
    // length sqrt(eps0 Te / n e^2) shrinks by s only if Te -> Te/s as well.
    // Energies scale as 1/s, so speeds as 1/sqrt(s) and times (L/v) as
    // 1/sqrt(s). Neutral density -> s*n keeps the CEX mean free path / L
    // fixed. Material models (sputter, SEE, CEX cross-section) are evaluated
    // at the physical energy E*s.
    double s = 1.0;
    if (comboDimScale_->currentIndex() == 1) s = 10.0;
    else if (comboDimScale_->currentIndex() == 2) s = 100.0;

    p.dimScaleFactor = s;

    if (s != 1.0) {
        const double invS = 1.0 / s;

        // Domain & cells
        p.Lx *= invS; p.Ly *= invS; p.Lz *= invS;
        p.dx *= invS; p.dy *= invS; p.dz *= invS;

        // Upstream-to-first-grid gap
        p.firstGridZ_mm *= invS;

        // Grid optics (lengths + voltages)
        for (auto& g : p.grids) {
            g.thickness_mm   *= invS;
            g.gap_mm         *= invS;
            g.hole_radius_mm *= invS;
            g.voltage_V      *= invS;
            // chamfer_deg is an angle — unchanged
        }

        // Other potentials
        p.plasmaOffset_V *= invS;
        p.rfAmplitudeV   *= invS;
        p.downstreamV_V  *= invS;

        // Temperatures (energies)
        p.electronTemp_eV  *= invS;
        p.ionTemp_eV       *= invS;
        p.neutralTemp_K    *= invS;
        p.neutElectronTemp *= invS;

        // Neutralizer position and radius
        p.neutX_mm *= invS;
        p.neutR_mm *= invS;

        // Densities
        p.plasmaDensity  *= s;
        p.neutralDensity *= s;

        // Time: speeds scale as 1/sqrt(s), lengths as 1/s
        p.dt /= std::sqrt(s);
        // RF: keep the number of RF periods per transit time
        p.rfFreqMHz *= std::sqrt(s);
    }

    return p;
}

void ControlPanel::setRunning(bool running) {
    isRunning_ = running;
    btnStartStop_->setText(isRunning_ ? "Pause" : "Start");
    btnStartStop_->setProperty("role", isRunning_ ? "destructive" : "");
    btnStartStop_->style()->unpolish(btnStartStop_);
    btnStartStop_->style()->polish(btnStartStop_);
}

int ControlPanel::stepsPerFrame() const {
    return spinBatchSteps_->value();
}

void ControlPanel::updateDiagnostics(int iteration, int ionCount, int electronCount,
                                      double divergence, double saddlePot,
                                      double meanEnergy,
                                      const std::vector<double>& gridTemps) {
    lblIteration_->setText(QString("Iteration: %1").arg(iteration));
    lblIonCount_->setText(QString("Ions: %1").arg(ionCount));
    lblElecCount_->setText(QString("Electrons: %1").arg(electronCount));
    lblDivergence_->setText(QString("Beam Div: %1 deg").arg(divergence, 0, 'f', 2));
    lblSaddlePot_->setText(QString("Saddle Pot: %1 V").arg(saddlePot, 0, 'f', 1));
    lblMeanEnergy_->setText(QString("Mean E: %1 eV").arg(meanEnergy, 0, 'f', 1));

    QString tempStr = "Grid Temps: ";
    for (size_t i = 0; i < gridTemps.size(); i++) {
        if (i > 0) tempStr += ", ";
        tempStr += QString("G%1=%2K").arg(i + 1).arg(gridTemps[i], 0, 'f', 0);
    }
    lblGridTemps_->setText(tempStr);
}

} // namespace BEMCS
