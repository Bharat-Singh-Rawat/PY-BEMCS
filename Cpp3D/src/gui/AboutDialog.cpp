#include "gui/AboutDialog.h"

#include <QApplication>
#include <QClipboard>
#include <QDialogButtonBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QTabWidget>
#include <QVBoxLayout>
#include <QtGlobal>

#ifdef USE_VTK
#include <vtkVersionMacros.h>
#endif
#ifdef USE_OCCT
#include <Standard_Version.hxx>
#endif

namespace BEMCS {

namespace {
const char* kRepoUrl = "https://github.com/Bharat-Singh-Rawat/PY-BEMCS";
const char* kLicenseUrl = "https://www.gnu.org/licenses/gpl-3.0.html";

const char* kBibtex =
    "@software{PY-BEMCS,\n"
    "  author       = {Bharat Singh Rawat and Nick Magrin},\n"
    "  title        = {Python Beam Extraction and Monte Carlo Simulator (PY-BEMCS)},\n"
    "  year         = {2026},\n"
    "  publisher    = {GitHub},\n"
    "  journal      = {GitHub repository},\n"
    "  howpublished = {\\url{https://github.com/Bharat-Singh-Rawat/PY-BEMCS}},\n"
    "}\n";

QLabel* richLabel(const QString& html) {
    auto* l = new QLabel(html);
    l->setTextFormat(Qt::RichText);
    l->setWordWrap(true);
    l->setOpenExternalLinks(true);
    l->setTextInteractionFlags(Qt::TextBrowserInteraction);
    l->setAlignment(Qt::AlignTop | Qt::AlignLeft);
    l->setContentsMargins(12, 12, 12, 12);
    return l;
}
} // namespace

QPixmap pybemcsLogo() {
    static QPixmap logo(":/pybemcs-icon.png");
    return logo;
}

QIcon pybemcsAppIcon() {
    // Square crop: the grids, the meniscus and the start of the beam
    const QPixmap logo = pybemcsLogo();
    if (logo.isNull()) return QIcon();
    const int s = logo.height();
    const int x = std::min(std::max(0, logo.width() / 8), logo.width() - s);
    const QPixmap sq = logo.copy(x, 0, s, s);
    QIcon icon;
    for (int px : {16, 24, 32, 48, 64, 128, 256})
        icon.addPixmap(sq.scaled(px, px, Qt::KeepAspectRatio, Qt::SmoothTransformation));
    return icon;
}

AboutDialog::AboutDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle("About PYBEMCS-3D");
    setMinimumSize(620, 560);
    auto* lay = new QVBoxLayout(this);

    // Header: logo, name, version
    auto* logo = new QLabel();
    logo->setPixmap(pybemcsLogo().scaledToWidth(560, Qt::SmoothTransformation));
    logo->setAlignment(Qt::AlignCenter);
    lay->addWidget(logo);

    auto* title = new QLabel(
        QString("<div style='text-align:center'>"
                "<span style='font-size:20px; font-weight:600'>PYBEMCS-3D</span>"
                "%1<br>"
                "3D Particle-in-Cell Beam Extraction &amp; Monte Carlo Simulation"
                "</div>").arg(QApplication::applicationVersion().isEmpty() ? QString()
                    : QString("&nbsp;&nbsp;<span style='color:gray'>version %1</span>")
                          .arg(QApplication::applicationVersion())));
    title->setTextFormat(Qt::RichText);
    title->setAlignment(Qt::AlignCenter);
    lay->addWidget(title);

    auto* tabs = new QTabWidget();
    lay->addWidget(tabs, 1);

    // ── About ──────────────────────────────────────────────────────────
    QString libs = QString("Qt %1").arg(qVersion());
#ifdef USE_VTK
    libs += QString(" · VTK %1").arg(VTK_VERSION);
#endif
#ifdef USE_OCCT
    libs += QString(" · OpenCASCADE %1").arg(OCC_VERSION_COMPLETE);
#endif
#ifdef _OPENMP
    libs += " · OpenMP";
#endif
    tabs->addTab(richLabel(QString(
        "<p>PYBEMCS-3D is the C++ 3D extension of PY-BEMCS, the Python Beam Extraction and "
        "Monte Carlo Simulator, for ion-optics design and grid-erosion studies of gridded "
        "ion sources and thrusters.</p>"
        "<ul>"
        "<li>3D electrostatic PIC with a Boris pusher and a Poisson–Boltzmann field solver</li>"
        "<li>Charge-exchange collisions, sputtering, grid erosion and heating</li>"
        "<li>Space-charge neutralization of the beam plume</li>"
        "<li>STEP CAD import with per-electrode potentials and emitter selection</li>"
        "<li>Interactive 3D visualization; OpenMP parallel</li>"
        "</ul>"
        "<p>Source code: <a href='%1'>%1</a></p>"
        "<p style='color:gray'>Built with %2</p>").arg(kRepoUrl, libs)), "About");

    // ── Credits ────────────────────────────────────────────────────────
    tabs->addTab(richLabel(QString(
        "<p><b>Original creator &amp; lead author</b><br>"
        "Dr. Bharat Singh Rawat — <a href='https://github.com/Bharat-Singh-Rawat'>GitHub</a></p>"
        "<p><b>Version 2.0 architecture, physics controls &amp; diagnostic extensions</b><br>"
        "Nick Magrin — <a href='https://github.com/nickmagrin-pixel'>GitHub</a></p>"
        "<p>All contributors: <a href='%1/graphs/contributors'>%1/graphs/contributors</a></p>"
        "<p><b>Third-party software</b><br>"
        "Qt (LGPL v3) · VTK (BSD 3-Clause) · Open CASCADE Technology (LGPL v2.1 with "
        "exception) · Eigen (MPL 2.0) · OpenMP. Each remains under its own license.</p>")
        .arg(kRepoUrl)), "Credits");

    // ── License ────────────────────────────────────────────────────────
    tabs->addTab(richLabel(QString(
        "<p>PY-BEMCS is free software, licensed under the <b>GNU General Public License "
        "v3.0</b> (GPL-3.0). Copyright © 2026 Bharat Singh Rawat and Nick Magrin.</p>"
        "<p>You may use, study, modify and redistribute it, including commercially. If you "
        "distribute modified versions, they must be released under the GPL-3.0 with their "
        "source code. If you use it in research, please cite it (see the Cite tab).</p>"
        "<p>Documentation and figures are licensed under CC BY 4.0.</p>"
        "<p>This program is distributed WITHOUT ANY WARRANTY; without even the implied "
        "warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.</p>"
        "<p>Full license text: <a href='%1'>%1</a><br>"
        "and the <a href='%2/blob/main/LICENSE'>LICENSE</a> file in the repository.</p>")
        .arg(kLicenseUrl, kRepoUrl)), "License");

    // ── Cite ───────────────────────────────────────────────────────────
    auto* cite = new QWidget();
    auto* cl = new QVBoxLayout(cite);
    cl->addWidget(new QLabel("If you use this software in your research, please cite:"));
    auto* bib = new QPlainTextEdit(kBibtex);
    bib->setReadOnly(true);
    QFont mono("monospace");
    mono.setStyleHint(QFont::Monospace);
    bib->setFont(mono);
    cl->addWidget(bib, 1);
    auto* copy = new QPushButton("Copy BibTeX");
    connect(copy, &QPushButton::clicked, this, [copy] {
        QApplication::clipboard()->setText(kBibtex);
        copy->setText("Copied");
    });
    auto* row = new QHBoxLayout();
    row->addStretch();
    row->addWidget(copy);
    cl->addLayout(row);
    tabs->addTab(cite, "Cite");

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    lay->addWidget(buttons);
}

} // namespace BEMCS
