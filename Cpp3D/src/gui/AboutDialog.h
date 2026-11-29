#pragma once
#include <QDialog>
#include <QIcon>
#include <QPixmap>

namespace BEMCS {

// The PY-BEMCS logo (wide) and a square crop of it for window/taskbar icons.
QPixmap pybemcsLogo();
QIcon pybemcsAppIcon();

// ============================================================================
// About dialog: version, credits, license and citation.
// ============================================================================
class AboutDialog : public QDialog {
    Q_OBJECT
public:
    explicit AboutDialog(QWidget* parent = nullptr);
};

} // namespace BEMCS
