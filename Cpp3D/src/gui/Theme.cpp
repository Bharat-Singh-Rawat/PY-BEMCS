#include "gui/Theme.h"
#include <QFont>
#include <QFontDatabase>
#include <QPalette>
#include <QStyleFactory>
#include <QDir>
#include <QFile>
#include <QStandardPaths>

namespace BEMCS {
namespace Theme {

void apply(QApplication& app) {
    app.setStyle(QStyleFactory::create("Fusion"));

    QPalette p;
    p.setColor(QPalette::Window, Window);
    p.setColor(QPalette::WindowText, Label);
    p.setColor(QPalette::Base, Card);
    p.setColor(QPalette::AlternateBase, QColor(0xF2, 0xF2, 0xF7));
    p.setColor(QPalette::Text, Label);
    p.setColor(QPalette::Button, Card);
    p.setColor(QPalette::ButtonText, Label);
    p.setColor(QPalette::Highlight, Accent);
    p.setColor(QPalette::HighlightedText, Qt::white);
    p.setColor(QPalette::ToolTipBase, QColor(0x2C, 0x2C, 0x2E));
    p.setColor(QPalette::ToolTipText, Qt::white);
    p.setColor(QPalette::PlaceholderText, Secondary);
    p.setColor(QPalette::Mid, Separator);
    p.setColor(QPalette::Light, Card);
    p.setColor(QPalette::Midlight, QColor(0xE5, 0xE5, 0xEA));
    p.setColor(QPalette::Dark, QColor(0xAE, 0xAE, 0xB2));
    p.setColor(QPalette::Disabled, QPalette::Text, QColor(0xAE, 0xAE, 0xB2));
    p.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(0xAE, 0xAE, 0xB2));
    p.setColor(QPalette::Disabled, QPalette::WindowText, QColor(0xAE, 0xAE, 0xB2));
    app.setPalette(p);

    // Inter is the closest freely available face to SF Pro.
    QFont f;
    const auto families = QFontDatabase::families();
    for (const char* name : {"SF Pro Text", "Inter", "Helvetica Neue", "Cantarell"}) {
        if (families.contains(name)) { f.setFamily(name); break; }
    }
    f.setPointSizeF(10.0);
    f.setHintingPreference(QFont::PreferNoHinting);   // smoother glyphs
    app.setFont(f);

    // macOS-style check box: write the tick glyph once and reference it
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::TempLocation);
    const QString tick = QDir(dir).filePath("pybemcs3d-tick.svg");
    QFile tickFile(tick);
    if (tickFile.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        tickFile.write("<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'>"
                "<path d='M4 8.4 L6.8 11 L12 5.2' fill='none' stroke='white' stroke-width='2.1' "
                "stroke-linecap='round' stroke-linejoin='round'/></svg>");
        tickFile.close();
    }
    QString css = styleSheet();
    css += QString(R"(
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #C7C7CC; border-radius: 4px; background: #FFFFFF; }
QCheckBox::indicator:hover { border-color: #8E8E93; }
QCheckBox::indicator:checked { background: #007AFF; border-color: #007AFF; image: url(%1); }
QCheckBox::indicator:checked:hover { background: #1A86FF; }
QCheckBox::indicator:disabled { background: #F2F2F7; border-color: #E5E5EA; }
)").arg(tick);
    app.setStyleSheet(css);
}

QString styleSheet() {
    return QStringLiteral(R"(
QMainWindow, QDialog { background: #F5F5F7; }
QWidget { color: #1D1D1F; }
QToolTip { color: white; background: #2C2C2E; border: none; border-radius: 6px; padding: 5px 8px; }

/* ── Cards ───────────────────────────────────────────── */
QFrame#card {
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.07);
    border-radius: 12px;
}
QLabel#cardTitle {
    color: #6E6E73;
    font-size: 8.5pt;
    font-weight: 600;
    letter-spacing: 0.4px;
    padding: 10px 6px 3px 6px;
    background: transparent;
}
QLabel { background: transparent; }
QLabel#metricName  { color: #6E6E73; }
QLabel#metricValue { color: #1D1D1F; font-weight: 600; }
QGroupBox {
    background: #F9F9FB;
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 9px;
    margin-top: 14px;
    padding: 10px 6px 6px 6px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; color: #6E6E73; }

/* ── Inputs ──────────────────────────────────────────── */
QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {
    background: #FFFFFF;
    border: 1px solid #D2D2D7;
    border-radius: 6px;
    padding: 3px 7px;
    min-height: 20px;
    selection-background-color: #007AFF;
}
QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover, QComboBox:hover { border-color: #B0B0B8; }
QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus {
    border: 2px solid rgba(0, 122, 255, 0.55);
    padding: 2px 6px;
}
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
    background: #FFFFFF; border: 1px solid #D2D2D7; border-radius: 8px;
    padding: 4px; selection-background-color: #007AFF; selection-color: white; outline: 0;
}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 14px; border: none; background: transparent; }

/* ── Buttons ─────────────────────────────────────────── */
QPushButton {
    background: #FFFFFF;
    border: 1px solid #D2D2D7;
    border-radius: 7px;
    padding: 5px 14px;
    min-height: 18px;
}
QPushButton:hover   { background: #F2F2F7; }
QPushButton:pressed { background: #E5E5EA; }
QPushButton:disabled { color: #AEAEB2; background: #F5F5F7; }
QPushButton#primary {
    background: #007AFF; color: white; border: none; font-weight: 600; padding: 7px 14px;
}
QPushButton#primary:hover   { background: #1A86FF; }
QPushButton#primary:pressed { background: #0062CC; }
QPushButton#primary[role="destructive"]          { background: #FF3B30; }
QPushButton#primary[role="destructive"]:hover    { background: #FF5147; }
QPushButton#primary[role="destructive"]:pressed  { background: #D70015; }
QPushButton#segment {
    background: #EEEEF0; border: none; border-radius: 6px; padding: 4px 10px; color: #1D1D1F;
}
QPushButton#segment:hover { background: #E3E3E8; }
QPushButton#segment:checked, QPushButton#segment:pressed {
    background: #FFFFFF; border: 1px solid rgba(0,0,0,0.10); font-weight: 600;
}

QCheckBox { spacing: 7px; background: transparent; }

/* ── Sliders ─────────────────────────────────────────── */
QSlider::groove:horizontal { height: 4px; background: #D2D2D7; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #007AFF; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #FFFFFF; border: 1px solid rgba(0,0,0,0.18);
    width: 18px; height: 18px; margin: -8px 0; border-radius: 9px;
}

/* ── Scroll bars (thin, overlay-like) ───────────────── */
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px; }
QScrollBar::handle:vertical { background: rgba(0,0,0,0.22); border-radius: 3px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: rgba(0,0,0,0.38); }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 2px; }
QScrollBar::handle:horizontal { background: rgba(0,0,0,0.22); border-radius: 3px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

/* ── Window chrome ───────────────────────────────────── */
QMenuBar { background: #F5F5F7; border-bottom: 1px solid #E5E5EA; padding: 2px 4px; }
QMenuBar::item { padding: 4px 10px; border-radius: 5px; background: transparent; }
QMenuBar::item:selected { background: rgba(0,0,0,0.07); }
QMenu { background: rgba(250,250,252,0.98); border: 1px solid #D2D2D7; border-radius: 10px; padding: 5px; }
QMenu::item { padding: 5px 22px 5px 12px; border-radius: 5px; }
QMenu::item:selected { background: #007AFF; color: white; }
QMenu::separator { height: 1px; background: #E5E5EA; margin: 4px 8px; }
QStatusBar { background: #F5F5F7; color: #6E6E73; border-top: 1px solid #E5E5EA; }
QStatusBar::item { border: none; }

QDockWidget { titlebar-close-icon: none; font-weight: 600; color: #6E6E73; }
QDockWidget::title {
    background: #F5F5F7; padding: 6px 10px; text-align: left; border-bottom: 1px solid #E5E5EA;
}
QMainWindow::separator { background: #E5E5EA; width: 1px; height: 1px; }
QTabBar::tab {
    background: #EEEEF0; color: #1D1D1F; border: none; padding: 5px 12px;
    margin: 3px 2px; border-radius: 6px;
}
QTabBar::tab:selected { background: #FFFFFF; font-weight: 600; border: 1px solid rgba(0,0,0,0.10); }
QTabBar::tab:hover:!selected { background: #E3E3E8; }

QTextEdit#log {
    background: #FFFFFF; border: none; color: #3A3A3C;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 8.5pt;
    padding: 6px;
}
QProgressBar { background: #E5E5EA; border: none; border-radius: 3px; height: 6px; text-align: center; }
QProgressBar::chunk { background: #007AFF; border-radius: 3px; }
)");
}

} // namespace Theme
} // namespace BEMCS
