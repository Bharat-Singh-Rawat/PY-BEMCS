#pragma once
#include <QApplication>
#include <QColor>
#include <QString>

namespace BEMCS {

// ============================================================================
// Application theme: a light, macOS-inspired look.
//
//  - Fusion style with a light palette (Fusion draws check boxes, radio
//    buttons and combo arrows in the accent colour).
//  - Inter font (falls back to the system sans-serif).
//  - Stylesheet: white rounded "cards", system-blue accent, pill buttons,
//    thin overlay scroll bars, segmented view buttons.
//
// Widgets opt into special looks with object names / properties:
//   QFrame#card            white rounded panel
//   QLabel#cardTitle       small grey section title above a card
//   QPushButton#primary    filled accent button
//   QPushButton[role="destructive"]  filled red (e.g. Stop)
//   QPushButton#segment    segmented-control button (checkable)
//   QLabel#metricValue / #metricName  diagnostics read-outs
// ============================================================================
namespace Theme {

// Apple system colours (light appearance)
inline const QColor Accent      {0x00, 0x7A, 0xFF};   // systemBlue
inline const QColor Red         {0xFF, 0x3B, 0x30};   // systemRed
inline const QColor Green       {0x34, 0xC7, 0x59};   // systemGreen
inline const QColor Pink        {0xFF, 0x2D, 0x55};   // systemPink
inline const QColor Orange      {0xFF, 0x95, 0x00};   // systemOrange
inline const QColor Window      {0xF5, 0xF5, 0xF7};
inline const QColor Card        {0xFF, 0xFF, 0xFF};
inline const QColor Separator   {0xD2, 0xD2, 0xD7};
inline const QColor Label       {0x1D, 0x1D, 0x1F};
inline const QColor Secondary   {0x6E, 0x6E, 0x73};

void apply(QApplication& app);
QString styleSheet();

} // namespace Theme
} // namespace BEMCS
