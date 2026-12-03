"""
PY-BEMCS GUI Application Entry Point.
All simulation defaults are loaded from config.json.
Modules are cleanly partitioned in the `gui/` and `physics/` packages.
"""
import os
import sys
import threading
import traceback

from gui.bootstrap import init_environment
init_environment()

from PyQt5.QtCore import QObject, pyqtSignal, Qt
from PyQt5.QtWidgets import QApplication, QMessageBox
from gui.config_io import _config_path, load_json_config, load_cross_sections_from_config
from gui.widgets import ScientificSpinBox
from gui.workers import PyInstallerWorker, SimulationWorker
from gui.dialogs import (
    BeamSpeciesDialog,
    GridMaterialDialog,
    AdvancedSettingsDialog,
    GUISettingsDialog,
)
from gui.app.main_window import DigitalTwinApp

__all__ = [
    "DigitalTwinApp",
    "ScientificSpinBox",
    "PyInstallerWorker",
    "SimulationWorker",
    "BeamSpeciesDialog",
    "GridMaterialDialog",
    "AdvancedSettingsDialog",
    "GUISettingsDialog",
    "load_json_config",
    "load_cross_sections_from_config",
    "_config_path",
    "main",
]


class _CrashNotifier(QObject):
    """Thread-safe dispatcher to display unhandled exceptions in a GUI popup."""
    error_occurred = pyqtSignal(str, str)

    def __init__(self, window_ref=None):
        super().__init__()
        self._window_ref = window_ref
        self._showing = False
        self.error_occurred.connect(self._show_error_popup, Qt.QueuedConnection)

    def _show_error_popup(self, summary: str, tb_text: str):
        if self._showing:
            return
        self._showing = True
        try:
            msg = QMessageBox(self._window_ref)
            msg.setIcon(QMessageBox.Critical)
            msg.setWindowTitle("PY-BEMCS — Unexpected Error")
            msg.setText(
                "An unexpected error occurred in the application.\n\n"
                f"{summary}"
            )
            msg.setInformativeText(
                "If a simulation or sweep was running, background workers will be stopped if you close the application."
            )
            msg.setDetailedText(tb_text)
            msg.setStandardButtons(QMessageBox.Ok)
            msg.exec_()
        except Exception:
            pass
        finally:
            self._showing = False


def _install_exception_hooks(app, window):
    """Install sys and threading exception hooks to surface crashes in a popup instead of closing silently."""
    notifier = _CrashNotifier(window)
    # Keep reference on app so it is not garbage-collected
    app._crash_notifier = notifier

    def _handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys.stderr.write(tb_text)
        sys.stderr.flush()
        summary = f"{exc_type.__name__}: {exc_value}"
        if threading.current_thread() is threading.main_thread():
            notifier._show_error_popup(summary, tb_text)
        else:
            notifier.error_occurred.emit(summary, tb_text)

    sys.excepthook = _handle_exception

    if hasattr(threading, "excepthook"):
        def _handle_thread_exception(args):
            _handle_exception(args.exc_type, args.exc_value, args.exc_traceback)

        threading.excepthook = _handle_thread_exception


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = DigitalTwinApp()
    _install_exception_hooks(app, window)

    if len(sys.argv) > 1:
        cfg = load_json_config(sys.argv[1])
        if cfg is not None:
            try:
                resolved_path = sys.argv[1]
                if not os.path.isfile(resolved_path):
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    cand1 = os.path.join(script_dir, "configurations", sys.argv[1])
                    if os.path.isfile(cand1):
                        resolved_path = cand1
                window.current_config_path = resolved_path
                window.current_config_name = os.path.basename(resolved_path)
                window.apply_config(cfg, config_name=window.current_config_name)
            except Exception as e:
                QMessageBox.critical(window, "Config Error", f"Failed to load config:\n{e}")
        else:
            QMessageBox.warning(window, "File Not Found",
                                f"Config file not found:\n{sys.argv[1]}")

    window.show()
    try:
        exit_code = app.exec_()
    except Exception:
        tb_text = traceback.format_exc()
        sys.stderr.write(tb_text)
        sys.stderr.flush()
        try:
            app._crash_notifier._show_error_popup("Fatal error in main event loop.", tb_text)
        except Exception:
            pass
        exit_code = 1
    try:
        window._shutdown_background_tasks()
    except Exception:
        pass
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    sys.exit(exit_code)


if __name__ == "__main__":
    main()