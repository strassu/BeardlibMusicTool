#!/usr/bin/env python3
"""BeardLib Music Tool — Entry Point."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from app import APP_NAME, __version__
from app.main_window import MainWindow
from app.runtime import get_tool_root
from app.theme import DARK_STYLESHEET


def main() -> int:
    tool_root = get_tool_root()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow(tool_root=tool_root)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
