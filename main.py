"""程序入口：python main.py [--no-demo]

依赖：numpy、scipy、PyQt5、pyqtgraph、pymavlink、pyserial
"""

from __future__ import annotations

import sys
import traceback


def _install_excepthook() -> None:
    """槽函数内未捕获异常时弹窗提示而不是让程序直接退出。"""
    from PyQt5.QtWidgets import QApplication, QMessageBox

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        sys.stderr.write(text)
        app = QApplication.instance()
        if app is not None:
            try:
                QMessageBox.critical(None, "程序异常", f"{exc_type.__name__}: {exc}\n\n（详情见控制台输出）")
            except Exception:
                pass

    sys.excepthook = hook


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication
    import pyqtgraph as pg

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    pg.setConfigOptions(background="w", foreground="k", antialias=True)

    app = QApplication(argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 9))
    _install_excepthook()

    from app.main_window import MainWindow

    win = MainWindow(auto_demo="--no-demo" not in argv)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
