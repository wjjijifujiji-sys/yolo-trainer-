"""YOLO 标注训练器 - 主入口"""

import sys
from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    if "--smoke-test" in sys.argv:
        app.processEvents()
        if not window.isVisible() or window.stack.count() != 4:
            raise RuntimeError("Main window failed to initialize")
        if window.base_only:
            if window.tab_bar.isTabEnabled(2) or window.tab_bar.isTabEnabled(3):
                raise RuntimeError("AI tabs should be disabled before installation")
            window.tab_bar.setCurrentIndex(1)
            if window.stack.currentWidget() is not window.annotate_page:
                raise RuntimeError("Manual annotation is unavailable")
        window.close()
        return

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
