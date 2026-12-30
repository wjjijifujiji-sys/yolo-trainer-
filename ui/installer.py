"""Portable Windows setup. Keep the Qt process free of torch and ONNX DLLs."""
from importlib import metadata
import re
import sys
from time import monotonic

from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

from utils import inference_setup as setup
from utils import install_inference as ai


STYLE = """
QWidget {background:#101722; color:#ecf2fa; font:14px 'Microsoft YaHei UI';}
QFrame#panel {background:#192434; border:1px solid #2b3a50; border-radius:13px;}
QLabel, QCheckBox {background:transparent;}
QCheckBox::indicator {width:14px; height:14px; border-radius:4px; background:#192434; border:1px solid #7694b0;}
QCheckBox::indicator:checked {background:#63c7fc; border:2px solid #2574a2;}
QLabel#heading {font-size:25px; font-weight:700;}
QLabel#brand {color:#69c9ff; font:bold 12px 'Segoe UI'; letter-spacing:2px;}
QLabel#sub {color:#aabbd0; font-size:13px;}
QLabel#section {font-weight:600;}
QPushButton, QComboBox {background:#233248; border:1px solid #364961;
  padding:7px 14px; border-radius:7px;}
QComboBox {min-height:21px;}
QPushButton:hover,QComboBox:hover {border-color:#6fbfff;}
QPushButton:checked {background:#123e5e; color:#93daff; border:1px solid #4cbcfb; font-weight:600;}
QPushButton:disabled,QComboBox:disabled,QCheckBox:disabled {color:#718299;}
QPushButton#primary {background:#61c5ff; color:#092136; font-weight:bold; border:none; padding:11px 25px;}
QPushButton#primary:hover {background:#8cd6ff;}
QPushButton#primary:disabled {background:#2c4f68; color:#9ebacd;}
QPushButton#flat {color:#a7c8e9; padding:8px 0; border:none; background:transparent;}
QComboBox QAbstractItemView {background:#1c2a3c; selection-background-color:#28577a;}
QProgressBar {background:#324156; border:none; border-radius:4px; max-height:8px;}
QProgressBar::chunk {background:#53c7fd; border-radius:4px;}
QPlainTextEdit {background:#0b121d; color:#bfd6e9; border:1px solid #304259;
  border-radius:7px; padding:8px; font:12px Consolas,'Microsoft YaHei UI';}
"""


def label(text, style="sub"):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def panel(parent):
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 13, 18, 13)
    layout.setSpacing(9)
    parent.addWidget(frame)
    return layout


def options(parent, first, second):
    row = QHBoxLayout()
    group = QButtonGroup(parent.parentWidget())
    buttons = [QPushButton(first), QPushButton(second)]
    for button in buttons:
        button.setCheckable(True)
        group.addButton(button)
        row.addWidget(button, 1)
    parent.addLayout(row)
    return buttons


def mirror_box(sources):
    box = QComboBox()
    box.addItem("自动选择 · 失败后换源", setup.AUTO)
    for name, url in sources.items():
        box.addItem(name, name)
        box.setItemData(box.count() - 1, url, Qt.ItemDataRole.ToolTipRole)
    return box


class Installer(QWidget):
    def __init__(self, cpu=False):
        super().__init__()
        self.setWindowTitle("YOLO Trainer · 安装推理环境")
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(600)
        self.process = None
        self.gpu_build = "cpu"
        try:
            name, capability, driver = ai.gpu_info()
            self.gpu_build = ai.select_build(capability, driver)
            device = f"{name}    ·    驱动支持 CUDA {driver[0]}.{driver[1]}"
        except (OSError, AttributeError):
            device = "未检测到可用的 NVIDIA 显卡或驱动"
        supported = self.gpu_build != "cpu"
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 18, 24, 18)
        outer.setSpacing(10)
        outer.addWidget(label("YOLO  TRAINER", "brand"))
        top = QHBoxLayout()
        top.addWidget(label("安装推理环境", "heading"))
        top.addStretch()
        self.version = label("")
        top.addWidget(self.version)
        outer.addLayout(top)
        self.refresh_version()

        hardware = panel(outer)
        hardware.addWidget(label("推理设备", "section"))
        self.gpu, self.cpu = options(hardware, "GPU 加速版  ·  NVIDIA", "CPU 通用版")
        self.gpu.setEnabled(supported)
        (self.gpu if supported and not cpu else self.cpu).setChecked(True)
        self.device = device
        self.hint = label("")
        self.hint.setWordWrap(True)
        hardware.addWidget(self.hint)
        self.gpu.toggled.connect(self.device_hint)
        self.device_hint()

        source = panel(outer)
        source.addWidget(label("下载源", "section"))
        self.china, self.official = options(source, "国内镜像源", "官方源")
        self.china.setChecked(True)
        grid = QGridLayout()
        self.pypi = mirror_box(setup.PYPI)
        self.torch = mirror_box(setup.TORCH)
        for column, (title, box) in enumerate([("PyPI  ·  通用依赖", self.pypi),
                                                 ("PyTorch  ·  核心库", self.torch)]):
            grid.addWidget(label(title), 0, column)
            grid.addWidget(box, 1, column)
            grid.setColumnStretch(column, 1)
        source.addLayout(grid)
        self.china.toggled.connect(self.sources_changed)
        self.repair = QCheckBox("重新安装核心库（修复损坏的 PyTorch 和 ONNX Runtime）")
        outer.addWidget(self.repair)
        progress = panel(outer)
        line = QHBoxLayout()
        self.status = label("准备就绪", "section")
        self.step = label("0 / 6")
        line.addWidget(self.status)
        line.addStretch()
        line.addWidget(self.step)
        progress.addLayout(line)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        progress.addWidget(self.bar)
        self.details = label("仅安装到软件目录。首次安装需要联网，请预留足够的磁盘空间。")
        self.details.setWordWrap(True)
        progress.addWidget(self.details)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(1500)
        self.logs.setMinimumHeight(90)
        self.logs.setMaximumHeight(160)
        self.logs.hide()
        outer.addWidget(self.logs)
        bottom = QHBoxLayout()
        self.show_logs = QPushButton("查看详细日志")
        self.show_logs.setObjectName("flat")
        self.show_logs.setCheckable(True)
        self.show_logs.toggled.connect(self.toggle_logs)
        bottom.addWidget(self.show_logs)
        bottom.addStretch()
        self.start = QPushButton("开始安装")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.run_setup)
        bottom.addWidget(self.start)
        self.launch = QPushButton("启动 YOLO Trainer")
        self.launch.setObjectName("primary")
        self.launch.clicked.connect(lambda: QApplication.exit(42))
        self.launch.hide()
        bottom.addWidget(self.launch)
        outer.addLayout(bottom)
        self.resize(650, self.sizeHint().height())

    def refresh_version(self):
        try:
            self.version.setText("已安装  ·  PyTorch " + metadata.version("torch"))
        except metadata.PackageNotFoundError:
            self.version.setText("尚未安装 PyTorch")

    def device_hint(self):
        if self.gpu_build == "cpu":
            hint = "推荐 CPU，GPU 模式需要兼容的 N 卡和驱动"
        elif self.gpu.isChecked():
            hint = "将使用 CUDA " + self.gpu_build[2:-1] + "." + self.gpu_build[-1]
        else:
            hint = "已选择 CPU"
        self.hint.setText(self.device + "    ·    " + hint)

    def sources_changed(self):
        for widget in (self.pypi, self.torch):
            widget.setEnabled(self.china.isChecked() and self.process is None)
            widget.setPlaceholderText("PyPI 官方" if widget is self.pypi else "PyTorch 官方")
            if self.official.isChecked():
                widget.setCurrentIndex(-1)
            elif widget.currentIndex() < 0:
                widget.setCurrentIndex(0)

    def toggle_logs(self, visible):
        self.logs.setVisible(visible)
        self.show_logs.setText("收起详细日志" if visible else "查看详细日志")
        area = self.screen().availableGeometry()
        self.resize(self.width(), min(self.sizeHint().height(), area.height() - 50))
        if self.frameGeometry().bottom() > area.bottom():
            self.move(self.x(), max(area.top(), area.bottom() - self.frameGeometry().height()))

    def arguments(self):
        build = self.gpu_build if self.gpu.isChecked() else "cpu"
        sources = [self.pypi.currentData(), self.torch.currentData()] if self.china.isChecked() else [setup.OFFICIAL] * 2
        return ["-u", "-m", "utils.inference_setup", build, *sources] + (["--repair"] if self.repair.isChecked() else [])

    def lock(self, busy):
        for control in (self.cpu, self.china, self.official, self.repair, self.start):
            control.setEnabled(not busy)
        self.gpu.setEnabled(not busy and self.gpu_build != "cpu")
        self.sources_changed()

    def run_setup(self):
        args = self.arguments()
        self.pending = b""
        self.download = None
        self.result = ""
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ai.ROOT))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.lock(True)
        self.launch.hide()
        self.start.setText("正在安装…")
        self.status.setText("正在启动安装程序")
        self.bar.setValue(0)
        self.step.setText("0 / 6")
        self.details.setText("正在检查本地依赖，请保持窗口打开。")
        self.logs.appendPlainText("运行参数  " + "  ".join(args[3:]))
        self.process.start(sys.executable, args)

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.logs.appendPlainText(self.process.errorString())
            self.finished(1)

    def read_output(self):
        self.pending += bytes(self.process.readAllStandardOutput())
        lines = self.pending.split(b"\n")
        self.pending = lines.pop()
        for raw in lines:
            self.line(raw.decode("utf-8", "replace").strip())

    def line(self, text):
        progress = re.fullmatch(r"Progress (\d+) of (\d+)", text)
        if progress:
            done, total = map(int, progress.groups())
            now = monotonic()
            if not self.download or done <= self.download[1]:
                self.download = (now, done)
            start, initial = self.download
            unit = 1024 ** 2
            speed = (done - initial) / max(now - start, .01) / unit
            info = f"已下载 {done / unit:.1f} MiB"
            if total:
                info += f"    ·    剩余 {max(total - done, 0) / unit:.1f} MiB    ·    {done / total:.0%}"
            self.details.setText(info + f"    ·    {speed:.1f} MiB/s")
            if done == total:
                self.download = None
            return
        if not text:
            return
        self.logs.appendPlainText(text)
        if text.startswith("STAGE "):
            _, number, title = text.split(" ", 2)
            self.status.setText(title)
            self.step.setText(f"{number} / 6")
            self.bar.setValue((int(number) - 1) * 100 // 6)
            self.details.setText("正在处理，请保持窗口打开。")
        elif text.startswith("使用 "):
            self.details.setText(text)
        elif text.startswith("Downloading "):
            self.download = None
            self.details.setText(text[:65])
        elif text.startswith("Installing collected"):
            self.details.setText("下载完成，正在写入运行库。")
        elif text.startswith("验证通过"):
            self.result = text

    def finished(self, code):
        self.read_output()
        if self.pending:
            self.line(self.pending.decode("utf-8", "replace").strip())
        self.process.deleteLater()
        self.process = None
        self.lock(False)
        self.refresh_version()
        if code == 0 and self.result:
            self.status.setText("安装完成")
            self.bar.setValue(100)
            self.details.setText(self.result)
            self.launch.show()
            self.start.setText("重新检查")
            return
        self.status.setText("安装未完成")
        self.start.setText("重新安装")
        self.details.setText("请查看日志，检查网络、可用空间和驱动后重试。")
        self.show_logs.setChecked(True)
        target = None
        if code == setup.SOURCE_FAILED and self.china.isChecked():
            target, question = self.official, "国内源安装失败，是否切换到官方源重试？"
        elif self.gpu.isChecked() and code in (setup.VERIFY_FAILED, setup.SOURCE_FAILED):
            target, question = self.cpu, "GPU 环境安装或验证失败，是否改用 CPU 版？"
        if target and QMessageBox.question(self, "安装未完成", question) == QMessageBox.StandardButton.Yes:
            target.setChecked(True)
            self.run_setup()

    def closeEvent(self, event):
        if self.process is not None:
            event.ignore()
            QMessageBox.information(self, "正在安装", "为避免损坏运行环境，请等待当前安装结束。")
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Installer("--cpu" in sys.argv)
    window.show()
    if "--smoke-test" in sys.argv:
        app.processEvents()
        if not window.isVisible() or not window.china.isChecked():
            raise RuntimeError("Installer failed to initialize")
        window.cpu.click()
        window.official.click()
        if window.arguments()[3:] != ["cpu", "official", "official"]:
            raise RuntimeError("Source selection failed")
        window.close()
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
