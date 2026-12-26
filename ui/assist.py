"""Local model controls and transient overlays for the annotation page."""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

from PyQt6.QtCore import QProcess, Qt, QRectF
from PyQt6.QtGui import QColor, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)

from utils.annotations import Annotation
from utils.i18n import t


ROOT = Path(__file__).resolve().parents[1]


def duplicate(a, b):
    if a.class_id != b.class_id:
        return False
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    intersection = max(w, 0) * max(h, 0)
    return intersection >= 0.85 * (a.w * a.h + b.w * b.h - intersection)


def candidates(boxes, bounds, class_id, existing):
    result = []
    for x1, y1, x2, y2 in boxes:
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
            continue
        r = QRectF(x1, y1, x2 - x1, y2 - y1).intersected(bounds)
        if r.width() < 2 or r.height() < 2:
            continue
        a = Annotation(class_id, r.x(), r.y(), r.width(), r.height())
        if not any(duplicate(a, b) for b in existing + result):
            result.append(a)
    return result


class AssistPanel(QWidget):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.process = None
        self.busy = False
        self.stale = False
        self.pending_navigation = False
        self.reference = None
        self.points = []
        self.box = None
        self.preview = []
        self.overlay = []
        self.device = ""
        self.setStyleSheet("""
            QPushButton {background:#374151; color:#f9fafb; border-radius:6px;
                         padding:6px 10px; font-size:12px; font-weight:bold;}
            QPushButton:hover {background:#475569;}
            QPushButton:disabled {background:#1f2937; color:#94a3b8;}
            QPushButton#predict:enabled {background:#0369a1;}
            QPushButton#predict:hover {background:#0284c7;}
            QPushButton#accept:enabled {background:#047857;}
            QPushButton#accept:hover {background:#059669;}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        layout.addWidget(self.title)
        self.selector = QComboBox()
        for mode in ("manual", "sam", "text", "example"):
            self.selector.addItem("", mode)
        layout.addWidget(self.selector)
        self.controls = QWidget()
        layout.addWidget(self.controls)
        form = QVBoxLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        self.prompt = QLineEdit()
        form.addWidget(self.prompt)
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)
        form.addWidget(self.hint)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(.01, 1.)
        self.conf.setSingleStep(.05)
        self.run = QPushButton()
        self.run.setObjectName("predict")
        row = QHBoxLayout()
        row.addWidget(self.conf)
        row.addWidget(self.run)
        form.addLayout(row)
        self.auto = QCheckBox()
        form.addWidget(self.auto)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setStyleSheet("color:#7dd3fc; font-size:12px")
        form.addWidget(self.status)
        actions = QHBoxLayout()
        self.accept = QPushButton()
        self.accept.setObjectName("accept")
        self.cancel = QPushButton()
        for button in (self.accept, self.cancel):
            button.setMinimumHeight(32)
            actions.addWidget(button)
        form.addLayout(actions)
        self.selector.currentIndexChanged.connect(self._change_mode)
        self.run.clicked.connect(self.request)
        self.prompt.textEdited.connect(self.reset)
        self.conf.valueChanged.connect(self.reset)
        self.accept.clicked.connect(self.commit)
        self.cancel.clicked.connect(self.discard)
        self._change_mode()

    @property
    def mode(self):
        return self.selector.currentData()

    def retranslate(self):
        self.title.setText(t("ai_title"))
        for i in range(self.selector.count()):
            self.selector.setItemText(i, t("ai_" + self.selector.itemData(i)))
        self.prompt.setPlaceholderText(t("ai_prompt"))
        self.run.setText(t("ai_run"))
        self.auto.setText(t("ai_auto"))
        self.conf.setPrefix(t("ai_conf"))
        self.hint.setText(t("ai_hint_" + self.mode))
        self.accept.setText(t("ai_accept"))
        self.update_state()

    def _change_mode(self):
        self.stop()
        self.reset(clear_reference=True)
        self.controls.setVisible(self.mode != "manual")
        self.prompt.setVisible(self.mode == "text")
        for w in (self.conf, self.run, self.auto):
            w.setVisible(self.mode in ("text", "example"))
        self.conf.setValue(.05 if self.mode == "example" else .25)
        self.auto.setChecked(False)
        self.retranslate()

    def reset(self, *_, clear_reference=False):
        # The old worker may still be finishing a request for another image/class.
        self.stale = self.busy
        self.pending_navigation = False
        self.status.setToolTip("")
        self.clear_overlay()
        self.points.clear()
        self.box = None
        self.preview.clear()
        if clear_reference:
            self.reference = None
            self.prompt.clear()
        self.update_state()

    def image_changed(self):
        self.reset()
        self.pending_navigation = self.busy
        if self.auto.isChecked() and self.run.isEnabled() and not self.existing():
            self.request()

    def existing(self):
        return self.page.manager.get_annotations(self.page._current_filename)

    def update_state(self, message=None):
        ready = bool(self.page._current_filename and self.page.cat_combo.currentIndex() >= 0)
        self.run.setEnabled(ready and not self.busy and (self.mode == "text" or bool(self.reference)))
        self.accept.setEnabled(bool(self.preview) and not self.busy)
        self.cancel.setText(t("ai_stop" if self.busy else "ai_cancel"))
        if self.busy:
            message = t("ai_busy")
        elif not ready:
            message = t("ai_need")
        elif message is None:
            message = t("ai_count", n=len(self.preview)) if self.preview else t("ai_ready")
        self.status.setText((self.device + "  ·  " if self.device else "") + message)

    def press(self, point, right):
        if self.mode == "manual":
            return False
        if self.busy or not self.page._current_filename or self.page.cat_combo.currentIndex() < 0:
            return True
        if right and self.mode != "sam":
            hits = [a for a in self.preview if QRectF(a.x, a.y, a.w, a.h).contains(point)]
            if hits:
                self.preview.remove(min(hits, key=lambda a: a.w * a.h))
                self.draw()
                self.update_state()
            return True
        if self.mode == "sam" and right:
            self.add_point(point, 0)
            return True
        return self.mode == "text"

    def add_point(self, point, label):
        if not self.points and not self.box and not label:
            return
        self.points.append([point.x(), point.y(), label])
        self.request()

    def rectangle(self, rect):
        box = [rect.left(), rect.top(), rect.right(), rect.bottom()]
        if self.mode == "example":
            self.reference = (self.path(), box)
        elif self.mode == "sam":
            self.points.clear()
            self.box = box
        else:
            return
        self.request()

    def path(self):
        return str(self.page._current_image_dir / self.page._current_filename)

    def request(self):
        if self.busy or not self.page._current_filename or self.page.cat_combo.currentIndex() < 0:
            return
        job = dict(mode=self.mode, path=self.path(), conf=self.conf.value())
        if self.mode == "text":
            job["text"] = self.prompt.text().strip() or self.page.cat_combo.currentText()
        elif self.mode == "example" and self.reference:
            job["reference"], job["box"] = self.reference
        elif self.mode == "sam" and (self.box or self.points):
            job.update(points=self.points, box=self.box)
        else:
            return
        self.preview.clear()
        self.draw()
        self.busy, self.stale = True, False
        self.status.setToolTip("")
        self.update_state()
        if self.process is None:
            try:
                (ROOT / "weights").mkdir(exist_ok=True)
            except OSError as exc:
                self.failed(str(exc))
                return
            proc = self.process = QProcess(self)
            proc.setWorkingDirectory(str(ROOT / "weights"))
            proc.readyReadStandardOutput.connect(self.receive)
            proc.readyReadStandardError.connect(self.read_log)
            proc.errorOccurred.connect(self.process_error)
            proc.finished.connect(self.process_error)
            self.log = ""
            proc.start(sys.executable, ["-u", str(ROOT / "utils" / "assist_worker.py")])
        self.process.write((json.dumps(job) + "\n").encode())

    def read_log(self):
        if self.sender() is self.process:
            self.log = (self.log + bytes(self.process.readAllStandardError()).decode(errors="replace"))[-1200:]

    def process_error(self, *_):
        proc = self.sender()
        if proc is self.process:
            self.failed(self.log.strip() or proc.errorString())

    def failed(self, reason):
        self.stop()
        self.reset()
        self.update_state(t("ai_error"))
        self.status.setToolTip(reason)

    def receive(self):
        proc = self.sender()
        if proc is not self.process or not proc.canReadLine():
            return
        try:
            reply = json.loads(bytes(proc.readLine()))
        except ValueError as exc:
            self.failed(str(exc))
            return
        self.busy = False
        if self.stale:
            if self.pending_navigation:
                self.image_changed()
            else:
                self.update_state()
            return
        if "error" in reply:
            self.failed(reply["error"])
            return
        self.device = reply["device"].upper()
        self.preview = candidates(reply["boxes"], self.page.scene.sceneRect(),
                                  self.page.cat_combo.currentIndex(), self.existing())
        self.draw(reply.get("mask"))
        self.update_state(None if self.preview else t("ai_empty"))

    def clear_overlay(self):
        for item in self.overlay:
            self.page.scene.removeItem(item)
        self.overlay.clear()

    def draw(self, mask=None):
        self.clear_overlay()
        scene = self.page.scene
        if mask and self.preview:
            pixmap = QPixmap()
            pixmap.loadFromData(base64.b64decode(mask), "PNG")
            item = scene.addPixmap(pixmap)
            item.setPos(self.preview[0].x, self.preview[0].y)
            self.overlay.append(item)
        pen = QPen(QColor("#38bdf8"), 2, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        for a in self.preview:
            self.overlay.append(scene.addRect(a.x, a.y, a.w, a.h, pen))
        if self.box or (self.reference and self.reference[0] == self.path()):
            x, y, r, b = self.box or self.reference[1]
            pen.setColor(QColor("#fbbf24"))
            self.overlay.append(scene.addRect(x, y, r-x, b-y, pen))
        for x, y, label in self.points:
            dot = scene.addEllipse(-4, -4, 8, 8, QPen(QColor("white")),
                                   QColor("#22c55e" if label else "#ef4444"))
            dot.setPos(x, y)
            dot.setFlag(dot.GraphicsItemFlag.ItemIgnoresTransformations)
            self.overlay.append(dot)
        for item in self.overlay:
            item.setZValue(2)

    def commit(self):
        if self.prompt.hasFocus() and not self.preview:
            self.request()
            return
        if not self.preview or self.busy:
            return
        self.page._record_state()
        for a in self.preview:
            self.page.manager.add_annotation(self.page._current_filename, a)
        self.reset()
        self.page._restore_annotations()
        self.page._refresh_annotation_list()

    def discard(self):
        self.page.canvas.cancel_draw()
        if self.busy:
            self.stop()
        self.reset()

    def stop(self):
        proc, self.process = self.process, None
        if proc is not None:
            proc.kill()
            proc.waitForFinished(1500)
            proc.deleteLater()
        self.busy = False
        self.device = ""
