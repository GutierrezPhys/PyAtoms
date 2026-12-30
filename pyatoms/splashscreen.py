# SPDX-License-Identifier: GPL-3.0-or-later
import math

from qtpy.QtCore import QPointF, QRectF, Qt, QVariantAnimation
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QSplashScreen

class STMSplashScreen(QSplashScreen):
    def __init__(self, pixmap):
        super().__init__(pixmap, Qt.WindowStaysOnTopHint)

        self.setEnabled(False)
        self.progress = 0.0

        # animate the tip from one end to the other
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(1800)
        self.animation.valueChanged.connect(self.updateProgress)

    def updateProgress(self, value):
        self.progress = float(value)
        self.update()

    def start(self, on_finished):
        self.animation.finished.connect(on_finished)
        self.show()
        self.animation.start()

    def drawContents(self, painter):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        # scale the animation relative to the original 685 x 685 logo
        painter.scale(self.width() / 685, self.height() / 685)

        panel = QRectF(68, 534, 549, 130)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(13, 9, 25, 230))
        painter.drawRoundedRect(panel, 12, 12)

        left = 98
        right = 587
        atom_y = 613
        number_of_atoms = 10

        spacing = (right - left) / (number_of_atoms - 1)
        tip_x = left + self.progress * (right - left)

        # illustrative atomic corrugation
        def profile(x):
            phase = math.pi * (x - left) / spacing
            amplitude = 8 - 3 * math.cos(phase)
            return atom_y - 11 - amplitude * (1 + math.cos(2 * phase))

        def createPath(end):
            path = QPainterPath(QPointF(left, profile(left)))
            steps = max(1, int((end - left) / 2))

            for i in range(1, steps + 1):
                x = left + (end - left) * i / steps
                path.lineTo(x, profile(x))

            return path

        # draw the unscanned profile
        painter.setBrush(Qt.NoBrush)
        pen = QPen(QColor("#655472"))
        pen.setWidthF(2.0)
        painter.setPen(pen)
        painter.drawPath(createPath(right))

        # illuminate the portion of the profile that has been scanned
        pen.setColor(QColor("#00e6e6"))
        pen.setWidthF(3.0)
        painter.setPen(pen)
        painter.drawPath(createPath(tip_x))

        # draw the atomic sites
        painter.setPen(Qt.NoPen)

        for i in range(number_of_atoms):
            x = left + i * spacing

            if x <= tip_x:
                painter.setBrush(QColor("#ffbd55" if i % 2 == 0 else "#ffffff"))
            else:
                painter.setBrush(QColor("#655472"))

            painter.drawEllipse(QPointF(x, atom_y), 5, 5)

        # draw the tip following the atomic profile
        tip_y = profile(tip_x) - 7

        tip = QPainterPath()
        tip.moveTo(tip_x - 8, tip_y - 26)
        tip.lineTo(tip_x - 8, tip_y - 15)
        tip.lineTo(tip_x, tip_y)
        tip.lineTo(tip_x + 8, tip_y - 15)
        tip.lineTo(tip_x + 8, tip_y - 26)

        painter.setBrush(Qt.NoBrush)
        pen = QPen(QColor("#ffbd55"))
        pen.setWidthF(3.0)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(tip)

        # loading message
        font = painter.font()
        font.setPixelSize(16)
        painter.setFont(font)
        painter.setPen(QColor("#ded8eb"))
        painter.drawText(QRectF(68, 632, 549, 27), Qt.AlignCenter, "Starting PyAtoms...")

        painter.restore()