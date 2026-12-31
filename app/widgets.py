"""自定义控件：人工地平仪（姿态指示器）、四旋翼姿态仿真窗口。"""

from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import (
    QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
    QPolygonF, QRadialGradient,
)
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)


class AttitudeIndicator(QWidget):
    """人工地平仪：根据 roll/pitch（度）绘制天地线、俯仰刻度与固定机标。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(180, 180)
        self._roll = 0.0
        self._pitch = 0.0
        self._valid = False

    def set_attitude(self, roll_deg=None, pitch_deg=None) -> None:
        if roll_deg is None or pitch_deg is None:
            self._valid = False
        elif not (math.isfinite(roll_deg) and math.isfinite(pitch_deg)):
            self._valid = False
        else:
            self._roll = float(roll_deg)
            self._pitch = float(pitch_deg)
            self._valid = True
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        w, h = self.width(), self.height()
        side = min(w, h)
        cx, cy = w / 2.0, h / 2.0
        R = side / 2.0 - 5.0
        if R <= 10:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        # 外圈浅色表盘
        p.setBrush(QColor(246, 248, 250))
        p.setPen(QPen(QColor(70, 74, 80), 2))
        p.drawEllipse(QPointF(cx, cy), R, R)

        clip = QPainterPath()
        clip.addEllipse(QPointF(cx, cy), R - 1.5, R - 1.5)
        p.save()
        p.setClipPath(clip)

        if self._valid:
            k = R / 40.0  # 半径约对应 ±40° 视场
            p.translate(cx, cy)
            p.rotate(-self._roll)
            p.translate(0.0, self._pitch * k)

            p.setPen(Qt.NoPen)
            p.fillRect(QRectF(-3 * R, -3 * R, 6 * R, 3 * R), QColor(126, 184, 238))  # 天空
            p.fillRect(QRectF(-3 * R, 0.0, 6 * R, 3 * R), QColor(158, 121, 82))     # 地面

            # 俯仰刻度线
            for d in range(-30, 31, 5):
                if d == 0:
                    continue
                y = -d * k
                half = R * 0.36 if d % 10 == 0 else R * 0.15
                pen = QPen(QColor(255, 255, 255, 235 if d % 10 == 0 else 190),
                           2.0 if d % 10 == 0 else 1.3)
                p.setPen(pen)
                p.drawLine(QPointF(-half, y), QPointF(half, y))

            # 天地线
            p.setPen(QPen(QColor(255, 255, 255, 245), 2.5))
            p.drawLine(QPointF(-3 * R, 0.0), QPointF(3 * R, 0.0))
        else:
            p.fillRect(QRectF(cx - R, cy - R, 2 * R, 2 * R), QColor(226, 229, 233))
        p.restore()

        # 滚转刻度（固定）
        p.setPen(QPen(QColor(70, 74, 80), 1.5))
        for ang in (-60, -45, -30, -15, 0, 15, 30, 45, 60):
            th = math.radians(-90 + ang)
            c, s = math.cos(th), math.sin(th)
            p.drawLine(QPointF(cx + (R - 8) * c, cy + (R - 8) * s),
                       QPointF(cx + (R - 1) * c, cy + (R - 1) * s))

        # 滚转指针（随 roll 转动）
        if self._valid:
            th = math.radians(-90 + self._roll)
            c, s = math.cos(th), math.sin(th)
            th_l = th + math.radians(4.5)
            th_r = th - math.radians(4.5)
            tri = QPolygonF([
                QPointF(cx + (R - 12) * c, cy + (R - 12) * s),
                QPointF(cx + (R - 21) * math.cos(th_l), cy + (R - 21) * math.sin(th_l)),
                QPointF(cx + (R - 21) * math.cos(th_r), cy + (R - 21) * math.sin(th_r)),
            ])
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(220, 60, 40)))
            p.drawPolygon(tri)

        # 固定机标（橙色翼标）
        pen_ac = QPen(QColor(255, 140, 0), 4.0)
        pen_ac.setCapStyle(Qt.RoundCap)
        p.setPen(pen_ac)
        p.drawLine(QPointF(cx - 0.58 * R, cy), QPointF(cx - 0.18 * R, cy))
        p.drawLine(QPointF(cx + 0.18 * R, cy), QPointF(cx + 0.58 * R, cy))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(255, 140, 0)))
        p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)

        if not self._valid:
            p.setPen(QColor(110, 114, 120))
            p.setFont(QFont("Microsoft YaHei", 9))
            p.drawText(self.rect(), Qt.AlignCenter, "无姿态参考")
        p.end()


# ----------------------------------------------------------------------------
# 四旋翼姿态仿真
# ----------------------------------------------------------------------------

def _rot_body_to_world(p, roll_deg, pitch_deg, yaw_deg=0.0):
    """机体系 (x 前, y 右, z 下) -> 世界系 NED (x 北, y 东, z 下)。

    roll φ>0 右倾，pitch θ>0 抬头，yaw ψ>0 顺时针（自上而下看）。
    旋转顺序 R = Rz(ψ)·Ry(θ)·Rx(φ)。
    """
    x, y, z = p
    a = math.radians(roll_deg)
    y, z = math.cos(a) * y - math.sin(a) * z, math.sin(a) * y + math.cos(a) * z
    a = math.radians(pitch_deg)
    x, z = math.cos(a) * x + math.sin(a) * z, -math.sin(a) * x + math.cos(a) * z
    a = math.radians(yaw_deg)
    x, y = math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y
    return (x, y, z)


def _norm(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class QuadrotorView(QWidget):
    """四旋翼无人机姿态仿真视图（QPainter 透视投影 + 面片光影，无需 OpenGL）。

    X 型四旋翼：橙色点缀机臂为机头方向。set_attitude(roll, pitch) 单位为度，
    与人工地平仪接口一致；偏航未采集时固定为 0。
    """

    # 电机位置（机体系）：左前、右前、左后、右后；dir 为桨叶旋转方向
    MOTORS = (
        (0.95, -0.95, +1, True),
        (0.95, +0.95, -1, True),
        (-0.95, -0.95, -1, False),
        (-0.95, +0.95, +1, False),
    )
    GROUND_Z = 1.35
    SUN = _norm((-0.55, -0.40, -1.0))  # 指向太阳的方向（左上前方）

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 340)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._valid = False
        self.show_grid = True
        self.spin_props = True
        self.show_axes = True
        self._prop_angle = 0.0
        # 轨道相机：方位角/仰角/缩放，可用鼠标拖动旋转、滚轮缩放、双击复位
        self._cam_az = -144.0   # 度，默认位于机体左后上方
        self._cam_el = 27.0     # 度，仰角
        self._zoom = 1.0
        self._drag_pos = None
        self.setCursor(Qt.OpenHandCursor)
        self._update_camera()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_spin_tick)

    # ---- 对外接口 ----
    def set_attitude(self, roll_deg=None, pitch_deg=None, yaw_deg=0.0) -> None:
        if roll_deg is None or pitch_deg is None or not (
                math.isfinite(roll_deg) and math.isfinite(pitch_deg)):
            self._valid = False
        else:
            self._roll = float(roll_deg)
            self._pitch = float(pitch_deg)
            self._yaw = float(yaw_deg or 0.0)
            self._valid = True
        self._sync_timer()
        self.update()

    @property
    def attitude(self):
        return (self._roll, self._pitch, self._yaw) if self._valid else None

    def _sync_timer(self) -> None:
        if self._valid and self.spin_props and self.isVisible():
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def _on_spin_tick(self) -> None:
        self._prop_angle = (self._prop_angle + 0.85) % (2 * math.pi)
        self.update()

    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        self._sync_timer()

    def hideEvent(self, ev) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(ev)

    # ---- 相机与鼠标交互 ----
    def _update_camera(self) -> None:
        az, el = math.radians(self._cam_az), math.radians(self._cam_el)
        cam = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
               -math.sin(el))
        self._fwd = _norm(tuple(-c for c in cam))
        self._right = _norm(_cross(self._fwd, (0.0, 0.0, -1.0)))
        self._down = _cross(self._fwd, self._right)

    def reset_view(self) -> None:
        self._cam_az, self._cam_el, self._zoom = -144.0, 27.0, 1.0
        self._update_camera()
        self.update()

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.LeftButton:
            self._drag_pos = ev.pos()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if self._drag_pos is not None:
            d = ev.pos() - self._drag_pos
            self._drag_pos = ev.pos()
            self._cam_az += d.x() * 0.35
            self._cam_el = max(-70.0, min(85.0, self._cam_el + d.y() * 0.30))
            self._update_camera()
            self.update()
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        self._drag_pos = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev) -> None:  # noqa: N802
        self.reset_view()
        super().mouseDoubleClickEvent(ev)

    def wheelEvent(self, ev) -> None:  # noqa: N802
        steps = ev.angleDelta().y() / 120.0
        self._zoom = max(0.55, min(2.4, self._zoom * (1.12 ** steps)))
        self.update()
        ev.accept()

    # ---- 投影与光影 ----
    def _projector(self):
        w, h = self.width(), self.height()
        scale = min(w, h) * 0.335 * self._zoom
        cx, cy = w / 2.0, h / 2.0 - min(w, h) * 0.05

        def project(world):
            depth = _dot(world, self._fwd)
            f = 6.5 / (6.5 + depth)  # 轻微透视
            return QPointF(cx + _dot(world, self._right) * scale * f,
                           cy + _dot(world, self._down) * scale * f)

        return project

    def _body(self, p):
        return _rot_body_to_world(p, self._roll, self._pitch, self._yaw)

    def _shade(self, base, normal_world, alpha=255):
        f = 0.70 + 0.30 * max(0.0, _dot(_norm(normal_world), self.SUN))
        return QColor(min(255, int(base[0] * f)), min(255, int(base[1] * f)),
                      min(255, int(base[2] * f)), alpha)

    def _face(self, items, project, pts_body, base, alpha=255):
        """把一个面片加入待绘制列表（按深度排序后统一绘制）。"""
        world = [self._body(q) for q in pts_body]
        depth = sum(_dot(q, self._fwd) for q in world) / len(world)
        a, b, c = world[0], world[1], world[2]
        normal = _cross(tuple(b[i] - a[i] for i in range(3)),
                        tuple(c[i] - a[i] for i in range(3)))
        color = self._shade(base, normal, alpha)
        screen = [project(q) for q in world]
        items.append((depth, lambda p, s=screen, col=color: self._fill(p, s, col)))

    @staticmethod
    def _fill(p, screen, color):
        # 用同色描边封住面片接缝，避免抗锯齿透出背景形成条纹
        p.setPen(QPen(color, 1.1))
        p.setBrush(color)
        p.drawPolygon(QPolygonF(screen))

    # ---- 绘制 ----
    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self._draw_background(p)
        project = self._projector()

        if self.show_grid:
            self._draw_ground(p, project)
        if not self._valid:
            p.setPen(QColor(90, 100, 112))
            p.setFont(QFont("Microsoft YaHei", 12))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "无姿态数据\n请先加载离线数据或连接实机")
            p.end()
            return

        self._draw_shadow(p, project)
        items = []  # (depth, draw_fn)，远的先画
        self._build_body(items, project)
        for (mx, my, direction, front) in self.MOTORS:
            self._build_arm(items, project, mx, my, front)
            self._build_motor_prop(items, project, mx, my, direction, front)
        self._build_legs_gimbal(items, project)
        self._build_details(items, project)
        for _depth, fn in sorted(items, key=lambda it: -it[0]):
            fn(p)
        self._draw_nose_label(p, project)
        if self.show_axes:
            self._draw_axes(p, project)
        self._draw_overlay(p)
        self._draw_hint(p)
        p.end()

    def _draw_background(self, p) -> None:
        w, h = self.width(), self.height()
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(110, 172, 228))
        grad.setColorAt(0.45, QColor(178, 216, 242))
        grad.setColorAt(0.72, QColor(232, 240, 234))
        grad.setColorAt(1.0, QColor(214, 230, 205))
        p.fillRect(self.rect(), grad)
        # 太阳光晕
        sun = QPointF(w * 0.84, h * 0.13)
        glow = QRadialGradient(sun, min(w, h) * 0.42)
        glow.setColorAt(0.0, QColor(255, 246, 205, 235))
        glow.setColorAt(0.18, QColor(255, 240, 190, 120))
        glow.setColorAt(1.0, QColor(255, 240, 190, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawRect(self.rect())
        p.setBrush(QColor(255, 252, 230, 245))
        p.drawEllipse(sun, 17, 17)
        # 远山两层剪影
        for base_y, amp, color, phase in (
                (0.66, 0.075, QColor(150, 178, 196, 130), 0.7),
                (0.72, 0.055, QColor(122, 160, 150, 150), 2.4)):
            ridge = [QPointF(w * i / 40.0,
                             h * (base_y - amp * (0.55 + 0.45 * math.sin(i * 0.55 + phase))
                                  - amp * 0.35 * math.sin(i * 1.7 + phase * 2)))
                     for i in range(41)]
            p.setBrush(color)
            p.drawPolygon(QPolygonF(ridge + [QPointF(w, h), QPointF(0, h)]))
        # 云朵
        p.setBrush(QColor(255, 255, 255, 150))
        for (fx, fy, s) in ((0.16, 0.14, 1.0), (0.52, 0.08, 0.7), (0.70, 0.26, 0.55)):
            cx, cy = w * fx, h * fy
            for (dx, dy, rx, ry) in ((-46, 4, 42, 13), (-14, -6, 38, 17),
                                     (20, -3, 34, 14), (48, 5, 30, 11)):
                p.drawEllipse(QPointF(cx + dx * s, cy + dy * s), rx * s, ry * s)

    def _draw_axes(self, p, project) -> None:
        """机体系坐标轴：X 红（前）、Y 绿（右）、Z 蓝（下）。"""
        origin = project(self._body((0.0, 0.0, -0.05)))
        axes = (((1.55, 0.0, -0.05), QColor(224, 52, 44), "X 前"),
                ((0.0, 1.55, -0.05), QColor(28, 168, 84), "Y 右"),
                ((0.0, 0.0, 1.20), QColor(44, 104, 224), "Z 下"))
        p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        for tip_body, color, label in axes:
            tip = project(self._body(tip_body))
            for width, col in ((5.5, QColor(255, 255, 255, 165)), (3.0, color)):
                p.setPen(QPen(col, width, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(origin, tip)
            # 箭头
            d = tip - origin
            length = math.hypot(d.x(), d.y()) or 1.0
            ux, uy = d.x() / length, d.y() / length
            for sgn in (1, -1):
                wing = QPointF(tip.x() - ux * 13 - sgn * uy * 6,
                               tip.y() - uy * 13 + sgn * ux * 6)
                p.setPen(QPen(color, 3.0, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(tip, wing)
            p.setPen(color)
            p.drawText(tip + QPointF(7, -7), label)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(40, 48, 58))
        p.drawEllipse(origin, 3.5, 3.5)

    def _draw_hint(self, p) -> None:
        text = "拖动旋转视角 · 滚轮缩放 · 双击复位"
        p.setFont(QFont("Microsoft YaHei", 9))
        tw = p.fontMetrics().horizontalAdvance(text)
        x = self.width() - tw - 22
        y = self.height() - 34
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 150))
        p.drawRoundedRect(QRectF(x - 8, y - 4, tw + 16, 24), 7, 7)
        p.setPen(QColor(70, 82, 96))
        p.drawText(x, y + 12, text)

    def _draw_overlay(self, p) -> None:
        text = (f"滚转 φ = {self._roll:+.1f}°    俯仰 θ = {self._pitch:+.1f}°"
                f"    偏航 ψ = {self._yaw:+.1f}°")
        p.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        tw = p.fontMetrics().horizontalAdvance(text)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 185))
        p.drawRoundedRect(QRectF(10, 10, tw + 24, 30), 8, 8)
        p.setPen(QColor(38, 48, 60))
        p.drawText(22, 31, text)

    def _draw_ground(self, p, project) -> None:
        z = self.GROUND_Z
        corners = [project((x, y, z)) for x, y in
                   ((-2.6, -2.6), (2.6, -2.6), (2.6, 2.6), (-2.6, 2.6))]
        ys = [c.y() for c in corners]
        ggrad = QLinearGradient(0, min(ys), 0, max(ys))
        ggrad.setColorAt(0.0, QColor(206, 226, 198, 165))
        ggrad.setColorAt(1.0, QColor(168, 200, 162, 190))
        p.setPen(Qt.NoPen)
        p.setBrush(ggrad)
        p.drawPolygon(QPolygonF(corners))
        for i in range(-5, 6):
            v = i * 0.52
            alpha = 120 - abs(i) * 14
            p.setPen(QPen(QColor(130, 155, 135, alpha), 1))
            p.drawLine(project((-2.6, v, z)), project((2.6, v, z)))
            p.drawLine(project((v, -2.6, z)), project((v, 2.6, z)))
        # 地面机头方向箭头（世界 +x）
        a, b = project((0.0, 0.0, z)), project((1.9, 0.0, z))
        p.setPen(QPen(QColor(224, 92, 32, 200), 2.2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(a, b)
        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        p.setPen(QColor(196, 74, 24))
        p.drawText(b + QPointF(5, 4), "机头方向")

    def _draw_shadow(self, p, project) -> None:
        pts = []
        for (mx, my, _d, _f) in self.MOTORS:
            wx, wy, _wz = self._body((mx, my, 0.0))
            pts.append(project((wx, wy, self.GROUND_Z)))
        cx = sum(q.x() for q in pts) / len(pts)
        cy = sum(q.y() for q in pts) / len(pts)
        pts.sort(key=lambda q: math.atan2(q.y() - cy, q.x() - cx))
        # 多层半透明实现柔和边缘
        for grow, alpha in ((1.16, 26), (1.08, 38), (1.0, 52)):
            grown = [QPointF(cx + (q.x() - cx) * grow, cy + (q.y() - cy) * grow)
                     for q in pts]
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(52, 66, 56, alpha))
            p.drawPolygon(QPolygonF(grown))

    # ---- 机身：沿 x 轴的流线型截面 ----
    def _build_body(self, items, project) -> None:
        stations = [  # (x, 半宽, 半高, z 中心)
            (-0.62, 0.07, 0.05, 0.03),
            (-0.50, 0.24, 0.12, 0.01),
            (-0.24, 0.34, 0.17, -0.01),
            (0.08, 0.37, 0.185, -0.01),
            (0.36, 0.32, 0.16, 0.00),
            (0.58, 0.21, 0.11, 0.02),
            (0.72, 0.06, 0.045, 0.045),
        ]
        seg = 40
        rings = []
        for (x, hw, hh, zc) in stations:
            ring = []
            for i in range(seg):
                a = 2 * math.pi * i / seg
                y = hw * math.cos(a)
                zz = hh * math.sin(a)
                if zz > 0:
                    zz *= 0.72  # 底面压平
                ring.append((x, y, zc + zz))
            rings.append(ring)
        pearl = (238, 242, 246)
        belly = (88, 98, 112)
        for s in range(len(rings) - 1):
            for i in range(seg):
                j = (i + 1) % seg
                quad = [rings[s][i], rings[s][j], rings[s + 1][j], rings[s + 1][i]]
                top = quad[0][2] < 0.02 and quad[2][2] < 0.02
                self._face(items, project, quad, pearl if top else belly)
        # 机头橙色饰条（沿顶面中线）
        stripe = [(x, 0.0, zc - hh - 0.004) for (x, _hw, hh, zc) in stations[1:-1]]
        depth = _dot(self._body((0.1, 0, -0.2)), self._fwd)
        screen = [project(self._body(q)) for q in stripe]

        def draw_stripe(p, s=screen):
            p.setPen(QPen(QColor(240, 110, 30), 5, Qt.SolidLine, Qt.RoundCap))
            for a, b in zip(s, s[1:]):
                p.drawLine(a, b)
        items.append((depth - 0.01, draw_stripe))
    # ---- 机臂：锥形碳纤维臂 ----
    def _build_arm(self, items, project, mx, my, front) -> None:
        u_len = math.hypot(mx, my)
        ux, uy = mx / u_len, my / u_len
        vx, vy = -uy, ux  # 水平垂向
        root = (ux * 0.30, uy * 0.30)
        tip = (mx - ux * 0.05, my - uy * 0.05)
        carbon = (42, 47, 55)
        for (cx0, cy0, w0, cx1, cy1, w1, z_top, z_bot) in (
                (root[0], root[1], 0.085, tip[0], tip[1], 0.055, -0.045, 0.045),):
            top = [(cx0 + vx * w0, cy0 + vy * w0, z_top),
                   (cx0 - vx * w0, cy0 - vy * w0, z_top),
                   (cx1 - vx * w1, cy1 - vy * w1, z_top),
                   (cx1 + vx * w1, cy1 + vy * w1, z_top)]
            bot = [(x, y, z_bot) for (x, y, _z) in top]
            self._face(items, project, top, (62, 68, 78))
            for i in range(4):
                j = (i + 1) % 4
                self._face(items, project,
                           [top[i], top[j], bot[j], bot[i]], carbon)
        # 碳纤维编织纹：沿机臂的横向细纹
        for k in range(1, 8):
            f = k / 8.0
            cxk = root[0] + (tip[0] - root[0]) * f
            cyk = root[1] + (tip[1] - root[1]) * f
            wk = 0.085 + (0.055 - 0.085) * f
            seg_pts = [(cxk + vx * wk, cyk + vy * wk, -0.047),
                       (cxk - vx * wk, cyk - vy * wk, -0.047)]
            screen = [project(self._body(q)) for q in seg_pts]
            depth = _dot(self._body((cxk, cyk, -0.05)), self._fwd)
            items.append((depth - 0.005,
                          lambda p, sc=screen: (p.setPen(QPen(
                              QColor(150, 160, 175, 60), 1.4)),
                              p.drawLine(sc[0], sc[1]))))
        if front:
            # 前机臂橙色识别带
            bx, by = mx - ux * 0.30, my - uy * 0.30
            band = [(bx + vx * 0.062, by + vy * 0.062, -0.048),
                    (bx - vx * 0.062, by - vy * 0.062, -0.048),
                    (bx - ux * 0.20 - vx * 0.072, by - uy * 0.20 - vy * 0.072, -0.048),
                    (bx - ux * 0.20 + vx * 0.072, by - uy * 0.20 + vy * 0.072, -0.048)]
            self._face(items, project, band, (240, 110, 30))

    # ---- 电机与螺旋桨 ----
    def _build_motor_prop(self, items, project, mx, my, direction, front) -> None:
        seg = 14
        r_m, z_top, z_bot = 0.085, -0.13, 0.05
        top_ring = [(mx + r_m * math.cos(2 * math.pi * i / seg),
                     my + r_m * math.sin(2 * math.pi * i / seg), z_top)
                    for i in range(seg)]
        bot_ring = [(x, y, z_bot) for (x, y, _z) in top_ring]
        for i in range(seg):
            j = (i + 1) % seg
            self._face(items, project,
                       [top_ring[i], top_ring[j], bot_ring[j], bot_ring[i]],
                       (70, 76, 86))
        self._face(items, project, top_ring, (36, 40, 48))
        # 电机散热鳍竖纹
        for i in range(0, seg, 1):
            a = 2 * math.pi * i / seg
            fx, fy = mx + (r_m + 0.003) * math.cos(a), my + (r_m + 0.003) * math.sin(a)
            sc = [project(self._body((fx, fy, z_top + 0.025))),
                  project(self._body((fx, fy, z_bot - 0.02)))]
            depth = _dot(self._body((fx, fy, 0.0)), self._fwd)
            items.append((depth - 0.004,
                          lambda p, sc=sc: (p.setPen(QPen(
                              QColor(190, 200, 214, 90), 1.3)),
                              p.drawLine(sc[0], sc[1]))))

        hub = (mx, my, -0.155)
        hub_screen = project(self._body(hub))
        hub_depth = _dot(self._body(hub), self._fwd)

        def draw_prop(p, mx=mx, my=my, direction=direction,
                      hub_screen=hub_screen):
            # 桨盘：径向渐变半透明
            disc = [project(self._body(
                (mx + 0.54 * math.cos(2 * math.pi * i / 36),
                 my + 0.54 * math.sin(2 * math.pi * i / 36), -0.155)))
                for i in range(36)]
            grad = QRadialGradient(hub_screen, 0.54 * min(self.width(), self.height()) * 0.335 * self._zoom)
            grad.setColorAt(0.0, QColor(120, 132, 146, 10))
            grad.setColorAt(0.82, QColor(120, 132, 146, 34))
            grad.setColorAt(1.0, QColor(100, 112, 128, 64))
            p.setPen(QPen(QColor(90, 102, 118, 70), 1))
            p.setBrush(grad)
            p.drawPolygon(QPolygonF(disc))
            # 桨叶（含运动模糊残影）
            base_ang = self._prop_angle * direction + (0.6 if front else 0.0)
            for ghost, alpha in ((0.55, 36), (0.28, 70), (0.0, 225)):
                for k in (0, math.pi):
                    a = base_ang - ghost * direction + k
                    ca, sa = math.cos(a), math.sin(a)
                    # 桨叶轮廓：根部窄、中部宽、尖端收圆，带后掠
                    outline = []
                    for (rad, wid, sweep) in ((0.07, 0.020, 0.0), (0.22, 0.052, 0.018),
                                              (0.40, 0.058, 0.045), (0.52, 0.026, 0.075),
                                              (0.545, 0.0, 0.085)):
                        outline.append((mx + rad * ca - (wid + sweep) * sa,
                                        my + rad * sa + (wid + sweep) * ca, -0.155))
                    for (rad, wid, sweep) in ((0.52, -0.026, 0.075), (0.40, -0.050, 0.045),
                                              (0.22, -0.044, 0.018), (0.07, -0.020, 0.0)):
                        outline.append((mx + rad * ca - (wid + sweep) * sa,
                                        my + rad * sa + (wid + sweep) * ca, -0.155))
                    pts = [project(self._body(q)) for q in outline]
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(34, 39, 47, alpha))
                    p.drawPolygon(QPolygonF(pts))
                    if ghost == 0.0:
                        # 桨尖橙色标记
                        tip = project(self._body(
                            (mx + 0.50 * ca - 0.07 * sa, my + 0.50 * sa + 0.07 * ca, -0.155)))
                        p.setBrush(QColor(240, 110, 30, 235))
                        p.drawEllipse(tip, 3.2, 3.2)
            # 桨毂整流罩（锥形）+ 金色桨毂
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(52, 58, 68, 240))
            p.drawPolygon(QPolygonF([
                hub_screen + QPointF(-6.5, 1.5), hub_screen + QPointF(6.5, 1.5),
                hub_screen + QPointF(0, -10.5)]))
            p.setBrush(QColor(245, 176, 48))
            p.drawEllipse(hub_screen, 5.0, 5.0)
            p.setBrush(QColor(255, 225, 160))
            p.drawEllipse(hub_screen + QPointF(-1.6, -1.6), 2.0, 2.0)
            # 航行灯：左红右绿
            led = project(self._body((mx, my, 0.075)))
            p.setBrush(QColor(232, 44, 44) if my < 0 else QColor(36, 198, 92))
            p.drawEllipse(led, 3.8, 3.8)
        items.append((hub_depth - 0.02, draw_prop))

    # ---- 脚架与云台相机 ----
    def _build_legs_gimbal(self, items, project) -> None:
        def draw_legs(p):
            p.setPen(QPen(QColor(52, 58, 68), 4.5, Qt.SolidLine, Qt.RoundCap))
            for sy in (-0.30, 0.30):
                for sx in (0.36, -0.36):
                    p.drawLine(project(self._body((sx * 0.8, sy * 0.8, 0.10))),
                               project(self._body((sx, sy, 0.50))))
                    joint = project(self._body((sx, sy, 0.50)))
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(70, 78, 90))
                    p.drawEllipse(joint, 4.2, 4.2)
                    p.setPen(QPen(QColor(52, 58, 68), 4.5, Qt.SolidLine, Qt.RoundCap))
                # 滑橇 + 两端上翘
                p.drawLine(project(self._body((0.56, sy, 0.50))),
                           project(self._body((-0.56, sy, 0.50))))
                p.drawLine(project(self._body((0.56, sy, 0.50))),
                           project(self._body((0.68, sy, 0.42))))
                p.drawLine(project(self._body((-0.56, sy, 0.50))),
                           project(self._body((-0.68, sy, 0.42))))
            # 云台支架双臂
            p.setPen(QPen(QColor(44, 50, 60), 4.0, Qt.SolidLine, Qt.RoundCap))
            for sy in (-0.13, 0.13):
                p.drawLine(project(self._body((0.40, sy, 0.13))),
                           project(self._body((0.50, sy * 0.92, 0.24))))
        depth = _dot(self._body((0, 0, 0.5)), self._fwd)
        items.append((depth, draw_legs))

        # 云台相机球（机头下方）
        center = (0.50, 0.0, 0.24)
        c_screen = project(self._body(center))
        lens = project(self._body((0.60, 0.0, 0.27)))
        scale = min(self.width(), self.height()) * 0.335 * self._zoom

        def draw_gimbal(p, c=c_screen, lens=lens, r=0.115 * scale):
            grad = QRadialGradient(c + QPointF(-r * 0.35, -r * 0.35), r * 1.5)
            grad.setColorAt(0.0, QColor(120, 132, 148))
            grad.setColorAt(1.0, QColor(34, 40, 50))
            p.setPen(Qt.NoPen)
            p.setBrush(grad)
            p.drawEllipse(c, r, r)
            p.setBrush(QColor(18, 34, 58))
            p.drawEllipse(lens, r * 0.42, r * 0.42)
            p.setPen(QPen(QColor(150, 170, 195, 200), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(lens, r * 0.52, r * 0.52)
            p.setBrush(QColor(140, 200, 255, 200))
            p.drawEllipse(lens + QPointF(-r * 0.14, -r * 0.14), r * 0.15, r * 0.15)
        items.append((_dot(self._body(center), self._fwd) - 0.01, draw_gimbal))


    def _build_details(self, items, project) -> None:
        """机身细节：分缝线、电池仓、散热孔、前视传感器、尾灯、天线。"""
        def seg(a, b, color, width=1.4):
            sc = [project(self._body(a)), project(self._body(b))]
            depth = _dot(self._body(tuple((a[i] + b[i]) / 2 for i in range(3))),
                         self._fwd)
            items.append((depth - 0.006,
                          lambda p, sc=sc, c=color, w=width: (
                              p.setPen(QPen(c, w, Qt.SolidLine, Qt.RoundCap)),
                              p.drawLine(sc[0], sc[1]))))

        def dot(center, r_px, color):
            sc = project(self._body(center))
            depth = _dot(self._body(center), self._fwd)
            items.append((depth - 0.008,
                          lambda p, sc=sc, r=r_px, c=color: (
                              p.setPen(Qt.NoPen), p.setBrush(c),
                              p.drawEllipse(sc, r, r))))

        seam = QColor(90, 102, 118, 110)
        # 机身横向分缝线（两道截面环）
        for (x, hw, hh, zc) in ((-0.24, 0.345, 0.175, -0.01),
                                (0.36, 0.325, 0.165, 0.0)):
            pts = []
            for i in range(41):
                a = 2 * math.pi * i / 40
                zz = hh * math.sin(a)
                if zz > 0:
                    zz *= 0.72
                pts.append((x, hw * math.cos(a), zc + zz))
            for a, b in zip(pts, pts[1:]):
                seg(a, b, seam, 1.2)
        # 电池仓盖轮廓（顶部后段）
        batt = [(-0.50, -0.15, -0.125), (-0.20, -0.19, -0.17),
                (-0.20, 0.19, -0.17), (-0.50, 0.15, -0.125)]
        for a, b in zip(batt, batt[1:] + batt[:1]):
            seg(a, b, seam, 1.3)
        # 顶部高光带（模拟壳体反光）
        hl = [(-0.45, -0.14, -0.115), (-0.15, -0.17, -0.165),
              (0.20, -0.16, -0.17), (0.48, -0.10, -0.115)]
        for a, b in zip(hl, hl[1:]):
            seg(a, b, QColor(255, 255, 255, 130), 5.0)
        # 两侧散热孔
        for sy in (-1, 1):
            for k in range(3):
                z = -0.03 + k * 0.055
                seg((-0.02, sy * 0.368, z), (0.16, sy * 0.352, z + 0.02),
                    QColor(70, 80, 95, 150), 2.2)
        # 前视避障传感器（双目）+ 中央测距窗
        for sy in (-0.11, 0.11):
            dot((0.645, sy, 0.03), 7.5, QColor(30, 36, 46, 245))
            dot((0.665, sy, 0.03), 3.2, QColor(90, 160, 235, 245))
        dot((0.685, 0.0, 0.10), 4.5, QColor(30, 36, 46, 245))
        # 尾部状态灯带
        seg((-0.62, -0.07, 0.045), (-0.62, 0.07, 0.045),
            QColor(64, 224, 208, 235), 3.6)
        # 后脚架天线
        for sy in (-0.30, 0.30):
            seg((-0.42, sy, 0.34), (-0.56, sy * 1.12, 0.66),
                QColor(44, 50, 60, 235), 2.6)
            dot((-0.56, sy * 1.12, 0.66), 2.6, QColor(44, 50, 60, 235))

    def _draw_nose_label(self, p, project) -> None:
        nose = project(self._body((0.78, 0.0, -0.02)))
        label_pos = nose + QPointF(-16, -26)
        p.setPen(QPen(QColor(196, 74, 24, 170), 1.4))
        p.drawLine(nose, label_pos + QPointF(14, 14))
        p.setPen(QColor(196, 74, 24))
        p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        p.drawText(label_pos, "机头")


class QuadrotorWindow(QWidget):
    """四旋翼姿态仿真独立窗口：可选择驱动姿态的数据源。"""

    SOURCES = (
        ("px4", "PX4 参考"),
        ("cf", "互补滤波 CF"),
        ("kf", "卡尔曼滤波 KF"),
        ("adcf", "自适应互补 A-CF"),
        ("gyro", "陀螺积分"),
        ("acc", "加速度计解算"),
    )

    def __init__(self, on_source_changed=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("四旋翼姿态仿真 — AttitudeLab GCS")
        self.resize(760, 600)
        self.setMinimumSize(520, 440)
        self._on_source_changed = on_source_changed
        self._force_close = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        bar.addWidget(QLabel("驱动姿态："))
        self.source_combo = QComboBox()
        for key, label in self.SOURCES:
            self.source_combo.addItem(label, key)
        self.source_combo.setToolTip("选择用哪一路姿态结果驱动四旋翼模型")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        bar.addWidget(self.source_combo)
        self.grid_chk = QCheckBox("地面网格")
        self.grid_chk.setChecked(True)
        self.grid_chk.toggled.connect(self._grid_toggled)
        bar.addWidget(self.grid_chk)
        self.spin_chk = QCheckBox("螺旋桨转动")
        self.spin_chk.setChecked(True)
        self.spin_chk.toggled.connect(self._spin_toggled)
        bar.addWidget(self.spin_chk)
        self.axes_chk = QCheckBox("坐标轴 XYZ")
        self.axes_chk.setChecked(True)
        self.axes_chk.setToolTip("显示机体系坐标轴：X 红（前）、Y 绿（右）、Z 蓝（下）")
        self.axes_chk.toggled.connect(self._axes_toggled)
        bar.addWidget(self.axes_chk)
        self.reset_view_btn = QPushButton("复位视角")
        self.reset_view_btn.clicked.connect(lambda: self.view.reset_view())
        bar.addWidget(self.reset_view_btn)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.value_label = QLabel("φ —    θ —    ψ —")
        self.value_label.setStyleSheet("color: #333; font-weight: bold;")
        lay.addWidget(self.value_label)

        self.view = QuadrotorView()
        lay.addWidget(self.view, stretch=1)
        note = QLabel("鼠标拖动可自由旋转视角，滚轮缩放，双击复位。机头有橙色饰条与标记，前机臂带橙色识别带；离线回放播放、拖动进度或实机采集时模型同步转动。"
                      "偏航角为相对数据起始方向的角度（无磁罗盘时长时间会漂移）；"
                      "无偏航数据的旧文件/课程数据偏航保持 0°。")
        note.setStyleSheet("color: #666;")
        note.setWordWrap(True)
        lay.addWidget(note)

    @property
    def source_key(self) -> str:
        return str(self.source_combo.currentData())

    def set_attitude(self, roll_deg, pitch_deg, source_label: str = "",
                     yaw_deg: float = 0.0) -> None:
        self.view.set_attitude(roll_deg, pitch_deg, yaw_deg)
        if roll_deg is None or pitch_deg is None:
            self.value_label.setText("φ —    θ —    ψ —")
        else:
            suffix = f"（{source_label}）" if source_label else ""
            self.value_label.setText(
                f"φ {roll_deg:+.1f}°    θ {pitch_deg:+.1f}°    "
                f"ψ {yaw_deg:+.1f}°{suffix}")

    def _source_changed(self, _idx) -> None:
        if self._on_source_changed is not None:
            self._on_source_changed()

    def _grid_toggled(self, checked) -> None:
        self.view.show_grid = bool(checked)
        self.view.update()

    def _axes_toggled(self, checked: bool) -> None:
        self.view.show_axes = checked
        self.view.update()

    def _spin_toggled(self, checked) -> None:
        self.view.spin_props = bool(checked)
        self.view._sync_timer()
        self.view.update()

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self._force_close:
            super().closeEvent(ev)
        else:
            ev.ignore()
            self.hide()
