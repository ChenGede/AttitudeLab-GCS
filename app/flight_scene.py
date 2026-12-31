"""HITL 飞行场景窗口：测试地图 + 四旋翼模型 + 跟随/自由/俯瞰相机。

数据来自 HilWorker.sig_sim_state（位置 NED、速度、欧拉角、电机量、解锁状态）。
纯 QPainter 软件渲染：多边形深度排序，无 OpenGL 依赖。
世界系 NED（x北 y东 z下），地面 z=0；渲染时转到相机系做透视投影。

性能优化（2026-12-29）：
- 四旋翼静态几何体预编译为顶点数组，每帧一次矩阵变换 + 向量化投影，按面深度排序绘制；
  机身细节在远距离（俯瞰）自动 LOD 裁剪。
- 地面网格线、飞行轨迹全部向量化裁剪/投影，网格线合并为一次 drawLines 调用。
- 画笔/画刷/字体预创建并复用，避免每帧构造上百个 QColor/QPen/QBrush/QFont。
- 帧定时器改用自适应间隔：按实测绘制耗时在 8~33 ms 间调节，仅窗口可见时运行。
"""
from __future__ import annotations

import math
import time
from typing import List

import numpy as np
from PyQt5.QtCore import QLineF, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton,
                             QVBoxLayout, QWidget)

Vec = np.ndarray

# 地面网格参数
GRID_HALF = 200.0
GRID_STEP = 10.0
NEAR_Z = 0.5          # 近平面（相机系 z 前向）
FAR_Z = 160.0         # 网格远平面（避免投影到极大坐标拖慢光栅化）


def _rot(roll: float, pitch: float, yaw: float) -> Vec:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], float)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], float)
    return Rz @ Ry @ Rx


def _shade(color: QColor, k: float) -> QColor:
    return QColor(min(255, int(color.red() * k)), min(255, int(color.green() * k)),
                  min(255, int(color.blue() * k)), color.alpha())


class FlightSceneView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(720, 480)
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.euler = (0.0, 0.0, 0.0)
        self.motor = (0.0, 0.0, 0.0, 0.0)
        self.armed = False
        self.on_ground = True
        self.cam_mode = "chase"          # chase / fpv / orbit / top
        self.cam_dist = 8.0
        self.orbit_az = math.radians(-140)
        self.orbit_el = math.radians(24)
        self._drag = None
        self._prop_angle = 0.0
        self.trail: List[Vec] = []
        self.show_trail = True
        self._fps = 0
        self._paint_ema_ms = 0.0
        self._interval_ms = 16
        self._interval_checked = 0.0

        # 预创建画笔/画刷/字体，绘制时复用
        self._font_hud = QFont("Microsoft YaHei", 11)
        self._font_compass = QFont("Microsoft YaHei", 10, QFont.Bold)
        self._font_hint = QFont("Microsoft YaHei", 9)
        self._grid_pen = QPen(QColor(255, 255, 255, 90), 1)
        self._trail_pen = QPen(QColor(255, 120, 40, 200), 2)
        self._cross_pen = QPen(QColor(255, 255, 255, 220), 2)
        self._shadow_brush = QColor(20, 40, 20)
        self._disc_brush = QBrush(QColor(200, 212, 224, 46))
        self._nav_brushes = (QBrush(QColor(255, 60, 60)), QBrush(QColor(60, 255, 110)))
        self._hud_bg = QColor(15, 25, 40, 165)
        self._compass_bg = QColor(15, 25, 40, 140)
        self._hud_fg = QColor(240, 246, 252)
        self._hud_armed = QColor(120, 255, 150)
        self._hud_disarmed = QColor(255, 210, 120)
        self._compass_pen = QPen(QColor(255, 90, 90), 2.5)
        self._hint_color = QColor(30, 45, 65, 200)

        self._build_static()
        self._build_quad_geometry()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._tick)

    # ---------------- 显示/隐藏：仅可见时驱动重绘 ----------------
    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        self._reset_fps()
        self._timer.start(self._interval_ms)

    def hideEvent(self, ev) -> None:  # noqa: N802
        super().hideEvent(ev)
        self._timer.stop()

    def _reset_fps(self) -> None:
        self._fc = 0
        self._ft = time.perf_counter()
        self._fps = 0

    # ---------------- 静态地图 ----------------
    def _build_static(self) -> None:
        """把地图静态几何预编译成顶点/面片数组，绘制时向量化投影。"""
        verts, faces, colors = [], [], []

        def add(pts, color):
            idx = []
            for pt in pts:
                idx.append(len(verts))
                verts.append(pt)
            faces.append(tuple(idx))
            colors.append(color)

        add([(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0)],
            QColor(126, 184, 108))
        add([(7.5 * math.cos(a), 7.5 * math.sin(a), -0.05)
             for a in np.linspace(0, 2 * math.pi, 28)], QColor(70, 74, 80))
        for i in range(28):
            a0, a1 = 2 * math.pi * i / 28, 2 * math.pi * (i + 1) / 28
            add([(6.6 * math.cos(a0), 6.6 * math.sin(a0), -0.06),
                 (6.6 * math.cos(a1), 6.6 * math.sin(a1), -0.06),
                 (6.1 * math.cos(a1), 6.1 * math.sin(a1), -0.06),
                 (6.1 * math.cos(a0), 6.1 * math.sin(a0), -0.06)], QColor(245, 200, 60))
        for pts in ([(-1.6, -1.1, -0.06), (-0.9, -1.1, -0.06), (-0.9, 1.1, -0.06), (-1.6, 1.1, -0.06)],
                    [(0.9, -1.1, -0.06), (1.6, -1.1, -0.06), (1.6, 1.1, -0.06), (0.9, 1.1, -0.06)],
                    [(-0.9, -0.35, -0.06), (0.9, -0.35, -0.06), (0.9, 0.35, -0.06), (-0.9, 0.35, -0.06)]):
            add(pts, QColor(240, 244, 248))

        self._verts = np.array(verts, float)
        self._faces = faces
        self._face_brushes = [QBrush(c) for c in colors]
        # 面片中心（距离剔除用）
        self._face_centers = np.array(
            [self._verts[list(idx)].mean(axis=0) for idx in faces])

        # 地面网格线端点 (2N,3)：前 N 条为起点，后 N 条为终点
        gaps = np.arange(-GRID_HALF, GRID_HALF + 0.1, GRID_STEP)
        a, b = [], []
        for g in gaps:
            a.append((g, -GRID_HALF, -0.01))
            b.append((g, GRID_HALF, -0.01))
            a.append((-GRID_HALF, g, -0.01))
            b.append((GRID_HALF, g, -0.01))
        self._grid_pts = np.vstack([np.array(a, float), np.array(b, float)])
        self._grid_n = len(a)

    # ---------------- 四旋翼模型几何（机体系，预编译） ----------------
    def _build_quad_geometry(self) -> None:
        verts: List[Vec] = []
        faces = []   # (顶点下标元组, QBrush, QPen, 是否细节)

        def face(pts, color, detail=False):
            i0 = len(verts)
            for pt in pts:
                verts.append(np.asarray(pt, float))
            idx = tuple(range(i0, len(verts)))
            faces.append((idx, QBrush(color), QPen(_shade(color, 0.88), 0.6), detail))

        body_col = QColor(244, 246, 248)
        orange = QColor(245, 124, 32)
        dark = QColor(52, 56, 64)

        # ---- 机身放样：沿 x 的截面（x, 半宽, 顶高, 底深）----
        sections = [(-0.20, 0.045, 0.030, 0.035), (-0.13, 0.085, 0.055, 0.055),
                    (-0.02, 0.105, 0.070, 0.065), (0.09, 0.095, 0.062, 0.058),
                    (0.17, 0.062, 0.045, 0.042), (0.22, 0.020, 0.022, 0.020)]
        rings = []
        for (x, hw, ht, hb) in sections:
            ring = []
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                y = hw * math.sin(a)
                z = -ht * math.cos(a) if math.cos(a) > 0 else -hb * math.cos(a)
                ring.append(np.array([x, y, z]))
            rings.append(ring)
        for i in range(len(rings) - 1):
            for j in range(12):
                k = (j + 1) % 12
                # 上表面亮、侧面中、下表面暗
                ang = 2 * math.pi * j / 12
                light = 0.82 + 0.30 * max(0.0, math.cos(ang))
                face([rings[i][j], rings[i + 1][j], rings[i + 1][k], rings[i][k]],
                     _shade(body_col, light))
        face(rings[0], _shade(body_col, 0.9))
        face(rings[-1], orange)                          # 机头橙色端盖
        # 顶部橙色饰条
        face([(-0.16, -0.022, -0.058), (0.16, -0.022, -0.052),
              (0.16, 0.022, -0.052), (-0.16, 0.022, -0.058)], orange, detail=True)
        # 电池仓盖轮廓
        face([(-0.15, -0.055, -0.060), (-0.02, -0.055, -0.072),
              (-0.02, 0.055, -0.072), (-0.15, 0.055, -0.060)],
             _shade(body_col, 0.94), detail=True)

        d = 0.45 / 2 / math.sqrt(2)
        motors = [np.array([d, d, 0.0]), np.array([-d, -d, 0.0]),
                  np.array([d, -d, 0.0]), np.array([-d, d, 0.0])]
        arm_col = QColor(52, 56, 64)
        for i, mb in enumerate(motors):
            # 锥形机臂：根部粗、端部细的四棱柱
            direction = mb / np.linalg.norm(mb)
            side = np.array([-direction[1], direction[0], 0.0])
            root = direction * 0.07
            tip = mb - direction * 0.015
            corners0 = [root + side * 0.030 + np.array([0, 0, -0.020]),
                        root - side * 0.030 + np.array([0, 0, -0.020]),
                        root - side * 0.030 + np.array([0, 0, 0.020]),
                        root + side * 0.030 + np.array([0, 0, 0.020])]
            corners1 = [tip + side * 0.016 + np.array([0, 0, -0.012]),
                        tip - side * 0.016 + np.array([0, 0, -0.012]),
                        tip - side * 0.016 + np.array([0, 0, 0.012]),
                        tip + side * 0.016 + np.array([0, 0, 0.012])]
            for j in range(4):
                k = (j + 1) % 4
                light = 1.15 if j == 0 else 0.85 if j == 2 else 1.0
                face([corners0[j], corners1[j], corners1[k], corners0[k]],
                     _shade(arm_col, light))
            # 前机臂橙色识别带
            if i in (0, 2):
                mid = direction * (np.linalg.norm(mb) * 0.62)
                band = [mid + side * 0.021 + np.array([0, 0, -0.016]),
                        mid - side * 0.021 + np.array([0, 0, -0.016]),
                        mid - side * 0.021 + np.array([0, 0, 0.016]),
                        mid + side * 0.021 + np.array([0, 0, 0.016])]
                face(band, orange, detail=True)
            # 电机：圆柱（10 边形棱柱）+ 金色桨毂
            top_ring = None
            for (zc, rad, col) in [(-0.030, 0.026, QColor(70, 76, 86)),
                                   (0.012, 0.026, QColor(52, 56, 64))]:
                ring = [mb + np.array([rad * math.cos(a), rad * math.sin(a), zc])
                        for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
                if zc < 0:
                    top_ring = ring
                    face(ring, _shade(col, 1.15))
                else:
                    for j in range(10):
                        k = (j + 1) % 10
                        face([top_ring[j], top_ring[k], ring[k], ring[j]],
                             _shade(col, 0.85 + 0.3 * abs(math.sin(math.pi * j / 10))),
                             detail=True)
            hub = [mb + np.array([0.014 * math.cos(a), 0.014 * math.sin(a), -0.045])
                   for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
            face(hub, QColor(212, 160, 60), detail=True)

        # 云台相机（机头下方）
        for (zc, rad, col) in [(0.045, 0.030, QColor(60, 64, 72)),
                               (0.105, 0.030, QColor(45, 48, 55))]:
            ring = [np.array([0.15 + rad * math.cos(a), rad * math.sin(a), zc])
                    for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
            if zc < 0.06:
                gim_top = ring
            else:
                for j in range(10):
                    k = (j + 1) % 10
                    face([gim_top[j], gim_top[k], ring[k], ring[j]], col, detail=True)
                face(ring, QColor(30, 34, 44), detail=True)
        lens = [np.array([0.185, 0.016 * math.sin(a), 0.075 + 0.016 * math.cos(a)])
                for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
        face(lens, QColor(40, 90, 160), detail=True)
        # 脚架滑橇
        for sy in (-1, 1):
            for sx in (-1, 1):
                top = np.array([sx * 0.10, sy * 0.075, 0.05])
                bot = np.array([sx * 0.13, sy * 0.11, 0.17])
                w = 0.008
                face([top + np.array([w, 0, 0]), top - np.array([w, 0, 0]),
                      bot - np.array([w, 0, 0]), bot + np.array([w, 0, 0])],
                     QColor(70, 74, 82), detail=True)
            skid = [np.array([-0.19, sy * 0.11, 0.155]), np.array([0.19, sy * 0.11, 0.155]),
                    np.array([0.19, sy * 0.11, 0.175]), np.array([-0.19, sy * 0.11, 0.175])]
            face(skid, dark, detail=True)
        # 尾部青色状态灯带
        face([(-0.205, -0.035, -0.01), (-0.205, 0.035, -0.01),
              (-0.205, 0.035, 0.015), (-0.205, -0.035, 0.015)],
             QColor(60, 220, 220), detail=True)

        self._q_verts = np.array(verts, float)
        self._q_faces = faces
        self._motors = motors
        self._q_nverts = len(verts)

        # ---- 螺旋桨模板（机体系，绕 z 轴旋转）：两片后掠桨叶 + 橙色桨尖 ----
        pv = []
        pf = []

        def pface(pts, color):
            i0 = len(pv)
            for pt in pts:
                pv.append(np.asarray(pt, float))
            idx = tuple(range(i0, len(pv)))
            pf.append((idx, QBrush(color), QPen(_shade(color, 0.88), 0.6)))

        for sgn in (1, -1):
            a = 0.0 if sgn > 0 else math.pi
            dirv = np.array([math.cos(a), math.sin(a), 0.0])
            perp = np.array([-math.sin(a), math.cos(a), 0.0])
            root_p = dirv * 0.02 + np.array([0, 0, -0.042])
            mid_p = dirv * 0.085 + perp * 0.012 + np.array([0, 0, -0.045])
            tip_p = dirv * 0.135 + perp * 0.030 + np.array([0, 0, -0.048])
            pface([root_p + perp * 0.011, mid_p + perp * 0.013, tip_p,
                   mid_p - perp * 0.006, root_p - perp * 0.011],
                  QColor(38, 40, 46, 235))
            pface([mid_p + perp * 0.010, tip_p, mid_p - perp * 0.004],
                  QColor(245, 124, 32, 235))
        self._p_verts = np.array(pv, float)
        self._p_faces = pf
        self._p_nverts = len(pv)
        # 面片下标数组（深度排序时按数组取值）
        self._q_face_idx = [np.array(f[0], int) for f in faces]
        self._q_face_count = len(faces)
        self._p_face_idx = [np.array(f[0], int) for f in pf]
        # 细节面片最小绘制阈值：机身 1 m 在屏幕上的像素跨度低于该值时跳过细节
        self._detail_px = 14.0

    def set_state(self, st: dict) -> None:
        self.pos = np.array(st["pos"], float)
        self.vel = np.array(st["vel"], float)
        self.euler = tuple(st["euler"])
        self.motor = tuple(st["motor"])
        self.armed = bool(st["armed"])
        self.on_ground = bool(st["on_ground"])
        if not self.trail or np.linalg.norm(self.pos - self.trail[-1]) > 0.8:
            self.trail.append(self.pos.copy())
            if len(self.trail) > 600:
                self.trail.pop(0)

    def reset_trail(self) -> None:
        self.trail.clear()

    def _tick(self) -> None:
        self._prop_angle = (self._prop_angle + 2.2 * (0.2 + max(self.motor))) % (2 * math.pi)
        # 自适应帧间隔：按实测绘制耗时在 8~33 ms 调节，约每 0.5 s 评估一次
        now = time.perf_counter()
        if now - self._interval_checked > 0.5 and self._paint_ema_ms > 0.0:
            self._interval_checked = now
            iv = int(round(self._paint_ema_ms * 1.25))
            iv = max(8, min(33, iv))
            if iv != self._interval_ms:
                self._interval_ms = iv
                self._timer.setInterval(iv)
        self.update()

    # ---------------- 相机 ----------------
    def _camera(self, Rb: Vec):
        """返回 (相机位置 NED, 旋转矩阵 世界->相机)。相机系: x右 y下 z前。"""
        roll, pitch, yaw = self.euler
        if self.cam_mode == "fpv":
            fwd = Rb @ np.array([1.0, 0.0, 0.0])
            right = Rb @ np.array([0.0, 1.0, 0.0])
            down = Rb @ np.array([0.0, 0.0, 1.0])
            cam = self.pos + fwd * 0.8 - down * 0.15
            return cam, np.vstack([right, down, fwd])
        if self.cam_mode == "top":
            cam = self.pos + np.array([0.0, 0.0, -max(25.0, self.cam_dist * 4)])
            # 俯瞰：北向上
            R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
            return cam, R
        if self.cam_mode == "orbit":
            az, el = self.orbit_az, self.orbit_el
            off = self.cam_dist * np.array([
                math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)])
            cam = self.pos + off
        else:  # chase：机尾后上方，跟随机头方向
            back = _rot(0, 0, yaw) @ np.array([-1.0, 0.0, 0.0])
            cam = self.pos + back * self.cam_dist + np.array([0, 0, -self.cam_dist * 0.42])
        fwd = self.pos - cam
        fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
        right = np.cross(fwd, np.array([0.0, 0.0, -1.0]))
        n = np.linalg.norm(right)
        right = right / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
        down = np.cross(fwd, right)   # 相机系 y 向下（右手系 x右 y下 z前）
        R = np.vstack([right, down, fwd])
        return cam, R

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.LeftButton:
            self._drag = ev.pos()
            if self.cam_mode == "chase":
                self.cam_mode = "orbit"
                self.orbit_az = self.euler[2] + math.pi
                self.orbit_el = math.radians(24)

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if self._drag is not None:
            d = ev.pos() - self._drag
            self._drag = ev.pos()
            self.orbit_az += d.x() * 0.008
            self.orbit_el = max(math.radians(-5),
                                min(math.radians(80), self.orbit_el + d.y() * 0.006))

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        self._drag = None

    def wheelEvent(self, ev) -> None:  # noqa: N802
        self.cam_dist = max(4.0, min(40.0,
                                     self.cam_dist * (0.9 if ev.angleDelta().y() > 0 else 1.1)))

    # ---------------- 工具 ----------------
    @staticmethod
    def _project_pt(pt, cam, R, focal, W, H):
        v = R @ (np.asarray(pt, float) - cam)
        if v[2] < 0.4:
            return None
        return QPointF(W / 2 + focal * v[0] / v[2], H / 2 + focal * v[1] / v[2]), float(v[2])

    def _draw_grid(self, p: QPainter, cam, R, focal, W, H) -> None:
        """向量化裁剪并投影全部地面网格线，一次 drawLines 绘制。"""
        n = self._grid_n
        vc = (self._grid_pts - cam) @ R.T
        va = vc[:n].copy()
        vb = vc[n:].copy()
        # 远平面裁剪 (z <= FAR_Z)
        za, zb = va[:, 2], vb[:, 2]
        far_a, far_b = za > FAR_Z, zb > FAR_Z
        ok = ~(far_a & far_b)
        if not ok.any():
            return
        va, vb, za, zb = va[ok], vb[ok], za[ok], zb[ok]
        cross = far_a[ok] != far_b[ok]
        if cross.any():
            t = (FAR_Z - za[cross]) / (zb[cross] - za[cross])
            pt = va[cross] + t[:, None] * (vb[cross] - va[cross])
            a_far = far_a[ok][cross]
            va[cross] = np.where(a_far[:, None], pt, va[cross])
            vb[cross] = np.where(a_far[:, None], vb[cross], pt)
            za, zb = va[:, 2], vb[:, 2]
        # 近平面裁剪 (z >= NEAR_Z)
        near_a, near_b = za < NEAR_Z, zb < NEAR_Z
        ok = ~(near_a & near_b)
        if not ok.any():
            return
        va, vb, near_a, near_b = va[ok], vb[ok], near_a[ok], near_b[ok]
        za, zb = va[:, 2], vb[:, 2]
        cross = near_a != near_b
        if cross.any():
            t = (NEAR_Z - za[cross]) / (zb[cross] - za[cross])
            pt = va[cross] + t[:, None] * (vb[cross] - va[cross])
            a_near = near_a[cross]
            va[cross] = np.where(a_near[:, None], pt, va[cross])
            vb[cross] = np.where(a_near[:, None], vb[cross], pt)
        ax = W / 2 + focal * va[:, 0] / va[:, 2]
        ay = H / 2 + focal * va[:, 1] / va[:, 2]
        bx = W / 2 + focal * vb[:, 0] / vb[:, 2]
        by = H / 2 + focal * vb[:, 1] / vb[:, 2]
        # 两端点同侧在屏幕外则丢弃
        vis = ~(((ax < 0) & (bx < 0)) | ((ax > W) & (bx > W)) |
                ((ay < 0) & (by < 0)) | ((ay > H) & (by > H)))
        if not vis.any():
            return
        ax, ay, bx, by = ax[vis], ay[vis], bx[vis], by[vis]
        lines = [QLineF(float(ax[i]), float(ay[i]), float(bx[i]), float(by[i]))
                 for i in range(len(ax))]
        p.setPen(self._grid_pen)
        p.drawLines(lines)

    def _draw_trail(self, p: QPainter, cam, R, focal, W, H) -> None:
        if len(self.trail) < 2:
            return
        tr = np.asarray(self.trail)
        vc = (tr - cam) @ R.T
        z = vc[:, 2]
        vis = z >= NEAR_Z
        if vis.sum() < 2:
            return
        sx = W / 2 + focal * vc[:, 0] / np.maximum(z, NEAR_Z)
        sy = H / 2 + focal * vc[:, 1] / np.maximum(z, NEAR_Z)
        # 按连续可见段一次性 drawPolyline
        p.setPen(self._trail_pen)
        idx = np.flatnonzero(vis)
        breaks = np.flatnonzero(np.diff(idx) > 1)
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks + 1, [len(idx)]))
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            seg = idx[s:e]
            p.drawPolyline(QPolygonF([QPointF(float(sx[i]), float(sy[i])) for i in seg]))

    # ---------------- 绘制 ----------------
    def paintEvent(self, ev) -> None:  # noqa: N802
        t_paint0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        W, H = self.width(), self.height()
        # 天空
        if getattr(self, "_sky_h", None) != H:
            self._sky_h = H
            grad = QLinearGradient(0, 0, 0, H)
            grad.setColorAt(0.0, QColor(96, 165, 225))
            grad.setColorAt(0.55, QColor(170, 210, 240))
            grad.setColorAt(1.0, QColor(220, 238, 248))
            self._sky = QBrush(grad)
        p.fillRect(self.rect(), self._sky)
        # 太阳
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 244, 200, 200))
        p.drawEllipse(QPointF(W * 0.84, H * 0.14), 34, 34)
        p.setBrush(QColor(255, 250, 220))
        p.drawEllipse(QPointF(W * 0.84, H * 0.14), 22, 22)

        roll, pitch, yaw = self.euler
        Rb = _rot(roll, pitch, yaw)
        cam, R = self._camera(Rb)
        focal = H * 1.15

        # ---- 静态地图：向量化投影 + 深度排序 ----
        cam_pts = (self._verts - cam) @ R.T
        zc = np.maximum(cam_pts[:, 2], NEAR_Z)
        sx = W / 2 + focal * cam_pts[:, 0] / zc
        sy = H / 2 + focal * cam_pts[:, 1] / zc
        centers_cam = (self._face_centers - cam) @ R.T
        order = np.argsort(-centers_cam[:, 2])
        p.setPen(Qt.NoPen)
        for fi in order:
            if centers_cam[fi, 2] > FAR_Z and fi > 0:
                continue
            idx = self._faces[fi]
            # 近平面裁剪 (Sutherland-Hodgman, z>=0.5), 大地面不畸变
            poly3 = [cam_pts[i] for i in idx]
            clipped = []
            for j in range(len(poly3)):
                cur, prv = poly3[j], poly3[j - 1]
                cin, pin = cur[2] >= NEAR_Z, prv[2] >= NEAR_Z
                if cin != pin:
                    t = (NEAR_Z - prv[2]) / (cur[2] - prv[2])
                    clipped.append(prv + t * (cur - prv))
                if cin:
                    clipped.append(cur)
            if len(clipped) < 3:
                continue
            pts = [QPointF(float(W / 2 + focal * v[0] / v[2]),
                           float(H / 2 + focal * v[1] / v[2])) for v in clipped]
            # 屏幕包围盒剔除
            fx = [q.x() for q in pts]
            fy = [q.y() for q in pts]
            if max(fx) < 0 or min(fx) > W or max(fy) < 0 or min(fy) > H:
                continue
            p.setBrush(self._face_brushes[fi])
            p.drawPolygon(QPolygonF(pts))

        self._draw_grid(p, cam, R, focal, W, H)
        if self.show_trail:
            self._draw_trail(p, cam, R, focal, W, H)

        # 地面影子
        sh = None if self.cam_mode == "fpv" else self._project_pt(
            np.array([self.pos[0], self.pos[1], -0.08]), cam, R, focal, W, H)
        if sh:
            alt = max(0.0, -self.pos[2])
            rad = max(4.0, focal * 0.55 / max(sh[1], 1.0))
            alpha = int(max(30, 130 - alt * 4))
            p.setPen(Qt.NoPen)
            self._shadow_brush.setAlpha(alpha)
            p.setBrush(self._shadow_brush)
            p.drawEllipse(sh[0], rad, rad * 0.45)

        now = time.perf_counter()
        self._fc = getattr(self, "_fc", 0) + 1
        if now - getattr(self, "_ft", now) > 0.5:
            self._fps = round(self._fc / (now - self._ft))
            self._fc, self._ft = 0, now
        elif not hasattr(self, "_ft"):
            self._ft = now
        self._cam, self._R, self._focal = cam, R, focal
        if self.cam_mode != "fpv":
            self._draw_quad(p, cam, R, Rb, focal, W, H)
        if self.cam_mode == "fpv":
            p.setPen(self._cross_pen)
            cx, cy = W / 2, H / 2
            p.drawLine(QPointF(cx - 18, cy), QPointF(cx - 6, cy))
            p.drawLine(QPointF(cx + 6, cy), QPointF(cx + 18, cy))
            p.drawLine(QPointF(cx, cy - 18), QPointF(cx, cy - 6))
            p.drawLine(QPointF(cx, cy + 6), QPointF(cx, cy + 18))
        self._draw_hud(p, W, H)
        p.end()

        # 绘制耗时 EMA（用于自适应帧间隔与 HUD 显示）
        dt = (time.perf_counter() - t_paint0) * 1000.0
        self._paint_ema_ms = dt if self._paint_ema_ms <= 0 else \
            0.85 * self._paint_ema_ms + 0.15 * dt

    def _draw_quad(self, p: QPainter, cam, R, Rb: Vec, focal: float, W: int, H: int) -> None:
        """精细四旋翼模型：预编译顶点一次变换投影，面片深度排序绘制。"""
        scale = 2.4
        nq, npv = self._q_nverts, self._p_nverts
        # 动态螺旋桨顶点（4 个电机各自的模板绕 z 旋转后平移）
        prop = np.empty((4 * npv, 3))
        for i, mb in enumerate(self._motors):
            ang = self._prop_angle * (1.0 if i in (0, 1) else -1.0) + i * 0.7
            c, s = math.cos(ang), math.sin(ang)
            base = i * npv
            src = self._p_verts
            dst = prop[base:base + npv]
            dst[:, 0] = src[:, 0] * c - src[:, 1] * s + mb[0]
            dst[:, 1] = src[:, 0] * s + src[:, 1] * c + mb[1]
            dst[:, 2] = src[:, 2] + mb[2]
        body = np.vstack([self._q_verts, prop])
        # 机体系 -> 世界 -> 相机系（一次矩阵乘完成全部顶点）
        world = self.pos + (body * scale) @ Rb.T
        pts = (world - cam) @ R.T
        z = pts[:, 2]
        valid = z >= 0.3
        zs = np.maximum(z, 0.3)
        sx = W / 2 + focal * pts[:, 0] / zs
        sy = H / 2 + focal * pts[:, 1] / zs

        dist = float(np.linalg.norm(self.pos - cam))
        draw_detail = focal * 0.45 / max(dist, 0.1) > self._detail_px

        # 组装面片列表：静态机身 + 动态螺旋桨
        items = []   # (深度, 顶点下标数组, brush, pen)
        q_faces = self._q_faces
        q_idx = self._q_face_idx
        for fi in range(self._q_face_count):
            idx = q_idx[fi]
            if not valid[idx].all():
                continue
            _, br, pen, detail = q_faces[fi]
            if detail and not draw_detail:
                continue
            items.append((float(z[idx].mean()), idx, br, pen))
        p_faces = self._p_faces
        p_idx = self._p_face_idx
        for i in range(4):
            off = nq + i * npv
            for k, (_, br, pen) in enumerate(p_faces):
                idx = p_idx[k] + off
                if not valid[idx].all():
                    continue
                items.append((float(z[idx].mean()), idx, br, pen))
        items.sort(key=lambda t: -t[0])

        for _, idx, br, pen in items:
            poly = QPolygonF([QPointF(float(sx[j]), float(sy[j])) for j in idx])
            p.setBrush(br)
            p.setPen(pen)
            p.drawPolygon(poly)

        # 桨盘残影 + 航行灯
        p.setPen(Qt.NoPen)
        for mb in self._motors:
            q = self._project_pt(self.pos + Rb @ (mb * scale), cam, R, focal, W, H)
            if not q:
                continue
            rad = max(3.0, focal * 0.135 * scale / q[1])
            p.setBrush(self._disc_brush)
            p.drawEllipse(q[0], rad, rad * 0.40)
        for mb, brush in ((self._motors[2], self._nav_brushes[0]),
                          (self._motors[0], self._nav_brushes[1])):
            q = self._project_pt(self.pos + Rb @ ((mb + np.array([0, 0, 0.02])) * scale),
                                 cam, R, focal, W, H)
            if q:
                p.setBrush(brush)
                p.drawEllipse(q[0], 3.4, 3.4)

    def _draw_hud(self, p: QPainter, W: int, H: int) -> None:
        alt = max(0.0, -self.pos[2])
        speed = float(np.linalg.norm(self.vel[:2]))
        vs = -float(self.vel[2])
        roll, pitch, yaw = (math.degrees(a) for a in self.euler)
        paint_ms = self._paint_ema_ms
        lines = [
            f"{'● 已解锁' if self.armed else '○ 未解锁'}{' · 地面' if self.on_ground else ''}",
            f"高度 {alt:.1f} m   地速 {speed:.1f} m/s   升降 {vs:+.1f} m/s",
            f"位置 N{self.pos[0]:.0f} E{self.pos[1]:.0f}   φ{roll:+.0f}° θ{pitch:+.0f}° ψ{yaw:+.0f}°",
            f"电机 {' / '.join(f'{m:.2f}' for m in self.motor)} · {self._fps} fps · {paint_ms:.1f} ms",
        ]
        p.setFont(self._font_hud)
        box_w, box_h = 380, 22 * len(lines) + 14
        p.setPen(Qt.NoPen)
        p.setBrush(self._hud_bg)
        p.drawRoundedRect(QRectF(12, 12, box_w, box_h), 8, 8)
        for i, line in enumerate(lines):
            if i == 0:
                p.setPen(self._hud_armed if self.armed else self._hud_disarmed)
            else:
                p.setPen(self._hud_fg)
            p.drawText(QPointF(24, 36 + i * 22), line)
        # 指北针
        cx, cy, r = W - 52, 52, 30
        p.setPen(Qt.NoPen)
        p.setBrush(self._compass_bg)
        p.drawEllipse(QPointF(cx, cy), r, r)
        yaw = self.euler[2]
        # 相机朝向近似：chase 时画面上方为机头方向
        north_ang = -math.pi / 2 - (yaw if self.cam_mode == "chase" else 0.0)
        if self.cam_mode == "orbit":
            north_ang = -math.pi / 2 - (self.orbit_az + math.pi)
        tip = QPointF(cx + (r - 6) * math.cos(north_ang), cy + (r - 6) * math.sin(north_ang))
        p.setPen(self._compass_pen)
        p.drawLine(QPointF(cx, cy), tip)
        p.setPen(self._hud_fg)
        p.setFont(self._font_compass)
        p.drawText(QPointF(tip.x() - 4, tip.y() - 4), "N")
        # 操作提示
        p.setFont(self._font_hint)
        p.setPen(self._hint_color)
        p.drawText(QPointF(14, H - 12),
                   "拖动旋转视角 · 滚轮缩放 · 遥控器操控飞行")


class FlightSceneWindow(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("HITL 飞行场景 — AttitudeLab GCS")
        self.resize(980, 660)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("相机："))
        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["跟随视角", "第一人称", "自由视角", "俯瞰视角"])
        self.cam_combo.currentIndexChanged.connect(self._on_cam)
        bar.addWidget(self.cam_combo)
        self.trail_chk = QCheckBox("显示轨迹")
        self.trail_chk.setChecked(True)
        self.trail_chk.toggled.connect(
            lambda on: setattr(self.view, "show_trail", on))
        bar.addWidget(self.trail_chk)
        self.trail_btn = QPushButton("清除轨迹")
        self.trail_btn.clicked.connect(lambda: self.view.reset_trail())
        bar.addWidget(self.trail_btn)
        bar.addStretch(1)
        bar.addWidget(QLabel("训练场：大地面 / 网格 / 停机坪"))
        lay.addLayout(bar)
        self.view = FlightSceneView()
        lay.addWidget(self.view, 1)

    def _on_cam(self, idx: int) -> None:
        self.view.cam_mode = ("chase", "fpv", "orbit", "top")[idx]
        if self.view.cam_mode == "orbit":
            self.view.orbit_az = self.view.euler[2] + math.pi

    def set_state(self, st: dict) -> None:
        self.view.set_state(st)
        # 拖动切到自由视角后同步下拉框
        if self.view.cam_mode == "orbit" and self.cam_combo.currentIndex() == 0:
            self.cam_combo.blockSignals(True)
            self.cam_combo.setCurrentIndex(2)
            self.cam_combo.blockSignals(False)
