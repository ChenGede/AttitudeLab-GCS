"""主窗口：数据源管理、参数整定面板、曲线对比、指标表、姿态指示、导出。"""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QDialog, QFrame, QMessageBox, QPushButton, QScrollArea, QSlider, QSplitter,
    QTextBrowser,
    QStyle, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

try:
    from serial.tools import list_ports
except Exception:  # pragma: no cover
    list_ports = None

from . import config
from .dataio import (
    CSVRecorder, Dataset, load_any, save_metrics_csv, save_results_csv,
)
from .estimators import EstimatorSuite
from .mavlink_source import MavlinkWorker
from .hil_sim import HilWorker
from .flight_scene import FlightSceneWindow
from . import unity_link
from .metrics import compute_metrics
from .widgets import AttitudeIndicator, QuadrotorWindow

pg.setConfigOptions(background="w", foreground="k", antialias=True)

RAD2DEG = 180.0 / math.pi
MAX_LIVE_SAMPLES = 30000
CURVE_ORDER = ("px4", "cf", "kf", "gyro", "acc", "adcf")


class MainWindow(QMainWindow):
    def __init__(self, auto_demo: bool = True) -> None:
        super().__init__()
        self.setWindowTitle(config.APP_TITLE)
        self.resize(1460, 920)
        self.setMinimumSize(1180, 760)
        self._auto_demo = bool(auto_demo)

        # ---------------- 状态 ----------------
        self.mode = "offline"            # offline / serial / udp
        self.ds: Optional[Dataset] = None
        self.results: Optional[dict] = None
        self.rows: List[dict] = []
        self.suite: Optional[EstimatorSuite] = None
        self.frozen: Optional[dict] = None
        self._cursor_idx: Optional[int] = None
        self._quad_win: Optional[QuadrotorWindow] = None

        # 离线回放播放控制
        self._playing = False
        self._play_t = 0.0
        self._play_speed = 1.0
        self._play_last_tick = 0.0

        # 实机采集
        self.worker: Optional[MavlinkWorker] = None
        self.live_connected = False
        self.live_buf = self._new_live_buf()
        self._live_pending: list = []
        self._live_tick_count = 0
        self.recorder: Optional[CSVRecorder] = None

        # 定时器
        self._param_timer = QTimer(self)
        self._param_timer.setSingleShot(True)
        self._param_timer.setInterval(140)
        self._param_timer.timeout.connect(self._on_param_timeout)
        self._pending_kind: Optional[str] = None

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(33)
        self._live_timer.timeout.connect(self._on_live_tick)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        self._build_menu()
        self._apply_params_to_widgets(config.DEFAULTS)
        self._refresh_ports()
        self._sync_mode_widgets()
        self._clear_data_view()
        self._live_timer.start()

        # 启动后自动载入课程示例数据（方便直接演示；无文件时保持空白）
        demo = config.DATA_DIR / "logdata.mat"
        if self._auto_demo and demo.exists():
            QTimer.singleShot(150, lambda: self._load_file(str(demo)))

    # =====================================================================
    #  UI 构建
    # =====================================================================

    # =====================================================================
    #  帮助菜单
    # =====================================================================
    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("帮助(&H)")
        act = menu.addAction("关于 AttitudeLab GCS")
        act.triggered.connect(self._show_help)
        act2 = menu.addAction("GitHub 开源地址")
        act2.triggered.connect(
            lambda: __import__("webbrowser").open(
                "https://github.com/ChenGede/AttitudeLab-GCS"))

    def _show_help(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("关于 AttitudeLab GCS")
        dlg.resize(640, 560)
        lay = QVBoxLayout(dlg)
        browser = QTextBrowser(dlg)
        browser.setOpenExternalLinks(True)
        browser.setHtml("""
        <h2>AttitudeLab GCS</h2>
        <p><b>姿态估计对比与滤波整定地面站</b></p>
        <p>基于 Pixhawk 实机采集与日志回放的姿态估计对比及滤波参数在线整定地面站软件。
        对同一份 IMU 数据并行运行加速度计解算、陀螺积分、互补滤波、6 状态卡尔曼滤波
        （及可选自适应互补滤波），与 PX4 内部 EKF 参考姿态对比，实时计算 RMSE / MAE /
        最大误差 / 噪声等指标，支持滤波参数在线整定与 A/B 冻结对比。</p>
        <h3>功能</h3>
        <ul>
          <li><b>离线回放</b>：打开 .mat / .bin / .csv 数据，播放/暂停/拖动定位/倍速/循环</li>
          <li><b>实机采集</b>：Pixhawk USB 串口 MAVLink 采集（ATTITUDE + HIGHRES_IMU 约 50 Hz），可录制 CSV</li>
          <li><b>UDP/仿真</b>：监听 UDP 14550 接收 MAVLink 数据</li>
          <li><b>HITL 仿真</b>：自研四旋翼动力学 + 虚拟传感器，真实飞控在环，遥控器操控飞行，
              内置 3D 飞行场景（跟随/第一人称/自由/俯瞰视角）</li>
          <li><b>参数整定</b>：互补滤波 τ、卡尔曼 q1/q2/r 在线调节，曲线与指标自动重算</li>
          <li><b>姿态可视化</b>：人工地平仪、四旋翼三维姿态仿真窗口（含偏航）</li>
          <li><b>导出</b>：指标 CSV、全部估计结果 CSV、曲线 PNG</li>
        </ul>
        <h3>各使用方式对应的飞控机架</h3>
        <table border="1" cellspacing="0" cellpadding="6">
          <tr><th>使用方式</th><th>飞控机架</th><th>说明</th></tr>
          <tr><td>离线回放</td><td>不需要飞控</td>
              <td>直接打开 .mat / .bin / .csv 数据文件即可</td></tr>
          <tr><td>实机采集（串口）</td><td>普通机架<br>SYS_AUTOSTART=4001<br>Generic Quadrotor X<br>SYS_HITL=0</td>
              <td>使用板载 IMU 采集真实数据。切回命令：<br>
              py -3 tools/fc_mode.py normal --port COM6</td></tr>
          <tr><td>UDP/仿真</td><td>取决于数据来源</td>
              <td>本软件只监听 UDP 14550 接收 MAVLink，不打开串口；
              数据由外部仿真器/转发程序提供时按其要求设置飞控</td></tr>
          <tr><td>HITL 仿真（自研）</td><td>HIL 机架<br>SYS_AUTOSTART=1001<br>HIL Quadcopter X<br>SYS_HITL=1</td>
              <td>飞控使用仿真器喂入的虚拟传感器，电机输出驱动仿真模型。
              切换命令：<br>py -3 tools/fc_mode.py hil --port COM6</td></tr>
        </table>
        <p>注意：不要单独只改 SYS_HITL，HIL 机架的启动脚本会在开机时改回，
        必须同时切换机架（SYS_AUTOSTART）。切换机架不会清除遥控器与传感器校准。
        恢复实机采集前务必切回普通机架并核对状态：
        py -3 tools/fc_mode.py status</p>
        <h3>开源地址</h3>
        <p>本软件已在 GitHub 开源（MIT 许可证）：<br>
        <a href="https://github.com/ChenGede/AttitudeLab-GCS">
        https://github.com/ChenGede/AttitudeLab-GCS</a></p>
        <h3>安全提示</h3>
        <p>实机采集与 HITL 仿真仅限桌面静态/手转测试：不装桨、不上机架、不接动力电池，
        USB 供电即可。HITL 解锁打杆仅驱动仿真模型。</p>
        """)
        lay.addWidget(browser)
        btn = QPushButton("关闭", dlg)
        btn.clicked.connect(dlg.accept)
        lay.addWidget(btn)
        dlg.exec_()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 4)
        root.setSpacing(5)

        root.addLayout(self._build_source_bar())
        root.addLayout(self._build_param_bar_1())
        root.addLayout(self._build_param_bar_2())

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_plots())
        splitter.addWidget(self._build_side_panel())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root.addWidget(splitter, stretch=1)

        root.addLayout(self._build_playback_bar())
        root.addWidget(self._build_metrics_panel())

        # 状态栏
        self.statusBar().showMessage("就绪")
        self.status_info = QLabel("")
        self.status_info.setStyleSheet("color: #333; padding-right: 6px;")
        self.statusBar().addPermanentWidget(self.status_info)

    # ---- 顶部：数据源 ----
    def _build_source_bar(self):
        lay = QHBoxLayout()
        lay.setSpacing(6)
        lay.addWidget(QLabel("数据源："))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["离线回放", "实机采集（串口）", "UDP / 仿真（MAVLink）", "HITL 仿真（自研）"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        lay.addWidget(self.mode_combo)

        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(190)
        lay.addWidget(self.port_combo)
        self.refresh_btn = QPushButton("刷新串口")
        self.refresh_btn.clicked.connect(self._refresh_ports)
        lay.addWidget(self.refresh_btn)

        self.baud_combo = QComboBox()
        self.baud_combo.addItems(["115200", "921600", "230400", "57600"])
        self.baud_combo.setToolTip("Pixhawk USB 虚拟串口通常忽略波特率；TELEM 数传口需与飞控设置一致")
        lay.addWidget(self.baud_combo)

        self.connect_btn = QPushButton("连接")
        self.connect_btn.setMinimumWidth(74)
        self.connect_btn.clicked.connect(self._on_connect_clicked)
        lay.addWidget(self.connect_btn)

        self.open_btn = QPushButton("打开文件…")
        self.open_btn.clicked.connect(self._on_open_file)
        lay.addWidget(self.open_btn)

        self.hil_reset_btn = QPushButton("重置仿真")
        self.hil_reset_btn.setToolTip("HITL 仿真：飞机回到地面原点（飞控需先上锁）")
        self.hil_reset_btn.clicked.connect(self._on_hil_reset)
        self.hil_reset_btn.setVisible(False)
        lay.addWidget(self.hil_reset_btn)
        self.scene_btn = QPushButton("打开飞行场景")
        self.scene_btn.setToolTip("HITL 仿真：测试地图飞行场景窗口（跟随/自由/俯瞰相机）")
        self.scene_btn.clicked.connect(self._open_flight_scene)
        self.scene_btn.setVisible(False)
        lay.addWidget(self.scene_btn)

        self.record_btn = QPushButton("● 开始采集")
        self.record_btn.setToolTip("连接实机后开始录制 CSV；停止时会自动保存并载入回放")
        self.record_btn.clicked.connect(self._on_record_clicked)
        lay.addWidget(self.record_btn)

        lay.addStretch(1)

        self.exp_metrics_btn = QPushButton("导出指标 CSV")
        self.exp_metrics_btn.clicked.connect(self._export_metrics)
        lay.addWidget(self.exp_metrics_btn)
        self.exp_results_btn = QPushButton("导出结果 CSV")
        self.exp_results_btn.clicked.connect(self._export_results)
        lay.addWidget(self.exp_results_btn)
        self.exp_png_btn = QPushButton("导出曲线 PNG")
        self.exp_png_btn.clicked.connect(self._export_png)
        lay.addWidget(self.exp_png_btn)
        return lay

    # ---- 顶部：参数第 1 行（互补滤波） ----
    def _build_param_bar_1(self):
        lay = QHBoxLayout()
        lay.setSpacing(6)
        lay.addWidget(QLabel("互补滤波  τ (s)："))
        self.tau_slider = QSlider(Qt.Horizontal)
        self.tau_slider.setRange(0, 1000)
        self.tau_slider.setFixedWidth(180)
        self.tau_slider.setToolTip("对数刻度 0.001 ~ 2.0 s；拖动后曲线与指标立即重算")
        self.tau_slider.valueChanged.connect(self._on_tau_slider)
        lay.addWidget(self.tau_slider)

        self.tau_spin = QDoubleSpinBox()
        self.tau_spin.setRange(config.DEFAULTS["tau_min"], config.DEFAULTS["tau_max"])
        self.tau_spin.setDecimals(3)
        self.tau_spin.setSingleStep(0.005)
        self.tau_spin.setKeyboardTracking(False)
        self.tau_spin.setFixedWidth(74)
        self.tau_spin.valueChanged.connect(self._on_tau_spin)
        lay.addWidget(self.tau_spin)

        for val in (0.01, 0.1, 1.0):
            b = QPushButton(f"{val:g}")
            b.setFixedWidth(44)
            b.setToolTip(f"讲义 e4.2 分析实验参数 τ={val:g} s")
            b.clicked.connect(lambda _=False, v=val: self.tau_spin.setValue(v))
            lay.addWidget(b)

        self.reset_btn = QPushButton("恢复默认参数")
        self.reset_btn.clicked.connect(self._on_reset_defaults)
        lay.addWidget(self.reset_btn)

        lay.addStretch(1)

        self.freeze_btn = QPushButton("冻结 A/B")
        self.freeze_btn.setCheckable(True)
        self.freeze_btn.setToolTip("冻结当前 CF / KF 曲线作为参照（虚线），继续调参可直观对比整定前后差异")
        self.freeze_btn.toggled.connect(self._on_freeze_toggled)
        lay.addWidget(self.freeze_btn)
        return lay

    # ---- 顶部：参数第 2 行（卡尔曼 + 其他） ----
    def _build_param_bar_2(self):
        lay = QHBoxLayout()
        lay.setSpacing(6)
        lay.addWidget(QLabel("卡尔曼："))
        self.q1_spin = self._make_spin(0.001, 5.0, 0.01, 3, 0.08, "q₁ 陀螺零偏过程噪声（讲义 w1）")
        lay.addWidget(QLabel("q₁"))
        lay.addWidget(self.q1_spin)
        self.q2_spin = self._make_spin(0.0001, 1.0, 0.005, 4, 0.01, "q₂ 重力向量过程噪声（讲义 w2）")
        lay.addWidget(QLabel("q₂"))
        lay.addWidget(self.q2_spin)
        self.r_spin = self._make_spin(1.0, 5000.0, 5.0, 1, 50.0, "r 加速度计量测噪声（讲义 v）")
        lay.addWidget(QLabel("r"))
        lay.addWidget(self.r_spin)
        for sp in (self.q1_spin, self.q2_spin, self.r_spin):
            sp.valueChanged.connect(self._on_param_changed)

        self.adcf_chk = QCheckBox("启用自适应互补（进阶）")
        self.adcf_chk.setToolTip("按加速度计模值 |‖a‖-g| 自动调整 τ：机动时更信任陀螺，静止时更信任加速度计")
        self.adcf_chk.stateChanged.connect(self._on_param_changed)
        lay.addWidget(self.adcf_chk)

        lay.addSpacing(14)
        lay.addWidget(QLabel("指标统计起点 (s)："))
        self.t0_spin = QDoubleSpinBox()
        self.t0_spin.setRange(0.0, 60.0)
        self.t0_spin.setDecimals(1)
        self.t0_spin.setSingleStep(0.5)
        self.t0_spin.setKeyboardTracking(False)
        self.t0_spin.setFixedWidth(62)
        self.t0_spin.setToolTip("忽略开头的初始收敛段（互补/卡尔曼初值需收敛），默认 1.0 s")
        self.t0_spin.valueChanged.connect(self._on_t0_changed)
        lay.addWidget(self.t0_spin)

        lay.addStretch(1)
        self.legend_hint = QLabel("提示：点击图例可显示/隐藏某条曲线")
        self.legend_hint.setStyleSheet("color: #777;")
        lay.addWidget(self.legend_hint)
        return lay

    def _make_spin(self, lo, hi, step, dec, val, tip):
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        sp.setKeyboardTracking(False)
        sp.setFixedWidth(76)
        sp.setToolTip(tip)
        return sp

    # ---- 曲线区 ----
    def _build_plots(self) -> QWidget:
        self.gl = pg.GraphicsLayoutWidget()
        self.plot_roll = self.gl.addPlot(row=0, col=0)
        self.plot_pitch = self.gl.addPlot(row=1, col=0)
        self.plot_pitch.setXLink(self.plot_roll)

        for plot, title, ylab in (
            (self.plot_roll, "Roll 滚转角 φ（°）", "φ (°)"),
            (self.plot_pitch, "Pitch 俯仰角 θ（°）", "θ (°)"),
        ):
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.setTitle(title, size="10pt", color="k")
            plot.setLabel("left", ylab)
            plot.setLabel("bottom", "t (s)")
            plot.setMenuEnabled(False)
            plot.hideButtons()

        # 主曲线：按“背景 → 前景”顺序创建，避免高噪声曲线遮挡主曲线
        self.curve_items = {}
        for key in ("acc", "gyro", "adcf", "cf", "kf", "px4"):
            color = config.COLORS[key]
            if key in config.ALPHA:
                color = tuple(color) + (config.ALPHA[key],)
            pen = pg.mkPen(color=color, width=config.WIDTHS[key])
            items = []
            for plot in (self.plot_roll, self.plot_pitch):
                it = plot.plot([], [], pen=pen, name=config.LABELS[key])
                items.append(it)
            self.curve_items[key] = (items[0], items[1])

        # 图例：手动按固定顺序添加（pyqtgraph 0.14 的 addLegend 不会收集之前创建的曲线）
        for idx, plot in enumerate((self.plot_roll, self.plot_pitch)):
            leg = plot.addLegend(offset=(8, 4))
            leg.setBrush(pg.mkBrush(255, 255, 255, 220))
            leg.setPen(pg.mkPen(180, 180, 180))
            leg.setLabelTextSize("8pt")
            for key in ("px4", "cf", "kf", "gyro", "acc"):
                leg.addItem(self.curve_items[key][idx], config.LABELS[key])

        self._adcf_in_legend = False

        # 冻结参考曲线（虚线，不进入图例）
        self.frozen_items = {}
        for key in ("cf", "kf"):
            c = config.COLORS[key]
            light = tuple(int(v + (255 - v) * 0.45) for v in c)
            pen = pg.mkPen(color=light, width=1.4, style=QtCore.Qt.DashLine)
            items = []
            for plot in (self.plot_roll, self.plot_pitch):
                it = pg.PlotDataItem([], [], pen=pen)
                plot.addItem(it, ignoreBounds=True)
                it.setVisible(False)
                items.append(it)
            self.frozen_items[key] = (items[0], items[1])

        # 游标线
        self._cur_lines = []
        for plot in (self.plot_roll, self.plot_pitch):
            ln = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen((110, 110, 110), width=1, style=QtCore.Qt.DashLine))
            plot.addItem(ln, ignoreBounds=True)
            ln.setVisible(False)
            self._cur_lines.append(ln)

        # 回放播放头（橙色实线，与灰色虚线游标区分）
        self._play_lines = []
        for plot in (self.plot_roll, self.plot_pitch):
            ln = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen((230, 110, 0), width=2))
            plot.addItem(ln, ignoreBounds=True)
            ln.setVisible(False)
            self._play_lines.append(ln)

        self.gl.scene().sigMouseMoved.connect(self._on_mouse_moved)
        return self.gl

    # ---- 右侧面板 ----
    def _build_side_panel(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(278)
        w.setMaximumWidth(340)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 0, 2, 0)
        lay.setSpacing(4)

        self.info_label = QLabel("未加载数据")
        self.info_label.setStyleSheet("color: #444;")
        self.info_label.setWordWrap(True)
        lay.addWidget(self.info_label)

        self.horizon_caption = QLabel("姿态指示（参考源：—）")
        self.horizon_caption.setAlignment(Qt.AlignCenter)
        self.horizon_caption.setStyleSheet("color: #555;")
        lay.addWidget(self.horizon_caption)

        self.horizon = AttitudeIndicator()
        self.horizon.setFixedSize(202, 202)  # 固定尺寸，避免被布局拉伸后与下方按钮重叠
        lay.addWidget(self.horizon, alignment=Qt.AlignHCenter)

        self.quad_btn = QPushButton("打开四旋翼姿态仿真窗口")
        self.quad_btn.setToolTip("独立窗口显示四旋翼模型，随回放播放/实机姿态同步转动；"
                                 "窗口内可切换驱动姿态的数据源")
        self.quad_btn.clicked.connect(self._open_quad_sim)
        lay.addWidget(self.quad_btn)

        self.readout = QLabel("")
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setFont(QFont("Consolas", 9))
        self.readout.setStyleSheet(
            "background:#f6f8fa; border:1px solid #cfd4da; border-radius:3px; padding:5px;")
        self.readout.setMinimumHeight(126)
        lay.addWidget(self.readout)

        self.cursor_label = QLabel("游标：将鼠标移到曲线上可读数")
        self.cursor_label.setStyleSheet("color: #555;")
        self.cursor_label.setWordWrap(True)
        lay.addWidget(self.cursor_label)

        self.frozen_label = QLabel("")
        self.frozen_label.setStyleSheet("color: #b35900;")
        self.frozen_label.setWordWrap(True)
        lay.addWidget(self.frozen_label)

        lay.addStretch(1)
        # 右侧内容较多：放进滚动区，窗口较矮时滚动查看，控件永不重叠
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(w)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(292)
        scroll.setMaximumWidth(348)
        return scroll

    # ---- 离线回放播放控制 ----
    def _build_playback_bar(self):
        lay = QHBoxLayout()
        lay.setSpacing(6)
        lay.addWidget(QLabel("离线回放："))

        style = self.style()
        self.play_btn = QPushButton("播放")
        self.play_btn.setIcon(style.standardIcon(QStyle.SP_MediaPlay))
        self.play_btn.setMinimumWidth(84)
        self.play_btn.setToolTip("播放 / 暂停离线数据（快捷键：空格）")
        self.play_btn.clicked.connect(self._on_play_toggle)
        lay.addWidget(self.play_btn)

        self.play_stop_btn = QPushButton("回到开头")
        self.play_stop_btn.setIcon(style.standardIcon(QStyle.SP_MediaSkipBackward))
        self.play_stop_btn.setToolTip("停止播放并回到数据开头（快捷键：Home）")
        self.play_stop_btn.clicked.connect(self._on_play_stop)
        lay.addWidget(self.play_stop_btn)

        self.play_slider = QSlider(Qt.Horizontal)
        self.play_slider.setRange(0, 10000)
        self.play_slider.setValue(0)
        self.play_slider.setToolTip("拖动定位回放位置（快捷键：← / → 前后 1 秒，Shift 为 5 秒）")
        self.play_slider.valueChanged.connect(self._on_play_slider)
        lay.addWidget(self.play_slider, stretch=1)

        self.play_time_label = QLabel("0.00 / 0.00 s")
        self.play_time_label.setMinimumWidth(118)
        self.play_time_label.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.play_time_label)

        lay.addWidget(QLabel("倍速："))
        self.play_speed_combo = QComboBox()
        for v in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            self.play_speed_combo.addItem(f"{v:g}×", v)
        self.play_speed_combo.setCurrentIndex(2)
        self.play_speed_combo.setToolTip("回放速度")
        self.play_speed_combo.currentIndexChanged.connect(self._on_play_speed_changed)
        lay.addWidget(self.play_speed_combo)

        self.play_loop_chk = QCheckBox("循环")
        self.play_loop_chk.setToolTip("播放到结尾后自动从头继续")
        lay.addWidget(self.play_loop_chk)

        self.play_follow_chk = QCheckBox("跟随播放头")
        self.play_follow_chk.setToolTip("播放时曲线时间轴跟随播放头（约 10 秒窗口），便于看清局部")
        self.play_follow_chk.toggled.connect(self._on_play_follow_toggled)
        lay.addWidget(self.play_follow_chk)
        return lay

    def _playback_available(self) -> bool:
        return (self.mode == "offline" and self.ds is not None
                and len(self.ds) > 1 and self.ds.duration > 0)

    def _sync_playback_widgets(self) -> None:
        avail = self._playback_available()
        if not avail and self._playing:
            self._set_playing(False)
        for w in (self.play_btn, self.play_stop_btn, self.play_slider,
                  self.play_speed_combo, self.play_loop_chk, self.play_follow_chk):
            w.setEnabled(avail)
        style = self.style()
        if self._playing:
            self.play_btn.setText("暂停")
            self.play_btn.setIcon(style.standardIcon(QStyle.SP_MediaPause))
        else:
            self.play_btn.setText("播放")
            self.play_btn.setIcon(style.standardIcon(QStyle.SP_MediaPlay))

    def _set_playing(self, playing: bool) -> None:
        if playing and not self._playback_available():
            playing = False
        if playing and self._play_t >= float(self.ds.t[-1]) - 1e-9:
            self._seek_playback(float(self.ds.t[0]))  # 在结尾按播放：从头开始
        self._playing = bool(playing)
        if self._playing:
            self._play_last_tick = time.monotonic()
            self._play_timer.start()
        else:
            self._play_timer.stop()
        self._sync_playback_widgets()

    def _on_play_toggle(self) -> None:
        self._set_playing(not self._playing)

    def _on_play_stop(self) -> None:
        self._set_playing(False)
        if self.ds is not None and len(self.ds) > 0:
            self._seek_playback(float(self.ds.t[0]))
        if self.play_follow_chk.isChecked():
            self._apply_follow_xrange()

    def _on_play_slider(self, val: int) -> None:
        if not self._playback_available():
            return
        t0, t1 = float(self.ds.t[0]), float(self.ds.t[-1])
        self._seek_playback(t0 + (t1 - t0) * val / 10000.0, update_slider=False)

    def _on_play_speed_changed(self, _idx: int) -> None:
        v = self.play_speed_combo.currentData()
        if v:
            self._play_speed = float(v)
            self._play_last_tick = time.monotonic()

    def _on_play_follow_toggled(self, checked: bool) -> None:
        if checked:
            self._apply_follow_xrange()
        else:
            self._restore_full_xrange()

    def _restore_full_xrange(self) -> None:
        if self.ds is None or len(self.ds) == 0:
            return
        dur = max(float(self.ds.duration), 1.0)
        for plot in (self.plot_roll, self.plot_pitch):
            plot.enableAutoRange(axis="x", enable=False)
            plot.setXRange(float(self.ds.t[0]), float(self.ds.t[0]) + dur * 1.005,
                           padding=0.0)

    def _apply_follow_xrange(self) -> None:
        if not self._playback_available():
            return
        t0, t1 = float(self.ds.t[0]), float(self.ds.t[-1])
        width = min(t1 - t0, 10.0)
        x0 = min(max(self._play_t - width * 0.3, t0), max(t0, t1 - width))
        for plot in (self.plot_roll, self.plot_pitch):
            plot.enableAutoRange(axis="x", enable=False)
            plot.setXRange(x0, x0 + width, padding=0.0)

    def _seek_playback(self, t: float, update_slider: bool = True) -> None:
        ds = self.ds
        if ds is None or len(ds) == 0:
            return
        t0, t1 = float(ds.t[0]), float(ds.t[-1])
        t = min(max(float(t), t0), t1)
        self._play_t = t
        idx = int(np.searchsorted(ds.t, t))
        idx = max(0, min(idx, len(ds) - 1))
        if idx > 0 and abs(ds.t[idx - 1] - t) < abs(ds.t[idx] - t):
            idx -= 1
        self._cursor_idx = idx
        for ln in self._play_lines:
            ln.setPos(float(ds.t[idx]))
            ln.setVisible(True)
        if update_slider and t1 > t0:
            self.play_slider.blockSignals(True)
            self.play_slider.setValue(int(round((t - t0) / (t1 - t0) * 10000)))
            self.play_slider.blockSignals(False)
        self.play_time_label.setText(f"{t - t0:.2f} / {t1 - t0:.2f} s")
        self._update_readout(idx)
        self.cursor_label.setText(f"回放 t = {ds.t[idx]:.2f} s（样本 {idx + 1}）")
        if self.play_follow_chk.isChecked():
            self._apply_follow_xrange()

    def _reset_playback(self) -> None:
        self._set_playing(False)
        if self.ds is not None and len(self.ds) > 0:
            self._seek_playback(float(self.ds.t[0]))
        else:
            self._play_t = 0.0
            for ln in self._play_lines:
                ln.setVisible(False)
            self.play_slider.blockSignals(True)
            self.play_slider.setValue(0)
            self.play_slider.blockSignals(False)
            self.play_time_label.setText("0.00 / 0.00 s")
        self._sync_playback_widgets()

    def _on_play_tick(self) -> None:
        if not self._playing or not self._playback_available():
            self._set_playing(False)
            return
        now = time.monotonic()
        dt = min(max(now - self._play_last_tick, 0.0), 0.25)
        self._play_last_tick = now
        t0, t1 = float(self.ds.t[0]), float(self.ds.t[-1])
        new_t = self._play_t + dt * self._play_speed
        if new_t >= t1:
            if self.play_loop_chk.isChecked() and t1 > t0:
                self._seek_playback(t0 + (new_t - t0) % (t1 - t0))
            else:
                self._seek_playback(t1)
                self._set_playing(False)
                self.statusBar().showMessage("回放结束（再按播放从头开始）", 4000)
        else:
            self._seek_playback(new_t)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if self._playback_available():
            focus = QApplication.focusWidget()
            editing = isinstance(focus, (QDoubleSpinBox, QComboBox))
            step = 5.0 if ev.modifiers() & Qt.ShiftModifier else 1.0
            if ev.key() == Qt.Key_Space and not editing \
                    and not isinstance(focus, (QPushButton, QCheckBox, QSlider)):
                self._on_play_toggle()
                ev.accept()
                return
            if ev.key() in (Qt.Key_Left, Qt.Key_Right) and not editing \
                    and not isinstance(focus, QSlider):
                delta = step if ev.key() == Qt.Key_Right else -step
                self._seek_playback(self._play_t + delta)
                ev.accept()
                return
            if ev.key() == Qt.Key_Home and not editing:
                self._on_play_stop()
                ev.accept()
                return
        super().keyPressEvent(ev)

    # ---- 底部指标表 ----
    def _build_metrics_panel(self) -> QWidget:
        box = QGroupBox("姿态估计性能指标（角度单位：度；误差相对 PX4 参考姿态）")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(2)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["估计器", "RMSE roll", "RMSE pitch", "MAE", "最大误差", "噪声 std", "状态"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(168)
        self.table.setMaximumHeight(194)
        lay.addWidget(self.table)

        self.metric_note = QLabel("")
        self.metric_note.setStyleSheet("color: #666;")
        lay.addWidget(self.metric_note)
        return box

    # =====================================================================
    #  参数面板逻辑
    # =====================================================================
    def _apply_params_to_widgets(self, p: dict) -> None:
        widgets = (self.tau_slider, self.tau_spin, self.q1_spin, self.q2_spin,
                   self.r_spin, self.t0_spin, self.adcf_chk)
        for w in widgets:
            w.blockSignals(True)
        self.tau_spin.setValue(float(p["tau"]))
        self.tau_slider.setValue(self._slider_from_tau(float(p["tau"])))
        self.q1_spin.setValue(float(p["q1"]))
        self.q2_spin.setValue(float(p["q2"]))
        self.r_spin.setValue(float(p["r"]))
        self.t0_spin.setValue(float(p.get("metric_t0", config.DEFAULTS["metric_t0"])))
        self.adcf_chk.setChecked(bool(p.get("use_adcf", False)))
        for w in widgets:
            w.blockSignals(False)

    def _tau_from_slider(self, val: int) -> float:
        lo = math.log10(config.DEFAULTS["tau_min"])
        hi = math.log10(config.DEFAULTS["tau_max"])
        return 10.0 ** (lo + (hi - lo) * val / 1000.0)

    def _slider_from_tau(self, tau: float) -> int:
        tau = min(max(tau, config.DEFAULTS["tau_min"]), config.DEFAULTS["tau_max"])
        lo = math.log10(config.DEFAULTS["tau_min"])
        hi = math.log10(config.DEFAULTS["tau_max"])
        return int(round((math.log10(tau) - lo) / (hi - lo) * 1000.0))

    def _on_tau_slider(self, val: int) -> None:
        tau = self._tau_from_slider(val)
        self.tau_spin.blockSignals(True)
        self.tau_spin.setValue(tau)
        self.tau_spin.blockSignals(False)
        self._schedule("full")

    def _on_tau_spin(self, val: float) -> None:
        self.tau_slider.blockSignals(True)
        self.tau_slider.setValue(self._slider_from_tau(val))
        self.tau_slider.blockSignals(False)
        self._schedule("full")

    def _on_param_changed(self, *args) -> None:
        self._schedule("full")

    def _on_t0_changed(self, *args) -> None:
        self._schedule("metrics")

    def _on_reset_defaults(self) -> None:
        self._apply_params_to_widgets(config.DEFAULTS)
        self._schedule("full")

    def _current_params(self) -> dict:
        return dict(
            tau=float(self.tau_spin.value()),
            q1=float(self.q1_spin.value()),
            q2=float(self.q2_spin.value()),
            r=float(self.r_spin.value()),
            use_adcf=bool(self.adcf_chk.isChecked()),
            t0=float(self.t0_spin.value()),
        )

    def _schedule(self, kind: str = "full") -> None:
        if kind == "full" or self._pending_kind is None:
            self._pending_kind = kind
        self._param_timer.start()

    def _on_param_timeout(self) -> None:
        kind = self._pending_kind or "full"
        self._pending_kind = None
        if kind == "metrics":
            self._update_metrics_only()
        else:
            self._recompute()

    def _set_adcf_legend(self, enabled: bool) -> None:
        if enabled == self._adcf_in_legend:
            return
        for idx, plot in enumerate((self.plot_roll, self.plot_pitch)):
            leg = plot.legend
            item = self.curve_items["adcf"][idx]
            if leg is None:
                continue
            try:
                if enabled:
                    leg.addItem(item, config.LABELS["adcf"])
                else:
                    leg.removeItem(item)
                leg.updateSize()
            except Exception:
                pass
        self._adcf_in_legend = enabled

    # =====================================================================
    #  重算 / 刷新
    # =====================================================================
    def _recompute(self) -> None:
        ds = self.ds
        params = self._current_params()
        self._set_adcf_legend(bool(params["use_adcf"]))
        if ds is None or len(ds) == 0:
            self.results = None
            self.rows = []
            self._refresh_all()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            suite = EstimatorSuite(tau=params["tau"], q1=params["q1"], q2=params["q2"],
                                   r=params["r"], use_adcf=params["use_adcf"])
            res = suite.run_deg(ds)
            self.suite = suite
            self.results = res
            self.rows = compute_metrics(ds, res, params["t0"])
        finally:
            QApplication.restoreOverrideCursor()
        # 对离线数据：重算后 suite 处于末态；实机模式继续在线 step
        self._refresh_all()

    def _update_metrics_only(self) -> None:
        if self.ds is None or self.results is None:
            return
        self.rows = compute_metrics(self.ds, self.results, self._current_params()["t0"])
        self._fill_metrics_table()
        self._update_info()
        self._update_readout(self._cursor_idx)

    def _refresh_all(self) -> None:
        self._refresh_plots()
        self._fill_metrics_table()
        self._update_info()
        self._update_readout(self._cursor_idx)
        self._update_button_states()

    def _refresh_plots(self) -> None:
        ds = self.ds
        res = self.results or {}
        if ds is None or len(ds) == 0:
            for items in self.curve_items.values():
                for it in items:
                    it.setData([], [])
            self._apply_frozen()
            return
        t = ds.t
        # PX4 参考
        ri, pi = self.curve_items["px4"]
        if ds.has_ref:
            ri.setData(t, np.degrees(ds.roll_px4))
            pi.setData(t, np.degrees(ds.pitch_px4))
        else:
            ri.setData([], [])
            pi.setData([], [])
        # 估计器
        for key in ("cf", "kf", "adcf", "gyro", "acc"):
            ri, pi = self.curve_items[key]
            if key in res:
                ri.setData(t, res[key][0])
                pi.setData(t, res[key][1])
            else:
                ri.setData([], [])
        self._apply_frozen()

        live = (self.mode in ("serial", "udp", "hil")) and self.live_connected
        dur = max(float(ds.duration), 1.0)
        for plot in (self.plot_roll, self.plot_pitch):
            if live:
                plot.enableAutoRange(axis="x", enable=True)
            else:
                plot.enableAutoRange(axis="x", enable=False)
                plot.setXRange(0.0, dur * 1.005, padding=0.0)
            plot.enableAutoRange(axis="y", enable=True)

    def _apply_frozen(self) -> None:
        ds = self.ds
        fr = self.frozen
        if not fr or ds is None or len(ds) == 0:
            for items in self.frozen_items.values():
                for it in items:
                    it.setData([], [])
                    it.setVisible(False)
            return
        t = ds.t
        for key, items in self.frozen_items.items():
            if key in fr["res"]:
                items[0].setData(t, fr["res"][key][0])
                items[0].setVisible(True)
                items[1].setData(t, fr["res"][key][1])
                items[1].setVisible(True)
            else:
                items[0].setData([], [])
                items[0].setVisible(False)
                items[1].setData([], [])
                items[1].setVisible(False)

    def _fill_metrics_table(self) -> None:
        rows = self.rows
        self.table.setRowCount(len(rows))

        def fmt(v):
            if v is None:
                return "—"
            try:
                if not math.isfinite(float(v)):
                    return "—"
            except Exception:
                return "—"
            return f"{float(v):.3f}"

        for i, r in enumerate(rows):
            vals = [r["label"], fmt(r.get("rmse_roll")), fmt(r.get("rmse_pitch")),
                    fmt(r.get("mae")), fmt(r.get("max_err")), fmt(r.get("noise_std")),
                    r.get("status", "")]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j > 0:
                    it.setTextAlignment(Qt.AlignCenter)
                if j == 6 and v in ("误差过大", "含无效值"):
                    it.setForeground(QBrush(QColor(200, 30, 30)))
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.table.setItem(i, j, it)

        t0 = self._current_params()["t0"]
        has = self.ds is not None and len(self.ds) > 0
        note = f"统计区间：t ≥ {t0:.1f} s；噪声 std = 0.5·(std(Δroll)+std(Δpitch))；"
        if has and self.ds.has_ref:
            note += "参考基准：PX4 估计（ATTITUDE）"
        elif has:
            note += "当前数据无 PX4 参考姿态，误差列不计算"
        else:
            note += "未加载数据"
        self.metric_note.setText(note)

    def _update_info(self) -> None:
        ds = self.ds
        if ds is None or len(ds) == 0:
            self.info_label.setText("未加载数据")
            self.status_info.setText("")
            return
        mode_txt = {"offline": "离线回放", "serial": "实机采集", "udp": "UDP/仿真", "hil": "HITL仿真"}[self.mode]
        self.info_label.setText(
            f"数据：{ds.name}\n{ds.n} 样本 ｜ {ds.duration:.1f} s ｜ {ds.fs:.1f} Hz")
        self.status_info.setText(f"{mode_txt} ｜ 样本 {ds.n} ｜ {ds.fs:.0f} Hz")

    def _update_button_states(self) -> None:
        has_data = self.ds is not None and len(self.ds) > 0
        has_res = bool(self.results)
        self.exp_metrics_btn.setEnabled(has_res)
        self.exp_results_btn.setEnabled(has_res)
        self.exp_png_btn.setEnabled(has_data)
        self.freeze_btn.setEnabled(has_res and self.mode == "offline")
        self._sync_playback_widgets()

    # =====================================================================
    #  游标 / 读数 / 姿态指示
    # =====================================================================
    def _on_mouse_moved(self, pos) -> None:
        if self._playing:
            return  # 播放中读数由播放头驱动，避免鼠标游标抢读数
        ds = self.ds
        if ds is None or len(ds) == 0:
            return
        for plot in (self.plot_roll, self.plot_pitch):
            vb = plot.getViewBox()
            if vb.sceneBoundingRect().contains(pos):
                mp = vb.mapSceneToView(pos)
                x = float(mp.x())
                t = ds.t
                idx = int(np.searchsorted(t, x))
                idx = max(0, min(idx, len(t) - 1))
                if idx > 0 and abs(t[idx - 1] - x) < abs(t[idx] - x):
                    idx -= 1
                self._cursor_idx = idx
                for ln in self._cur_lines:
                    ln.setPos(float(t[idx]))
                    ln.setVisible(True)
                self._update_readout(idx, cursor=True)
                return

    def _update_readout(self, idx: Optional[int] = None, cursor: bool = False) -> None:
        ds = self.ds
        if ds is None or len(ds) == 0:
            self.horizon.set_attitude(None)
            self.horizon_caption.setText("姿态指示（参考源：—）")
            self.readout.setText("等待数据…")
            self.cursor_label.setText("游标：将鼠标移到曲线上可读数")
            self._sync_quad_sim({})
            return
        i = len(ds) - 1 if idx is None else max(0, min(int(idx), len(ds) - 1))
        res = self.results or {}

        def d(arr, k):
            return math.degrees(float(arr[k])) if arr is not None else math.nan

        def f(v):
            return "     —  " if not math.isfinite(v) else f"{v:8.2f}"

        lines = [
            f"t = {ds.t[i]:7.2f} s  ({i + 1}/{ds.n})",
            "         φ(°)     θ(°)",
        ]
        ref_r = d(ds.roll_px4, i) if ds.has_ref else math.nan
        ref_p = d(ds.pitch_px4, i) if ds.has_ref else math.nan
        yaw_deg = self._relative_yaw_deg(ds, i)
        if ds.has_ref:
            lines.append(f"PX4  {f(ref_r)} {f(ref_p)}")
        if "cf" in res:
            lines.append(f"CF   {f(res['cf'][0][i])} {f(res['cf'][1][i])}")
        if "kf" in res:
            lines.append(f"KF   {f(res['kf'][0][i])} {f(res['kf'][1][i])}")
        if "adcf" in res:
            lines.append(f"A-CF {f(res['adcf'][0][i])} {f(res['adcf'][1][i])}")
        if yaw_deg is not None:
            lines.append(f"偏航 ψ(相对起始) = {yaw_deg:+.1f}°")
        self.readout.setText("\n".join(lines))

        # 姿态指示：优先 PX4，其次互补
        if ds.has_ref and math.isfinite(ref_r) and math.isfinite(ref_p):
            self.horizon.set_attitude(ref_r, ref_p)
            self.horizon_caption.setText("姿态指示（参考源：PX4）")
        elif "cf" in res:
            self.horizon.set_attitude(res["cf"][0][i], res["cf"][1][i])
            self.horizon_caption.setText("姿态指示（参考源：互补滤波）")
        else:
            self.horizon.set_attitude(None)
            self.horizon_caption.setText("姿态指示（无参考）")

        if cursor:
            self.cursor_label.setText(f"游标 t = {ds.t[i]:.2f} s（样本 {i + 1}）")

        values = {}
        if ds.has_ref and math.isfinite(ref_r) and math.isfinite(ref_p):
            values["px4"] = (ref_r, ref_p)
        for key in ("cf", "kf", "adcf", "gyro", "acc"):
            if key in res:
                values[key] = (float(res[key][0][i]), float(res[key][1][i]))
        self._sync_quad_sim(values, yaw_deg or 0.0)


    # =====================================================================
    #  四旋翼姿态仿真窗口
    # =====================================================================
    def _open_quad_sim(self) -> None:
        if self._quad_win is None:
            self._quad_win = QuadrotorWindow(
                on_source_changed=lambda: self._update_readout(self._cursor_idx))
        self._quad_win.show()
        self._quad_win.raise_()
        self._quad_win.activateWindow()
        self._update_readout(self._cursor_idx)

    @staticmethod
    def _relative_yaw_deg(ds, i: int):
        """偏航角（度），相对数据中第一个有效偏航样本；无偏航数据返回 None。

        无磁罗盘时 PX4 偏航的绝对零点任意，相对起始方向更适合演示左右转动。
        """
        yaw = getattr(ds, "yaw_px4", None)
        if yaw is None or i >= len(yaw) or not math.isfinite(float(yaw[i])):
            return None
        finite = np.isfinite(yaw)
        if not finite.any():
            return None
        yaw0 = float(yaw[int(np.argmax(finite))])
        rel = math.degrees(float(yaw[i]) - yaw0)
        return (rel + 180.0) % 360.0 - 180.0

    def _sync_quad_sim(self, values: dict, yaw_deg: float = 0.0) -> None:
        win = self._quad_win
        if win is None:
            return
        labels = dict(QuadrotorWindow.SOURCES)
        key = win.source_key
        if key in values:
            roll, pitch = values[key]
            win.set_attitude(roll, pitch, labels.get(key, key), yaw_deg)
            return
        # 所选数据源暂无数据时按 PX4 -> CF -> KF 顺序回退
        for fallback in ("px4", "cf", "kf", "adcf", "gyro", "acc"):
            if fallback in values:
                roll, pitch = values[fallback]
                win.set_attitude(roll, pitch, labels.get(fallback, fallback), yaw_deg)
                return
        win.set_attitude(None, None)

    # =====================================================================
    #  冻结 A/B
    # =====================================================================
    def _on_freeze_toggled(self, checked: bool) -> None:
        if checked:
            if self.results is None or self.ds is None or len(self.ds) == 0:
                self.freeze_btn.setChecked(False)
                return
            snap = {k: (np.array(self.results[k][0], copy=True), np.array(self.results[k][1], copy=True))
                    for k in ("cf", "kf") if k in self.results}
            p = self._current_params()
            self.frozen = {"res": snap, "tau": p["tau"], "q1": p["q1"], "q2": p["q2"], "r": p["r"]}
            self.freeze_btn.setText("清除冻结")
            self.frozen_label.setText(
                f"已冻结参照：CF(τ={p['tau']:.3f}) / KF(r={p['r']:.1f})\n改参数后虚线保持不动。")
            self.statusBar().showMessage("已冻结当前 CF / KF 曲线为参照（虚线）", 4000)
        else:
            self.frozen = None
            self.freeze_btn.setText("冻结 A/B")
            self.frozen_label.setText("")
            self.statusBar().showMessage("已清除冻结参照", 3000)
        self._apply_frozen()

    # =====================================================================
    #  数据源 & 模式
    # =====================================================================
    def _refresh_ports(self) -> None:
        self.port_combo.clear()
        if list_ports is None:
            self.port_combo.addItem("未安装 pyserial", None)
            return
        ports = list(list_ports.comports())
        for p in ports:
            desc = (p.description or "").strip()
            text = f"{p.device}  {desc}" if desc and desc != p.device else f"{p.device}"
            self.port_combo.addItem(text, p.device)
        if not ports:
            self.port_combo.addItem("未发现串口", None)

    def _on_mode_changed(self, idx: int) -> None:
        new_mode = ("offline", "serial", "udp", "hil")[idx]
        if new_mode == self.mode:
            return
        if self.worker is not None or self.live_connected:
            self._disconnect_live()
        self._set_playing(False)
        self.mode = new_mode
        self._sync_mode_widgets()
        self._update_info()
        self._update_button_states()

    def _sync_mode_widgets(self) -> None:
        is_serial = self.mode in ("serial", "hil")
        is_live = self.mode in ("serial", "udp", "hil")
        connected = self.live_connected
        for w in (self.port_combo, self.refresh_btn, self.baud_combo):
            w.setEnabled(is_serial and not connected and self.worker is None)
        self.connect_btn.setEnabled(is_live)
        self.connect_btn.setText("断开" if connected else "连接")
        self.mode_combo.setEnabled(not connected and self.worker is None)
        self.open_btn.setEnabled(not connected)
        self.record_btn.setEnabled(connected)
        self.record_btn.setText("■ 停止采集并回放" if self.recorder is not None else "● 开始采集")
        self.hil_reset_btn.setVisible(self.mode == "hil")
        self.scene_btn.setVisible(self.mode == "hil")
        self.hil_reset_btn.setEnabled(self.mode == "hil" and connected)
        if self.mode == "udp":
            self.port_combo.setToolTip("UDP 模式固定监听 udpin:0.0.0.0:14550")
        elif self.mode == "hil":
            self.port_combo.setToolTip("HITL 仿真：选择飞控 COM 口（飞控须为 HIL 机架，关闭 CopterSim/QGC）")
        else:
            self.port_combo.setToolTip("选择飞控对应的 COM 口（USB 连接）")

    def _on_open_file(self) -> None:
        if self.recorder is not None:
            QMessageBox.information(self, "提示", "正在采集中，请先停止采集。")
            return
        start_dir = str(config.DATA_DIR if config.DATA_DIR.exists() else Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self, "打开姿态数据文件", start_dir,
            "姿态数据 (*.mat *.bin *.csv);;MATLAB 数据 (*.mat);;Pixhawk 二进制日志 (*.bin);;CSV (*.csv);;所有文件 (*.*)")
        if path:
            self._load_file(path)

    def _set_mode_offline(self) -> None:
        self.mode = "offline"
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(0)
        self.mode_combo.blockSignals(False)

    def _clear_data_view(self) -> None:
        self.ds = None
        self.results = None
        self.rows = []
        self.suite = None
        self.frozen = None
        self._cursor_idx = None
        self.freeze_btn.blockSignals(True)
        self.freeze_btn.setChecked(False)
        self.freeze_btn.setText("冻结 A/B")
        self.freeze_btn.blockSignals(False)
        self.frozen_label.setText("")
        for ln in self._cur_lines:
            ln.setVisible(False)
        self._reset_playback()
        self._refresh_plots()
        self._fill_metrics_table()
        self._update_info()
        self._update_readout(None)
        self._update_button_states()

    def _load_file(self, path: str) -> bool:
        if self.recorder is not None:
            QMessageBox.information(self, "提示", "正在采集中，请先停止采集。")
            return False
        if self.worker is not None or self.live_connected:
            self._disconnect_live()
        try:
            ds = load_any(path)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法读取文件：\n{path}\n\n{e}")
            return False
        self._set_mode_offline()
        self._sync_mode_widgets()
        self._clear_data_view()
        self.ds = ds
        self._cursor_idx = None
        for ln in self._cur_lines:
            ln.setVisible(False)
        self._recompute()
        self._reset_playback()  # 回到开头，读数/姿态仪显示首帧，按播放开始回放
        self.statusBar().showMessage(
            f"已加载 {ds.name}：{ds.n} 样本，{ds.duration:.1f} s，{ds.fs:.1f} Hz"
            f"{'（含 PX4 参考姿态）' if ds.has_ref else '（无 PX4 参考姿态）'}", 6000)
        return True

    # =====================================================================
    #  实机采集
    # =====================================================================
    @staticmethod
    def _new_live_buf() -> dict:
        return dict(
            t=[], ax=[], ay=[], az=[], gx=[], gy=[], gz=[],
            px4r=[], px4p=[], px4y=[],
            res={"acc": ([], []), "gyro": ([], []), "cf": ([], []), "kf": ([], []), "adcf": ([], [])},
        )

    def _on_connect_clicked(self) -> None:
        if self.worker is not None or self.live_connected:
            self._disconnect_live()
            return
        if self.recorder is not None:
            self._on_record_clicked()
        if self.mode in ("serial", "hil"):
            dev = self.port_combo.currentData()
            if not dev:
                QMessageBox.information(self, "提示", "未选择串口，请点击“刷新串口”后选择飞控对应的 COM 口。")
                return
            conn_str, baud = str(dev), int(self.baud_combo.currentText())
        else:
            conn_str, baud = "udpin:0.0.0.0:14550", None
        self._start_live(conn_str, baud)

    def _start_live(self, conn_str: str, baud: Optional[int]) -> None:
        self.live_connected = False
        self._live_pending = []
        self.live_buf = self._new_live_buf()
        self._live_tick_count = 0
        self._clear_data_view()
        self.suite = None
        self._sync_mode_widgets()
        self.connect_btn.setEnabled(False)
        self.connect_btn.setText("连接中…")
        self.mode_combo.setEnabled(False)
        self.record_btn.setEnabled(False)

        if self.mode == "hil":
            worker = HilWorker(conn_str, baud, parent=self)
            worker.sig_sim_state.connect(self._on_hil_state)
        else:
            worker = MavlinkWorker(conn_str, baud, parent=self)
        worker.sig_status.connect(self._on_live_status)
        worker.sig_connected.connect(self._on_live_connected)
        worker.sig_error.connect(self._on_live_error)
        worker.sig_batch.connect(self._on_live_batch)
        self.worker = worker
        self.statusBar().showMessage(f"正在连接 {conn_str} …")
        worker.start()

    def _on_live_status(self, text: str) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        self.statusBar().showMessage(text, 5000)

    def _on_live_connected(self, info: str) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        self.live_connected = True
        p = self._current_params()
        self.suite = EstimatorSuite(tau=p["tau"], q1=p["q1"], q2=p["q2"], r=p["r"],
                                    use_adcf=p["use_adcf"])
        self.results = None
        self.rows = []
        self._set_adcf_legend(p["use_adcf"])
        self._sync_mode_widgets()
        if self.mode == "hil":
            self._open_flight_scene()
        self.statusBar().showMessage(f"{info} ｜ 正在等待 IMU 数据（ATTITUDE / HIGHRES_IMU @50Hz）…", 6000)

    def _on_live_error(self, msg: str) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        self._disconnect_live()
        QMessageBox.warning(self, "连接失败", msg)
        self.statusBar().showMessage("连接失败", 5000)

    def _on_live_batch(self, batch: list) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        if self.live_connected and batch:
            self._live_pending.extend(batch)

    def _on_hil_state(self, st: dict) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        scene = getattr(self, "flight_scene", None)
        if scene is not None:
            scene.set_state(st)
        unity_link.send_state(st)   # UDP 19090 广播给 Unity 场景
        pos, vel, motor = st["pos"], st["vel"], st["motor"]
        self.status_info.setText(
            f"HITL仿真 ｜ {'已解锁' if st['armed'] else '未解锁'}"
            f"{'·地面' if st['on_ground'] else ''} ｜ 高度 {-pos[2]:.1f} m"
            f" ｜ 位置 N{pos[0]:.0f} E{pos[1]:.0f}"
            f" ｜ 电机 {'/'.join(f'{m:.2f}' for m in motor)}")

    def _open_flight_scene(self) -> None:
        scene = getattr(self, "flight_scene", None)
        if scene is None:
            scene = FlightSceneWindow()
            self.flight_scene = scene
        scene.show()
        scene.raise_()
        scene.activateWindow()

    def _on_hil_reset(self) -> None:
        if isinstance(self.worker, HilWorker):
            self.worker.request_reset()

    def _disconnect_live(self) -> None:
        self.live_connected = False
        self._live_pending = []
        worker = self.worker
        self.worker = None
        if worker is not None:
            try:
                worker.stop()
                worker.wait(2500)
            except Exception:
                pass
        self.connect_btn.setEnabled(self.mode in ("serial", "udp", "hil"))
        self.connect_btn.setText("连接")
        self.mode_combo.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.record_btn.setEnabled(False)
        self._sync_mode_widgets()

    def _on_record_clicked(self) -> None:
        if self.recorder is None:
            if not self.live_connected:
                return
            config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            path = config.RESULTS_DIR / f"实机采集_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            try:
                self.recorder = CSVRecorder(path)
            except Exception as e:
                QMessageBox.warning(self, "无法录制", f"无法创建录制文件：\n{path}\n{e}")
                return
            self.record_btn.setText("■ 停止采集并回放")
            self.statusBar().showMessage(f"正在录制：{path.name} —— 可手持飞控绕三轴缓慢转动", 8000)
            return

        # 停止录制
        rec = self.recorder
        self.recorder = None
        rec.close()
        path_s, count = str(rec.path), rec.count
        if self.live_connected:
            self._disconnect_live()
        self.record_btn.setText("● 开始采集")
        self._sync_mode_widgets()
        if count < 10:
            QMessageBox.information(self, "提示", f"本次只采集到 {count} 个样本，数据太少，未自动载入回放。")
            return
        if self._load_file(path_s):
            self.statusBar().showMessage(f"采集完成：{Path(path_s).name}（{count} 样本），已自动载入离线回放", 8000)

    def _on_live_tick(self) -> None:
        if not self.live_connected or self.worker is None or self.suite is None:
            return
        if not self._live_pending:
            return
        batch = self._live_pending
        self._live_pending = []
        buf = self.live_buf
        suite = self.suite
        rec = self.recorder
        res_lists = buf["res"]
        n_before = len(buf["t"])

        for (t, ax, ay, az, gx, gy, gz, r, p, y) in batch:
            if len(buf["t"]) >= MAX_LIVE_SAMPLES:
                break
            dt = (t - buf["t"][-1]) if buf["t"] else 0.004
            if not (0.0 < dt <= 1.0):
                dt = 0.02
            out = suite.step(dt, ax, ay, az, gx, gy, gz)
            buf["t"].append(t)
            buf["ax"].append(ax); buf["ay"].append(ay); buf["az"].append(az)
            buf["gx"].append(gx); buf["gy"].append(gy); buf["gz"].append(gz)
            buf["px4r"].append(r); buf["px4p"].append(p); buf["px4y"].append(y)
            for k, (phi, theta) in out.items():
                res_lists[k][0].append(phi * RAD2DEG)
                res_lists[k][1].append(theta * RAD2DEG)
            if rec is not None:
                rec.write(t, ax, ay, az, gx, gy, gz, r, p, y)

        if len(buf["t"]) == n_before:
            return

        has_ref = bool(np.isfinite(np.asarray(buf["px4r"], dtype=float)).any())
        has_yaw = bool(np.isfinite(np.asarray(buf["px4y"], dtype=float)).any())
        ds = Dataset(
            name="实机采集", t=buf["t"], ax=buf["ax"], ay=buf["ay"], az=buf["az"],
            gx=buf["gx"], gy=buf["gy"], gz=buf["gz"],
            roll_px4=buf["px4r"] if has_ref else None,
            pitch_px4=buf["px4p"] if has_ref else None,
            yaw_px4=buf["px4y"] if has_yaw else None,
            source="live",
        )
        self.ds = ds
        keys = ["acc", "gyro", "cf", "kf"] + (["adcf"] if suite.adcf is not None else [])
        self.results = {k: (np.asarray(res_lists[k][0], dtype=float),
                            np.asarray(res_lists[k][1], dtype=float)) for k in keys}

        self._live_tick_count += 1
        if self._live_tick_count % 5 == 0 or len(ds) < 30:
            self.rows = compute_metrics(ds, self.results, self._current_params()["t0"])
            self._fill_metrics_table()
        self._update_info()
        self._refresh_plots()
        self._update_readout(None)

    # =====================================================================
    #  导出
    # =====================================================================
    def _meta_lines(self) -> List[str]:
        p = self._current_params()
        ds = self.ds
        lines = [
            f"AttitudeLab GCS 导出 时间={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"数据文件={ds.name if ds else '-'} 样本数={ds.n if ds else 0} 采样率={ds.fs:.2f}Hz"
            if ds else "数据文件=-",
            f"tau={p['tau']:.4f}s q1={p['q1']:.4f} q2={p['q2']:.4f} r={p['r']:.2f} "
            f"自适应互补={'开' if p['use_adcf'] else '关'} 指标统计起点={p['t0']:.1f}s",
        ]
        return lines

    def _export_metrics(self) -> None:
        if not self.rows:
            QMessageBox.information(self, "提示", "当前没有可导出的指标，请先加载数据。")
            return
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.RESULTS_DIR / f"指标_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出指标 CSV", str(default), "CSV (*.csv)")
        if not path:
            return
        try:
            save_metrics_csv(path, self.rows, self._meta_lines())
        except Exception as e:
            QMessageBox.warning(self, "导出失败", str(e))
            return
        self.statusBar().showMessage(f"指标已导出：{path}", 6000)

    def _export_results(self) -> None:
        if not self.results or self.ds is None:
            QMessageBox.information(self, "提示", "当前没有结果可导出，请先加载数据。")
            return
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.RESULTS_DIR / f"估计结果_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出结果 CSV", str(default), "CSV (*.csv)")
        if not path:
            return
        try:
            save_results_csv(path, self.ds, self.results, self._meta_lines())
        except Exception as e:
            QMessageBox.warning(self, "导出失败", str(e))
            return
        self.statusBar().showMessage(f"估计结果已导出：{path}", 6000)

    def _export_png(self) -> None:
        if self.ds is None or len(self.ds) == 0:
            QMessageBox.information(self, "提示", "当前没有曲线可导出，请先加载数据。")
            return
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.RESULTS_DIR / f"曲线_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path, _ = QFileDialog.getSaveFileName(self, "导出曲线 PNG", str(default), "PNG 图片 (*.png)")
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            exporter = ImageExporter(self.gl.scene())
            exporter.parameters()["width"] = 1400
            exporter.export(path)
        except Exception:
            pix = self.gl.grab()
            pix.save(path)
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"曲线图已导出：{path}", 6000)

    # =====================================================================
    #  关闭
    # =====================================================================
    def closeEvent(self, ev) -> None:  # noqa: N802
        self._play_timer.stop()
        if self._quad_win is not None:
            self._quad_win._force_close = True
            self._quad_win.close()
            self._quad_win = None
        try:
            if self.recorder is not None:
                self.recorder.close()
                self.recorder = None
        except Exception:
            pass
        try:
            self._disconnect_live()
        except Exception:
            pass
        super().closeEvent(ev)
