"""全局配置：参数默认值、颜色、标签。"""

import sys
from pathlib import Path

APP_TITLE = "姿态估计对比与滤波整定地面站  AttitudeLab GCS"

# PyInstaller 打包后 __file__ 在临时解压目录，改用 exe 所在目录
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# ---- 滤波/估计器默认参数（来自课程讲义 e4 实验包） ----
DEFAULTS = dict(
    tau=0.1,          # 互补滤波时间常数 τ (s)，讲义默认 0.1；分析实验用 0.01/0.1/1
    tau_min=0.001,
    tau_max=2.0,
    q1=0.08,          # 卡尔曼：陀螺零偏过程噪声（讲义 w(1)）
    q2=0.01,          # 卡尔曼：归一化重力向量过程噪声（讲义 w(2)）
    r=50.0,           # 卡尔曼：加速度计量测噪声（讲义 v）
    p0=100.0,         # 初始协方差 P0 = p0 * I6（讲义）
    metric_t0=1.0,    # 指标统计起点 (s)，跳过初始收敛段
    use_adcf=False,   # 是否启用自适应互补滤波（进阶）
)

# ---- 估计器键名（内部）与显示名 ----
KEYS = ("cf", "kf", "adcf", "gyro", "acc")
LABELS = {
    "px4": "PX4 估计",
    "cf": "互补滤波 CF",
    "kf": "卡尔曼滤波 KF",
    "adcf": "自适应互补 A-CF",
    "gyro": "陀螺积分",
    "acc": "加速度计解算",
}

# ---- 曲线颜色（浅色背景） ----
COLORS = {
    "px4": (25, 25, 25),
    "cf": (214, 39, 40),
    "kf": (31, 119, 180),
    "adcf": (148, 103, 189),
    "gyro": (44, 160, 44),
    "acc": (255, 127, 14),
}

# 曲线线宽
WIDTHS = {
    "px4": 1.4,
    "cf": 1.7,
    "kf": 1.7,
    "adcf": 1.5,
    "gyro": 1.1,
    "acc": 1.0,
}

# 半透明曲线（px4 略透明，避免完全遮住其下的 CF/KF；噪声大的两路用半透明）
ALPHA = {"px4": 170, "gyro": 185, "acc": 155}

# CSV 录制/回放列名
CSV_COLUMNS = ["t_us", "ax", "ay", "az", "gx", "gy", "gz",
               "roll_px4", "pitch_px4", "yaw_px4"]
