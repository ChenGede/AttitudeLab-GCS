"""数据读取/保存：课程包 .mat、.bin，录制/回放 .csv，结果/指标导出。"""

from __future__ import annotations

import csv
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config


def _to_float_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a


def _as_ref(arr: Optional[np.ndarray], n: int) -> Optional[np.ndarray]:
    """把参考姿态列转为长度 n 的数组；全为 NaN 时返回 None。"""
    if arr is None:
        return None
    a = np.asarray(arr, dtype=float).ravel()
    if a.size != n:
        raise ValueError(f"参考姿态列长度不一致：{a.size} != {n}")
    if not np.isfinite(a).any():
        return None
    return a


def _time_from_stamp(stamp: np.ndarray, unit_hint: Optional[str] = None) -> np.ndarray:
    """把时间戳转为从 0 开始的秒。自动判断 µs / s；stamp 可为 float。"""
    s = np.asarray(stamp, dtype=float).ravel()
    n = s.size
    if n == 0:
        return s
    if n == 1:
        return np.zeros(1, dtype=float)
    diffs = np.diff(s)
    med = float(np.median(diffs)) if diffs.size else 0.0
    if unit_hint == "us":
        scale = 1e-6
    elif unit_hint == "s":
        scale = 1.0
    else:
        scale = 1e-6 if abs(med) > 1.0 else 1.0
    t = (s - s[0]) * scale
    t[0] = 0.0
    return t


@dataclass(eq=False)
class Dataset:
    name: str
    t: np.ndarray
    ax: np.ndarray
    ay: np.ndarray
    az: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray
    roll_px4: Optional[np.ndarray] = None
    pitch_px4: Optional[np.ndarray] = None
    yaw_px4: Optional[np.ndarray] = None
    source: str = ""

    def __post_init__(self) -> None:
        self.t = _to_float_array(self.t)
        self.ax = _to_float_array(self.ax)
        self.ay = _to_float_array(self.ay)
        self.az = _to_float_array(self.az)
        self.gx = _to_float_array(self.gx)
        self.gy = _to_float_array(self.gy)
        self.gz = _to_float_array(self.gz)
        n = self.t.size
        for nm in ("ax", "ay", "az", "gx", "gy", "gz"):
            if getattr(self, nm).size != n:
                raise ValueError(f"数据列长度不一致：{nm}")
        self.roll_px4 = _as_ref(self.roll_px4, n)
        self.pitch_px4 = _as_ref(self.pitch_px4, n)
        self.yaw_px4 = _as_ref(self.yaw_px4, n)

        dt = np.zeros(n, dtype=float)
        if n > 1:
            dt[1:] = np.diff(self.t)
            dt[0] = dt[1]
            # 防止异常时间戳产生极端步长
            dt = np.clip(dt, 0.0, 1.0)
        else:
            dt[:] = 0.004
        self._dt = dt

    # ---- 基本属性 ----
    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def n(self) -> int:
        return int(self.t.size)

    @property
    def dt(self) -> np.ndarray:
        return self._dt

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.n > 0 else 0.0

    @property
    def fs(self) -> float:
        if self.n < 2:
            return 0.0
        pos = self._dt[self._dt > 0]
        if pos.size == 0:
            return 0.0
        med = float(np.median(pos))
        return 1.0 / med if med > 0 else 0.0

    @property
    def has_ref(self) -> bool:
        return self.roll_px4 is not None and self.pitch_px4 is not None


# ----------------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------------

def load_mat(path) -> Dataset:
    from scipy.io import loadmat

    path = Path(path)
    d = loadmat(str(path), squeeze_me=True)
    need = ["ax", "ay", "az", "gx", "gy", "gz", "timestamp"]
    missing = [k for k in need if k not in d]
    if missing:
        raise ValueError(f"{path.name} 缺少字段：{', '.join(missing)}")
    ax, ay, az = (_to_float_array(d[k]) for k in ("ax", "ay", "az"))
    gx, gy, gz = (_to_float_array(d[k]) for k in ("gx", "gy", "gz"))
    t = _time_from_stamp(_to_float_array(d["timestamp"]))

    roll = d.get("phi_px4", d.get("roll_px4"))
    pitch = d.get("theta_px4", d.get("pitch_px4"))
    yaw = d.get("psi_px4", d.get("yaw_px4"))
    return Dataset(
        name=path.name, t=t, ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz,
        roll_px4=roll, pitch_px4=pitch, yaw_px4=yaw, source=str(path),
    )


_BIN_DTYPES = {1: "<f8", 2: "<f4", 3: "<i4", 4: "<u4", 5: "<i2", 6: "<u2", 7: "<i1", 8: "<u1"}


def load_bin(path) -> Dataset:
    """读取课程包 Pixhawk 日志二进制 .bin（MWLOGV 头 + 记录流，对应 px4_read_binary_file.m）。

    期望每记录 9 列：ax, ay, az, gx, gy, gz, phi_px4, theta_px4, timestamp(µs)。
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 16 or not raw[:6] == b"MWLOGV":
        raise ValueError(f"{path.name} 不是 MWLOGV 格式的日志文件")
    numflds = raw[12]
    typefld = raw[13]
    if typefld not in _BIN_DTYPES:
        raise ValueError(f"{path.name} 不支持的字段类型编码 {typefld}（embedded.fi 等无法直接读取）")
    if numflds < 9:
        raise ValueError(f"{path.name} 字段数只有 {numflds}，至少需要 9 列（ax..gz, roll, pitch, timestamp）")
    dtype = np.dtype(_BIN_DTYPES[typefld])
    rec_bytes = numflds * dtype.itemsize
    body = raw[16:]
    nrec = len(body) // rec_bytes
    if nrec <= 0:
        raise ValueError(f"{path.name} 无有效记录")
    arr = np.frombuffer(body[: nrec * rec_bytes], dtype=dtype).reshape(nrec, numflds).astype(float)
    ax, ay, az, gx, gy, gz = (arr[:, i] for i in range(6))
    roll, pitch = arr[:, 6], arr[:, 7]
    t = _time_from_stamp(arr[:, 8], unit_hint="us")
    return Dataset(
        name=path.name, t=t, ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz,
        roll_px4=roll, pitch_px4=pitch, source=str(path),
    )


def _norm_key(k: str) -> str:
    return k.strip().lower().replace(" ", "").replace("(rad)", "").replace("(°", "")


def load_csv(path) -> Dataset:
    """读取 CSV（录制文件/自行整理的日志）。空白或 nan 均视为缺失。"""
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path.name} 是空文件")
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise ValueError(f"{path.name} 缺少表头")
    fmap = {_norm_key(k): k for k in reader.fieldnames if k}

    def col(*names):
        for nm in names:
            if nm in fmap:
                return fmap[nm]
        return None

    colmap = {
        "ax": col("ax"), "ay": col("ay"), "az": col("az"),
        "gx": col("gx"), "gy": col("gy"), "gz": col("gz"),
    }
    missing = [k for k, v in colmap.items() if v is None]
    if missing:
        raise ValueError(f"{path.name} 缺少列：{', '.join(missing)}")

    def parse(v) -> float:
        if v is None:
            return math.nan
        s = str(v).strip()
        if s == "" or s.lower() in ("nan", "none", "null"):
            return math.nan
        return float(s)

    data = {k: [] for k in colmap}
    roll, pitch, yaw, tcol = [], [], [], []
    c_roll = col("roll_px4", "phi_px4")
    c_pitch = col("pitch_px4", "theta_px4")
    c_yaw = col("yaw_px4", "psi_px4")
    c_time = col("t_us", "t_us_rel", "timestamp_us", "time_us", "timestamp", "t_s", "t", "time", "time_s")

    for row in reader:
        for k, c in colmap.items():
            data[k].append(parse(row.get(c)))
        roll.append(parse(row.get(c_roll)) if c_roll else math.nan)
        pitch.append(parse(row.get(c_pitch)) if c_pitch else math.nan)
        yaw.append(parse(row.get(c_yaw)) if c_yaw else math.nan)
        tcol.append(parse(row.get(c_time)) if c_time else math.nan)

    n = len(data["ax"])
    if n == 0:
        raise ValueError(f"{path.name} 没有数据行")
    if c_time is None:
        t = np.arange(n, dtype=float) * 0.004
    else:
        ta = np.asarray(tcol, dtype=float)
        hint = "us" if c_time in ("t_us", "t_us_rel", "timestamp_us", "time_us") else None
        t = _time_from_stamp(ta, unit_hint=hint)
        t = np.nan_to_num(t, nan=0.0)

    return Dataset(
        name=path.name, t=t,
        ax=data["ax"], ay=data["ay"], az=data["az"],
        gx=data["gx"], gy=data["gy"], gz=data["gz"],
        roll_px4=roll, pitch_px4=pitch, yaw_px4=yaw, source=str(path),
    )


def load_any(path) -> Dataset:
    ext = Path(path).suffix.lower()
    if ext == ".mat":
        return load_mat(path)
    if ext == ".bin":
        return load_bin(path)
    if ext in (".csv", ".txt"):
        return load_csv(path)
    raise ValueError(f"不支持的文件类型：{ext}（支持 .mat / .bin / .csv）")


# ----------------------------------------------------------------------------
# 录制 / 导出
# ----------------------------------------------------------------------------

class CSVRecorder:
    """实机采集时的 CSV 录制器：列格式与回放读取格式一致（roll/pitch/yaw 单位 rad）。"""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(config.CSV_COLUMNS)
        self._t0: Optional[float] = None
        self.count = 0
        self._pending = 0

    def write(self, t: float, ax, ay, az, gx, gy, gz, roll_px4, pitch_px4,
              yaw_px4=None) -> None:
        if self._t0 is None:
            self._t0 = float(t)
        t_us = int(round((float(t) - self._t0) * 1e6))
        row = [t_us, f"{ax:.6f}", f"{ay:.6f}", f"{az:.6f}", f"{gx:.6f}", f"{gy:.6f}", f"{gz:.6f}"]
        row.append("" if roll_px4 is None or not math.isfinite(roll_px4) else f"{roll_px4:.7f}")
        row.append("" if pitch_px4 is None or not math.isfinite(pitch_px4) else f"{pitch_px4:.7f}")
        row.append("" if yaw_px4 is None or not math.isfinite(yaw_px4) else f"{yaw_px4:.7f}")
        self._w.writerow(row)
        self.count += 1
        self._pending += 1
        if self._pending >= 50:
            self._f.flush()
            self._pending = 0

    def close(self) -> None:
        try:
            self._f.flush()
            self._f.close()
        except Exception:
            pass


def save_results_csv(path, ds: Dataset, results_deg: Dict[str, Tuple[np.ndarray, np.ndarray]],
                     meta: Sequence[str] = ()) -> None:
    """导出全部估计器结果 CSV（角度单位：度）。"""
    path = Path(path)
    keys = [k for k in ("cf", "kf", "adcf", "gyro", "acc") if k in results_deg]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        for m in meta:
            f.write(f"# {m}\n")
        w = csv.writer(f)
        header = ["t_s"]
        for k in keys:
            header += [f"{k}_roll_deg", f"{k}_pitch_deg"]
        if ds.has_ref:
            header += ["px4_roll_deg", "px4_pitch_deg"]
        w.writerow(header)
        n = len(ds)
        for i in range(n):
            row = [f"{ds.t[i]:.6f}"]
            for k in keys:
                row.append(f"{results_deg[k][0][i]:.5f}")
                row.append(f"{results_deg[k][1][i]:.5f}")
            if ds.has_ref:
                row.append(f"{math.degrees(ds.roll_px4[i]):.5f}")
                row.append(f"{math.degrees(ds.pitch_px4[i]):.5f}")
            w.writerow(row)


def save_metrics_csv(path, rows: Sequence[dict], meta: Sequence[str] = ()) -> None:
    """导出指标表 CSV。"""
    path = Path(path)

    def fmt(v, nd=3):
        return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        for m in meta:
            f.write(f"# {m}\n")
        w = csv.writer(f)
        w.writerow(["估计器", "RMSE_roll_deg", "RMSE_pitch_deg", "MAE_deg", "MaxAbsErr_deg", "NoiseStd_deg", "状态"])
        for r in rows:
            w.writerow([
                r.get("label", r.get("key", "")), fmt(r.get("rmse_roll")), fmt(r.get("rmse_pitch")),
                fmt(r.get("mae")), fmt(r.get("max_err")), fmt(r.get("noise_std")), r.get("status", ""),
            ])
