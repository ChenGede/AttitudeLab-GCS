"""指标计算：各估计器相对 PX4 参考姿态的误差与平滑度指标。"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from . import config


def _fmt_status(roll: np.ndarray, max_err: float | None) -> str:
    if not np.isfinite(roll).all():
        return "含无效值"
    if max_err is not None and max_err > 60.0:
        return "误差过大"
    return "正常"


def compute_metrics(ds, results_deg: Dict[str, Tuple[np.ndarray, np.ndarray]],
                    t0: float = 0.0) -> List[dict]:
    """对每个估计器计算指标。

    参数
    ----
    ds : Dataset
    results_deg : {key: (roll_deg, pitch_deg)}
    t0 : 统计起始时间（s），跳过初始收敛段；有效样本不足时自动退化为全段。

    指标定义（角度单位：度）：
      RMSE_roll / RMSE_pitch : 相对 PX4 上报姿态的均方根误差
      MAE                    : roll/pitch 两轴合并的平均绝对误差
      MaxAbsErr              : 两轴最大绝对误差
      NoiseStd               : 0.5*(std(diff(roll)) + std(diff(pitch)))，衡量曲线抖动/平滑度
    """
    n = len(ds)
    rows: List[dict] = []
    order = ["cf", "kf", "adcf", "gyro", "acc"]

    if n == 0:
        return rows

    mask = ds.t >= float(t0)
    if int(mask.sum()) < 5:
        mask = np.ones(n, dtype=bool)
    m = int(mask.sum())

    has_ref = ds.has_ref
    if has_ref:
        ref_r = np.degrees(ds.roll_px4)[mask]
        ref_p = np.degrees(ds.pitch_px4)[mask]

    for key in order:
        if key not in results_deg:
            continue
        roll = np.asarray(results_deg[key][0], dtype=float)[mask]
        pitch = np.asarray(results_deg[key][1], dtype=float)[mask]
        row = dict(key=key, label=config.LABELS.get(key, key),
                   rmse_roll=None, rmse_pitch=None, mae=None, max_err=None,
                   noise_std=None, status="", n=int(m))

        # 平滑度/抖动指标（不依赖参考）
        if roll.size >= 3 and np.isfinite(roll).all() and np.isfinite(pitch).all():
            sr = float(np.std(np.diff(roll)))
            sp = float(np.std(np.diff(pitch)))
            row["noise_std"] = 0.5 * (sr + sp)

        if has_ref:
            er = roll - ref_r
            ep = pitch - ref_p
            both_ok = np.isfinite(er) & np.isfinite(ep)
            if both_ok.any():
                er_v = er[both_ok]
                ep_v = ep[both_ok]
                row["rmse_roll"] = float(np.sqrt(np.mean(er_v ** 2)))
                row["rmse_pitch"] = float(np.sqrt(np.mean(ep_v ** 2)))
                row["mae"] = float(np.mean((np.abs(er_v) + np.abs(ep_v)) / 2.0))
                mx = float(max(np.max(np.abs(er_v)), np.max(np.abs(ep_v))))
                row["max_err"] = mx
            else:
                mx = None
        else:
            mx = None

        row["status"] = _fmt_status(roll, mx)
        rows.append(row)
    return rows


def noise_metric_deg(roll_deg: np.ndarray, pitch_deg: np.ndarray) -> float:
    """单路信号的抖动/平滑度指标（供扫参等复用）。"""
    if roll_deg.size < 3:
        return math.nan
    return 0.5 * (float(np.std(np.diff(roll_deg))) + float(np.std(np.diff(pitch_deg))))
