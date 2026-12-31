"""姿态估计器集合（全部按课程讲义第 4 章 / 实验包 e4 的公式移植）。

坐标/符号约定与讲义一致：
  phi(roll)  = -asin(ay / (g * cos(theta)))
  theta(pitch) = asin(ax / g)
  陀螺积分：phi += gx*dt, theta += gy*dt
  互补滤波：theta_cf = tau/(tau+dt)*(theta_prev + gy*dt) + dt/(tau+dt)*theta_am
  卡尔曼：6 状态（陀螺零偏 3 + 归一化重力向量 3），移植自 e4.3/Attitude_ekf.m
所有 step() 返回弧度 (phi, theta)。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

_RAD2DEG = 180.0 / math.pi


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def acc_angles(ax: float, ay: float, az: float) -> Tuple[float, float]:
    """由加速度计计算 (phi, theta)，弧度。对应讲义式 (4-1)。"""
    g = math.sqrt(ax * ax + ay * ay + az * az)
    if g < 1e-6:
        return math.nan, math.nan
    theta = math.asin(_clip(ax / g, -1.0, 1.0))
    c = math.cos(theta)
    if abs(c) < 1e-6:  # 俯仰角接近 ±90° 时的退化保护
        phi = math.copysign(math.pi / 2.0, -ay) if abs(ay) > 1e-9 else 0.0
    else:
        phi = -math.asin(_clip(ay / (g * c), -1.0, 1.0))
    return phi, theta


class AccEstimator:
    """加速度计直接解算姿态（无状态）。"""

    def reset(self) -> None:
        pass

    def step(self, dt, ax, ay, az, gx, gy, gz):
        return acc_angles(ax, ay, az)


class GyroIntegrator:
    """陀螺仪角速度积分（有累积漂移）。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phi = 0.0
        self.theta = 0.0

    def step(self, dt, ax, ay, az, gx, gy, gz):
        if dt > 0.0:
            self.phi += gx * dt
            self.theta += gy * dt
        return self.phi, self.theta


class ComplementaryFilter:
    """一阶互补滤波（讲义式 4-2 / Attitude_cf.m），参数 τ（时间常数, s）。"""

    def __init__(self, tau: float = 0.1) -> None:
        self.tau = float(max(tau, 1e-5))
        self.reset()

    def reset(self) -> None:
        self.phi = 0.0
        self.theta = 0.0

    def _update(self, dt: float, tau: float, phi_am: float, theta_am: float,
                gx: float, gy: float) -> None:
        if dt <= 0.0 or not (math.isfinite(phi_am) and math.isfinite(theta_am)):
            return
        a = tau / (tau + dt)
        b = dt / (tau + dt)
        self.theta = a * (self.theta + gy * dt) + b * theta_am
        self.phi = a * (self.phi + gx * dt) + b * phi_am

    def step(self, dt, ax, ay, az, gx, gy, gz):
        phi_am, theta_am = acc_angles(ax, ay, az)
        g = math.sqrt(ax * ax + ay * ay + az * az)
        dev = abs(g - 9.80665) / 9.80665 if g > 1e-6 else 1.0
        # 机动门控: 推力/运动加速度污染时少信加速度计 (静止时退化为讲义公式)
        tau_eff = self.tau * (1.0 + 30.0 * _clip((dev - 0.08) / 0.4, 0.0, 1.0))
        self._update(dt, tau_eff, phi_am, theta_am, gx, gy)
        return self.phi, self.theta


class AdaptiveComplementaryFilter(ComplementaryFilter):
    """进阶：自适应互补滤波（加速度计模值门控的 τ 调度）。

    机体静止/匀速时 |‖a‖-g| 很小 → 用 base τ；
    机体加速（向心加速度/振动等）时 → 逐渐增大 τ，更多信任陀螺，避免加速度计被拖偏。
    """

    def __init__(self, tau: float = 0.1, tau_max_factor: float = 4.0,
                 deadband: float = 0.08, span: float = 0.25,
                 smooth_t: float = 0.10, g_ref: float = 9.80665) -> None:
        self.tau_max_factor = float(tau_max_factor)
        self.deadband = float(deadband)
        self.span = float(span)
        self.smooth_t = float(smooth_t)
        self.g_ref = float(g_ref)
        super().__init__(tau)

    def reset(self) -> None:
        super().reset()
        self.w = 0.0          # 运动门控权重 0~1
        self.tau_eff = self.tau

    def step(self, dt, ax, ay, az, gx, gy, gz):
        phi_am, theta_am = acc_angles(ax, ay, az)
        g = math.sqrt(ax * ax + ay * ay + az * az)
        if dt > 0.0 and g > 1e-6:
            dev = abs(g - self.g_ref) / self.g_ref
            target = _clip((dev - self.deadband) / max(self.span, 1e-6), 0.0, 1.0)
            alpha = 1.0 - math.exp(-dt / max(self.smooth_t, 1e-6))
            self.w += alpha * (target - self.w)
        self.tau_eff = self.tau * (1.0 + (self.tau_max_factor - 1.0) * self.w)
        self._update(dt, self.tau_eff, phi_am, theta_am, gx, gy)
        return self.phi, self.theta


class KalmanAttitude:
    """讲义 6 状态卡尔曼滤波器（e4.3/Attitude_ekf.m 的 Python 移植）。

    状态 x = [b_gx, b_gy, b_gz, k_x, k_y, k_z]：
      前 3 个为陀螺零偏，后 3 个为归一化重力方向向量。
    输出 phi = atan2(k_y, k_z), theta = -asin(k_x)。
    参数：q1 -> 系统噪声 w(1)（陀螺零偏过程噪声）
          q2 -> 系统噪声 w(2)（重力向量过程噪声）
          r  -> 量测噪声 v（加速度计噪声）
    """

    def __init__(self, q1: float = 0.08, q2: float = 0.01, r: float = 50.0,
                 p0: float = 100.0, x0=(0.0, 0.0, 0.0, 0.0, 0.0, -1.0)) -> None:
        self.q1 = float(q1)
        self.q2 = float(q2)
        self.r = float(r)
        self.p0 = float(p0)
        self.x0 = np.asarray(x0, dtype=float)
        self._I3 = np.eye(3)
        self._I6 = np.eye(6)
        self._Q = np.diag([self.q1] * 3 + [self.q2] * 3)
        self._R = np.eye(3) * self.r
        self._P0 = np.eye(6) * self.p0
        self.reset()

    def reset(self) -> None:
        self.x = self.x0.copy()
        self.P = self._P0.copy()

    def step(self, dt, ax, ay, az, gx, gy, gz):
        if dt <= 0.0 or not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
            k = self.x[3:6]
            n = float(np.linalg.norm(k))
            if n < 1e-9:
                return math.nan, math.nan
            k = k / n
            return math.atan2(k[1], k[2]), -math.asin(_clip(float(k[0]), -1.0, 1.0))

        x = self.x
        # 1) 用当前零偏修正角速度并构造 bCn = I - [w]x * dt
        wx = gx - x[0]
        wy = gy - x[1]
        wz = gz - x[2]
        # bCn = I - skew(w) * dt
        bCn = np.array([
            [1.0, wz * dt, -wy * dt],
            [-wz * dt, 1.0, wx * dt],
            [wy * dt, -wx * dt, 1.0],
        ])

        # 2) 一步预测：陀螺零偏不变，重力向量随 bCn 旋转
        x_ap = x.copy()
        x_ap[3:6] = bCn @ x[3:6]

        # 3) 状态转移矩阵 PHI 与噪声驱动矩阵 GAMMA
        kx, ky, kz = x[3], x[4], x[5]
        skew_k = np.array([
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ])
        PHI = np.eye(6)
        PHI[3:6, 0:3] = -skew_k * dt
        PHI[3:6, 3:6] = bCn
        GAMMA = np.zeros((6, 6))
        GAMMA[0:3, 0:3] = self._I3 * dt
        GAMMA[3:6, 3:6] = -skew_k * dt

        P_ap = PHI @ self.P @ PHI.T + GAMMA @ self._Q @ GAMMA.T

        # 4) 量测更新：a_m ≈ -g * k
        a_m = np.array([ax, ay, az])
        gnorm = float(np.sqrt(a_m @ a_m))
        H_P = -gnorm * P_ap[3:6, :]                    # = H @ P_ap, H = [0, -g*I]
        dev = abs(gnorm - 9.80665) / 9.80665 if gnorm > 1e-6 else 1.0
        r_scale = 1.0 + 400.0 * _clip((dev - 0.08) / 0.4, 0.0, 1.0) ** 2
        S = -gnorm * H_P[:, 3:6] + self._R * r_scale  # 机动门控放大R
        K = np.linalg.solve(S, H_P).T                  # P H' S^{-1}

        resid = a_m + gnorm * x_ap[3:6]                # a_m - H x_ap
        x_post = x_ap + K @ resid
        # P_post = (I - K H) P_ap = P_ap - K @ (H P_ap)
        P_post = P_ap - K @ H_P
        P_post = 0.5 * (P_post + P_post.T)             # 对称化，防止数值漂移

        self.x = x_post
        self.P = P_post

        k = x_post[3:6]
        n = float(np.sqrt(k @ k))
        if n < 1e-9:
            return math.nan, math.nan
        k = k / n
        phi = math.atan2(k[1], k[2])
        theta = -math.asin(_clip(float(k[0]), -1.0, 1.0))
        return phi, theta


class EstimatorSuite:
    """一组估计器 + 逐样本步进接口（离线与在线共用同一套实现）。"""

    def __init__(self, tau: float = 0.1, q1: float = 0.08, q2: float = 0.01,
                 r: float = 50.0, use_adcf: bool = False, p0: float = 100.0) -> None:
        self.tau = float(tau)
        self.use_adcf = bool(use_adcf)
        self.acc = AccEstimator()
        self.gyro = GyroIntegrator()
        self.cf = ComplementaryFilter(tau)
        self.adcf = AdaptiveComplementaryFilter(tau) if use_adcf else None
        self.kf = KalmanAttitude(q1=q1, q2=q2, r=r, p0=p0)

    def reset(self) -> None:
        self.acc.reset()
        self.gyro.reset()
        self.cf.reset()
        if self.adcf is not None:
            self.adcf.reset()
        self.kf.reset()

    def step(self, dt: float, ax: float, ay: float, az: float,
             gx: float, gy: float, gz: float) -> Dict[str, Tuple[float, float]]:
        out = {
            "acc": self.acc.step(dt, ax, ay, az, gx, gy, gz),
            "gyro": self.gyro.step(dt, ax, ay, az, gx, gy, gz),
            "cf": self.cf.step(dt, ax, ay, az, gx, gy, gz),
            "kf": self.kf.step(dt, ax, ay, az, gx, gy, gz),
        }
        if self.adcf is not None:
            out["adcf"] = self.adcf.step(dt, ax, ay, az, gx, gy, gz)
        return out

    def run_deg(self, ds) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """对整段数据依次步进，返回各估计器 (roll_deg, pitch_deg)。运行结束后 suite 处于末态，可继续在线 step。"""
        n = len(ds)
        keys = ["acc", "gyro", "cf", "kf"] + (["adcf"] if self.adcf is not None else [])
        res_phi = {k: np.empty(n, dtype=float) for k in keys}
        res_theta = {k: np.empty(n, dtype=float) for k in keys}

        ax, ay, az = ds.ax, ds.ay, ds.az
        gx, gy, gz = ds.gx, ds.gy, ds.gz
        dt_arr = ds.dt

        for i in range(n):
            out = self.step(float(dt_arr[i]), float(ax[i]), float(ay[i]), float(az[i]),
                            float(gx[i]), float(gy[i]), float(gz[i]))
            for k in keys:
                p, t = out[k]
                res_phi[k][i] = p
                res_theta[k][i] = t

        return {k: (res_phi[k] * _RAD2DEG, res_theta[k] * _RAD2DEG) for k in keys}
