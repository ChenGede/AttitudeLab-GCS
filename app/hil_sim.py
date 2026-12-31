"""自研 HITL 硬件在环仿真器：四旋翼物理模型 + 虚拟传感器 + MAVLink 线程。

原理（替代 CopterSim）：
    本模块在电脑上积分四旋翼刚体动力学，生成虚拟 IMU/磁罗盘/气压/GPS，
    通过串口以 MAVLink HIL_SENSOR / HIL_GPS 喂给真实 Pixhawk（须为 HIL 机架
    SYS_AUTOSTART=1001、SYS_HITL=1）；飞控里跑真实 PX4 固件，遥控器打杆与
    真飞一致，飞控输出 HIL_ACTUATOR_CONTROLS 电机量驱动本模型，形成闭环。
    同时接收飞控回传的 ATTITUDE / HIGHRES_IMU，按与实机采集相同的样本格式
    发给主界面，于是曲线对比、指标、录制、四旋翼模型全部复用现有链路。

坐标系：世界系 NED（x北 y东 z下），机体系 FRD（x前 y右 z下），与 PX4 一致。
电机布局（PX4 Quadrotor X）：1右前CCW、2左后CCW、3左前CW、4右后CW。

注意：仿真 IMU 较理想（仅加了小噪声/零偏），数据仅供演示与流程验证，
不能替代课题要求的实机采集数据计算“真实”误差指标。
"""
from __future__ import annotations

import math
import random
import time
from typing import List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from pymavlink import mavutil

G = 9.80665
Sample = Tuple[float, float, float, float, float, float, float, float, float, float]


# ----------------------------------------------------------------------------
# 四旋翼物理模型
# ----------------------------------------------------------------------------
class QuadSim:
    """X 型四旋翼刚体模型：平动 + 转动 + 电机一阶滞后 + 地面接触。"""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        # 机体参数（与 CopterSim 界面默认一致：1.5kg、轴距450mm）
        self.mass = 1.4
        self.arm = 0.45 / 2.0                 # 机臂长（中心到电机）
        self.inertia = np.array([0.0241, 0.0239, 0.0386])  # kg·m^2 (CopterSim)
        self.hover_u = 0.609                  # 悬停油门 (CopterSim ModelParam_BattHoverThr)
        self.f_max = self.mass * G / 4.0 / self.hover_u  # 单电机最大推力 N（线性模型）
        self.km = 1.779e-07 / 1.105e-05       # Cm/Ct 偏航力矩/推力比 (CopterSim)
        self.motor_tau = 0.02                 # 电机时间常数 s (CopterSim)
        self.drag = 0.35                      # 线性气动阻力 (旋翼阻力, 参考 RotorPy/CopterSim 量级)
        self.drag_quad = 0.055                # 二次气动阻力 Cd N/(m/s)^2 (CopterSim Init.m)
        d = self.arm / math.sqrt(2.0)
        # 电机位置 (x前, y右)：1右前 2左后 3左前 4右后
        self.motor_pos = np.array([[d, d], [-d, -d], [d, -d], [-d, d]])
        # 偏航力矩符号：CCW 桨（1、2）反扭使机体顺时针（+z）旋转
        self.yaw_sign = np.array([1.0, 1.0, -1.0, -1.0])
        # 传感器零偏（每次启动固定，模拟真实 IMU）
        self.acc_bias = np.array([0.01, -0.008, 0.02])
        self.gyro_bias = np.array([0.0008, -0.0006, 0.0005])
        self.reset()

    def reset(self) -> None:
        self.pos = np.zeros(3)                # NED，地面 z=0，空中 z<0
        self.vel = np.zeros(3)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])   # wxyz，机体->NED
        self.omega = np.zeros(3)              # 机体系角速度 rad/s
        self.motor_u = np.zeros(4)            # 当前电机归一化量（滞后后）
        self.motor_cmd = np.zeros(4)
        self.t = 0.0
        self.on_ground = True
        self._acc_body = np.array([0.0, 0.0, -G])

    # ---- 姿态工具 ----
    def rotmat(self) -> np.ndarray:
        w, x, y, z = self.quat
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])

    def euler(self) -> Tuple[float, float, float]:
        R = self.rotmat()
        pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
        return roll, pitch, yaw

    # ---- 动力学步进 ----
    def step(self, dt: float) -> None:
        self.t += dt
        # 电机一阶滞后
        alpha = dt / (self.motor_tau + dt)
        self.motor_u += (self.motor_cmd - self.motor_u) * alpha
        # CopterSim 电机模型: w = Cr*u + Wb (u>死区), T = Ct*w^2
        w_motor = np.where(self.motor_u > 0.05,
                           np.maximum(0.0, 1148.0 * self.motor_u - 141.4), 0.0)
        thrust_i = 1.105e-05 * w_motor ** 2           # 各电机推力 N
        total_thrust = float(thrust_i.sum())
        R = self.rotmat()
        # 平动：推力沿机体 -z，NED 重力 +z
        force_ned = R @ np.array([0.0, 0.0, -total_thrust]) + np.array([0.0, 0.0, self.mass * G])
        acc_ned = (force_ned / self.mass - self.drag * self.vel * np.array([1.0, 1.0, 0.3])
                   - self.drag_quad / self.mass * self.vel * np.abs(self.vel))
        # 地面接触：z>=0 且推力不足以离地时约束在地面
        if self.pos[2] >= 0.0 and acc_ned[2] > 0.0:
            self.on_ground = True
            acc_ned[2] = 0.0
            self.vel[2] = min(self.vel[2], 0.0)
            acc_ned[0] -= 4.0 * self.vel[0]           # 地面摩擦
            acc_ned[1] -= 4.0 * self.vel[1]
        else:
            self.on_ground = False
        self.vel += acc_ned * dt
        self.pos += self.vel * dt
        if self.pos[2] > 0.0:
            self.pos[2] = 0.0
            self.vel[2] = min(self.vel[2], 0.0)
        # 比力（加速度计测得）：a - g，机体系
        self._acc_body = R.T @ (acc_ned - np.array([0.0, 0.0, G]))
        # 转动：力矩 = r × F（F 沿 -z）+ 偏航反扭
        tau = np.zeros(3)
        tau[0] = float(-(self.motor_pos[:, 1] * thrust_i).sum())
        tau[1] = float((self.motor_pos[:, 0] * thrust_i).sum())
        tau[2] = float((self.yaw_sign * self.km * thrust_i).sum())
        if self.on_ground and total_thrust < self.mass * G:
            # 地面约束：强阻尼角速度，姿态缓慢回正到仅偏航
            self.omega *= max(0.0, 1.0 - 12.0 * dt)
            roll, pitch, yaw = self.euler()
            k = min(1.0, 8.0 * dt)
            self._set_euler(roll * (1 - k), pitch * (1 - k), yaw)
        else:
            gyro_tau = np.cross(self.omega, self.inertia * self.omega)
            # CopterSim 阻尼力矩 CCm=[0.0035,0.0039,0.0034] (二次) + 线性阻尼(偏航加大防飘)
            ccm = np.array([0.0035, 0.0039, 0.0034])
            damp = ccm * self.omega * np.abs(self.omega) \
                + np.array([0.04, 0.04, 0.06]) * self.omega
            omega_dot = (tau - gyro_tau - damp) / self.inertia
            self.omega += omega_dot * dt
            # 四元数积分
            w, x, y, z = self.quat
            p, q, r = self.omega
            dq = 0.5 * np.array([
                -x * p - y * q - z * r,
                w * p + y * r - z * q,
                w * q - x * r + z * p,
                w * r + x * q - y * p,
            ])
            self.quat = self.quat + dq * dt
            self.quat /= np.linalg.norm(self.quat)

    def _set_euler(self, roll: float, pitch: float, yaw: float) -> None:
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        self.quat = np.array([
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ])

    # ---- 虚拟传感器（带噪声/零偏）----
    def sensors(self) -> dict:
        rng = self.rng
        acc = self._acc_body + self.acc_bias + np.array(
            [rng.gauss(0, 0.02) for _ in range(3)])
        gyro = self.omega + self.gyro_bias + np.array(
            [rng.gauss(0, 0.001) for _ in range(3)])
        # 地磁场 NED（高斯）：北向+下向为主，秦皇岛一带磁倾角约 57°
        mag_ned = np.array([0.24, -0.02, 0.38])
        mag = self.rotmat().T @ mag_ned + np.array(
            [rng.gauss(0, 0.001) for _ in range(3)])
        alt = -self.pos[2]                            # 相对地面高度 m
        press_alt = 50.0 + alt                        # 海拔（假定地面 50m）
        abs_press = 1013.25 * (1 - 2.25577e-5 * press_alt) ** 5.25588  # hPa
        return dict(acc=acc, gyro=gyro, mag=mag, alt=alt,
                    press_alt=press_alt, abs_press=abs_press)


# ----------------------------------------------------------------------------
# HITL MAVLink 线程
# ----------------------------------------------------------------------------
class HilWorker(QThread):
    """与 MavlinkWorker 相同信号接口，另加 sig_sim_state 汇报仿真状态。"""

    sig_status = pyqtSignal(str)
    sig_connected = pyqtSignal(str)
    sig_error = pyqtSignal(str)
    sig_batch = pyqtSignal(list)
    sig_sim_state = pyqtSignal(dict)

    HOME_LAT = 39.9042        # 假定起飞点（任意固定坐标即可）
    HOME_LON = 119.5440

    def __init__(self, conn_str: str, baud: Optional[int] = None, parent=None) -> None:
        super().__init__(parent)
        self.conn_str = conn_str
        self.baud = baud or 921600
        self._stop = False
        self._reset_req = False
        self.sim = QuadSim()

    def stop(self) -> None:
        self._stop = True

    def request_reset(self) -> None:
        self._reset_req = True

    # ------------------------------------------------------------------
    def run(self) -> None:  # noqa: C901
        sim = self.sim
        try:
            self.sig_status.emit(f"HITL 仿真：正在打开串口 {self.conn_str} …")
            conn = mavutil.mavlink_connection(
                self.conn_str, baud=int(self.baud), source_system=255,
                source_component=190)
        except Exception as e:  # noqa: BLE001
            self.sig_error.emit(
                f"串口打开失败：{e}\n请检查：① 飞控 USB 是否连接；"
                "② 是否已关闭 CopterSim / QGroundControl 等占用串口的软件。")
            return

        mav = conn.mav
        t_wall0 = time.perf_counter()
        last_step = t_wall0
        last_hil = 0.0
        last_gps = 0.0
        last_hb_send = 0.0
        last_state_emit = 0.0
        hb_seen = False
        armed = False
        sysid = compid = None
        latest_att: Optional[Tuple[float, float, float]] = None
        raw_controls = [0.0, 0.0, 0.0, 0.0]
        last_actuator = 0.0
        debug_log = None
        try:
            import os
            os.makedirs("results", exist_ok=True)
            debug_log = open("results/hil_debug.csv", "w", encoding="utf-8")
            debug_log.write("t,armed,raw0,raw1,raw2,raw3,motor0,motor1,motor2,motor3,roll,pitch,yaw,pos_n,pos_e,pos_d\n")
        except Exception:
            debug_log = None
        batch: List[Sample] = []
        last_flush = time.time()
        t0_sample: Optional[float] = None
        highres_seen = False
        last_synth_emit = 0.0
        warned_no_att = False

        self.sig_status.emit("HITL 仿真已启动：正在向飞控喂虚拟传感器，等待飞控心跳…"
                             "（飞控须为 HIL 机架，遥控器解锁后打杆飞行）")
        try:
            while not self._stop:
                now = time.perf_counter()
                if self._reset_req:
                    self._reset_req = False
                    sim.reset()
                    self.sig_status.emit("仿真已重置：飞机回到地面原点。")
                if (not armed) or (now - last_actuator > 0.3):
                    sim.motor_cmd = np.zeros(4)
                # ---- 物理步进（子步长上限 2ms）----
                dt = min(now - last_step, 0.05)
                last_step = now
                steps = max(1, int(dt / 0.002))
                for _ in range(steps):
                    sim.step(dt / steps)
                t_us = int(time.time() * 1e6)  # HIL_SENSOR 时间戳须为 Unix 纪元微秒，否则 PX4 丢弃传感器数据

                # ---- 发送 HIL_SENSOR @200Hz ----
                if now - last_hil >= 0.005:
                    last_hil = now
                    s = sim.sensors()
                    mav.hil_sensor_send(
                        t_us,
                        float(s["acc"][0]), float(s["acc"][1]), float(s["acc"][2]),
                        float(s["gyro"][0]), float(s["gyro"][1]), float(s["gyro"][2]),
                        float(s["mag"][0]), float(s["mag"][1]), float(s["mag"][2]),
                        float(s["abs_press"]), 0.0, float(s["press_alt"]), 25.0,
                        0x1FFF)  # fields_updated: 全部字段
                    # 无 HIGHRES_IMU 回传时，用喂出的虚拟 IMU 合成样本（50Hz）
                    if hb_seen and not highres_seen and now - last_synth_emit >= 0.02:
                        last_synth_emit = now
                        if t0_sample is None:
                            t0_sample = sim.t
                        att = latest_att or (float("nan"),) * 3
                        batch.append((sim.t - t0_sample,
                                      float(s["acc"][0]), float(s["acc"][1]), float(s["acc"][2]),
                                      float(s["gyro"][0]), float(s["gyro"][1]), float(s["gyro"][2]),
                                      att[0], att[1], att[2]))
                # ---- 发送 HIL_GPS @10Hz ----
                if now - last_gps >= 0.1:
                    last_gps = now
                    lat = self.HOME_LAT + math.degrees(sim.pos[0] / 6378137.0)
                    lon = self.HOME_LON + math.degrees(
                        sim.pos[1] / (6378137.0 * math.cos(math.radians(self.HOME_LAT))))
                    vn, ve, vd = (float(v) for v in sim.vel)
                    vel = math.sqrt(vn * vn + ve * ve)
                    cog = math.degrees(math.atan2(ve, vn)) % 360.0 if vel > 0.1 else 0.0
                    mav.hil_gps_send(
                        t_us, 3, int(lat * 1e7), int(lon * 1e7),
                        int((50.0 + (-sim.pos[2])) * 1000), 30, 40,
                        int(vel * 100), int(vn * 100), int(ve * 100), int(vd * 100),
                        int(cog * 100), 14)
                # ---- GCS 心跳 @1Hz ----
                if now - last_hb_send >= 1.0:
                    last_hb_send = now
                    mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS,
                                       mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                                       0, 0, mavutil.mavlink.MAV_STATE_ACTIVE)

                # ---- 接收飞控消息 ----
                while True:
                    msg = conn.recv_match(blocking=False)
                    if msg is None:
                        break
                    mtype = msg.get_type()
                    if mtype == "HEARTBEAT":
                        if not hb_seen:
                            hb_seen = True
                            sysid = msg.get_srcSystem()
                            compid = msg.get_srcComponent()
                            self.sig_connected.emit(
                                f"HITL 已连接：system={sysid} component={compid}（PX4 固件在环）")
                            # 请求 ATTITUDE / HIGHRES_IMU @50Hz
                            for msg_id in (30, 105):
                                try:
                                    mav.command_long_send(
                                        sysid, compid,
                                        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                                        0, msg_id, 20000, 0, 0, 0, 0, 0)
                                except Exception:
                                    pass
                            for stream_id in (mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,
                                              mavutil.mavlink.MAV_DATA_STREAM_EXTRA1):
                                try:
                                    mav.request_data_stream_send(sysid, compid, stream_id, 50, 1)
                                except Exception:
                                    pass
                        was_armed = armed
                        armed = bool(int(getattr(msg, "base_mode", 0)) & 0x80)
                        if armed and not was_armed and not getattr(self, "_arm_checked", False):
                            # 刚连接就已解锁：多半是上次未上锁断开，自动上锁确保从地面状态开始
                            self._arm_checked = True
                            try:
                                mav.command_long_send(
                                    sysid, compid,
                                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                                    0, 0, 0, 0, 0, 0, 0, 0)
                                self.sig_status.emit(
                                    "检测到飞控处于解锁状态，已自动上锁；请用遥控器重新解锁。")
                            except Exception:
                                pass
                        elif not armed:
                            self._arm_checked = True
                    elif mtype == "HIL_ACTUATOR_CONTROLS":
                        controls = list(msg.controls)[:4]
                        raw_controls = [float(c) for c in controls]
                        if armed:
                            # 实测 PX4 1.7 HIL 电机量为 0..1（与 CopterSim inPWM 一致），直接用
                            sim.motor_cmd = np.array(
                                [min(1.0, max(0.0, float(c))) for c in controls])
                            last_actuator = now
                        else:
                            # 未解锁时 PX4 输出 0，按上式会误判为 50% 油门，必须强制为零
                            sim.motor_cmd = np.zeros(4)
                    elif mtype == "ATTITUDE":
                        latest_att = (float(msg.roll), float(msg.pitch), float(msg.yaw))
                    elif mtype == "HIGHRES_IMU":
                        highres_seen = True
                        if t0_sample is None:
                            t0_sample = sim.t
                        att = latest_att or (float("nan"),) * 3
                        batch.append((sim.t - t0_sample,
                                      float(msg.xacc), float(msg.yacc), float(msg.zacc),
                                      float(msg.xgyro), float(msg.ygyro), float(msg.zgyro),
                                      att[0], att[1], att[2]))
                    elif mtype == "STATUSTEXT":
                        text = str(getattr(msg, "text", "")).strip("\x00 ")
                        if text:
                            self.sig_status.emit(f"PX4: {text}")

                if hb_seen and latest_att is None and not warned_no_att \
                        and now - t_wall0 > 10.0:
                    warned_no_att = True
                    self.sig_status.emit(
                        "已收到心跳但暂无 ATTITUDE：请确认飞控已切 HIL 机架"
                        "（SYS_AUTOSTART=1001），且 CopterSim 已关闭。")
                if batch and time.time() - last_flush >= 0.1:
                    self.sig_batch.emit(batch)
                    batch = []
                    last_flush = time.time()
                if now - last_state_emit >= 0.02:
                    last_state_emit = now
                    roll, pitch, yaw = sim.euler()
                    self.sig_sim_state.emit(dict(
                        pos=tuple(float(v) for v in sim.pos),
                        vel=tuple(float(v) for v in sim.vel),
                        euler=(roll, pitch, yaw),
                        motor=tuple(float(v) for v in sim.motor_u),
                        raw=tuple(raw_controls),
                        armed=armed, on_ground=sim.on_ground))
                    if debug_log is not None:
                        try:
                            debug_log.write(
                                f"{sim.t:.2f},{int(armed)},"
                                + ",".join(f"{v:.3f}" for v in raw_controls) + ","
                                + ",".join(f"{v:.3f}" for v in sim.motor_u) + ","
                                + f"{roll:.3f},{pitch:.3f},{yaw:.3f},"
                                + f"{sim.pos[0]:.2f},{sim.pos[1]:.2f},{sim.pos[2]:.2f}\n")
                            debug_log.flush()
                        except Exception:
                            pass
                # 忙等节流：让出 CPU，避免占满单核
                time.sleep(0.001)
        except Exception as e:  # noqa: BLE001
            if not self._stop:
                self.sig_error.emit(f"HITL 仿真通信异常：{e}")
        finally:
            if batch:
                self.sig_batch.emit(batch)
            try:
                conn.close()
            except Exception:
                pass
