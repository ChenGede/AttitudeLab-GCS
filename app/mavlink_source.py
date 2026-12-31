"""MAVLink 采集线程：连接 Pixhawk（USB 串口）或 UDP，读取 ATTITUDE + IMU 数据。

输出样本格式（sig_batch）：[(t, ax, ay, az, gx, gy, gz, roll_px4, pitch_px4, yaw_px4), ...]
  t          : 相对首帧的秒
  ax..az     : 加速度 (m/s^2)
  gx..gz     : 角速度 (rad/s)
  roll/pitch/yaw : PX4 上报姿态 (rad)，未收到 ATTITUDE 时为 nan
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

from PyQt5.QtCore import QThread, pyqtSignal

from pymavlink import mavutil

GRAVITY = 9.80665

# 已收到心跳但超过该时长仍没有 IMU 数据时，判定为“飞控只发状态、不发姿态/IMU”，给出排查提示
NO_IMU_TIMEOUT_S = 7.0

Sample = Tuple[float, float, float, float, float, float, float, float, float, float]


class MavlinkWorker(QThread):
    sig_status = pyqtSignal(str)      # 过程状态文字
    sig_connected = pyqtSignal(str)   # 连接成功后的说明（含 system/component/autopilot）
    sig_error = pyqtSignal(str)       # 连接或通信失败
    sig_batch = pyqtSignal(list)      # List[Sample]

    def __init__(self, conn_str: str, baud: Optional[int] = None, parent=None) -> None:
        super().__init__(parent)
        self.conn_str = conn_str
        self.baud = baud
        self._stop = False
        self._conn = None

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------------
    def _request_streams(self, conn, sysid: int, compid: int) -> None:
        """请求 ATTITUDE 与 IMU 数据流（同时兼容新旧两种 MAVLink 请求方式）。"""
        # 1) 新方式：MAV_CMD_SET_MESSAGE_INTERVAL（511）：ATTITUDE=30, HIGHRES_IMU=105，20ms -> 50Hz
        for msg_id in (30, 105):
            try:
                conn.mav.command_long_send(
                    sysid, compid, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                    msg_id, 20000, 0, 0, 0, 0, 0)
            except Exception:
                pass
        # 2) 旧方式：REQUEST_DATA_STREAM（PX4 1.8 等老固件可能不支持上面的命令）
        for stream_id, rate in (
            (mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS, 50),
            (mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 50),
        ):
            try:
                conn.mav.request_data_stream_send(sysid, compid, stream_id, rate, 1)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def run(self) -> None:  # noqa: C901
        conn = None
        try:
            self.sig_status.emit(f"正在连接 {self.conn_str} ...")
            kwargs = dict(source_system=255)
            if self.baud:
                kwargs["baud"] = int(self.baud)
            conn = mavutil.mavlink_connection(self.conn_str, **kwargs)
            self._conn = conn

            # ---- 等心跳 ----
            hb = None
            t_start = time.time()
            while not self._stop and time.time() - t_start < 12.0:
                try:
                    hb = conn.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
                except Exception:
                    hb = None
                if hb is not None:
                    break
            if self._stop:
                return
            if hb is None:
                self.sig_error.emit(
                    "未收到飞控心跳（HEARTBEAT）。\n请检查：① 串口号/波特率是否正确；"
                    "② 是否已关闭 QGroundControl 等占用串口的软件；③ 飞控是否上电。")
                return

            sysid = conn.target_system or hb.get_srcSystem()
            compid = conn.target_component or hb.get_srcComponent()
            autopilot = int(getattr(hb, "autopilot", 0) or 0)
            ap_name = "PX4" if autopilot == 12 else (mavutil.mavlink.enums["MAV_AUTOPILOT"].get(
                autopilot, type("X", (), {"name": f"autopilot={autopilot}"})).name)
            self.sig_connected.emit(f"已连接：system={sysid} component={compid} 自驾仪={ap_name}")

            # ---- 请求数据流 ----
            self._request_streams(conn, sysid, compid)

            latest_att: Optional[Tuple[float, float, float]] = None
            last_highres = 0.0
            msg_counts: dict = {}
            n_imu = 0
            t0: Optional[float] = None
            last_raw_t: Optional[float] = None
            t_wall0: Optional[float] = None
            rel_t = 0.0
            last_warn_none = time.time()
            warned_no_imu = False
            t_conn = time.time()

            batch: List[Sample] = []
            last_flush = time.time()

            def emit_batch():
                nonlocal batch, last_flush
                if batch:
                    self.sig_batch.emit(batch)
                    batch = []
                last_flush = time.time()

            def next_sample_time(t_fc: Optional[float], now: float) -> float:
                """把飞控/接收时间统一成单调递增的相对秒。"""
                nonlocal t0, last_raw_t, t_wall0, rel_t
                if t_fc is not None and math.isfinite(t_fc):
                    if t0 is None:
                        t0 = t_fc
                    tt = t_fc - t0
                    if last_raw_t is None:
                        rel_t = max(0.0, tt)
                    else:
                        d = tt - last_raw_t
                        if 0.0 < d < 1.0:
                            rel_t += d
                        elif d >= 1.0:
                            rel_t += 0.02
                        # d <= 0（时间戳重复/回退）：沿用上次 rel_t
                    last_raw_t = tt
                else:
                    # 没有飞控时间戳：用接收时刻
                    if t_wall0 is None:
                        t_wall0 = now
                        rel_t = 0.0
                    else:
                        rel_t = max(rel_t, now - t_wall0)
                return rel_t

            last_gcs_hb = 0.0
            while not self._stop:
                now = time.time()
                # 定期发 GCS 心跳，让飞控把本机识别为地面站（部分固件据此决定是否推送状态文本等）
                if now - last_gcs_hb >= 1.0:
                    last_gcs_hb = now
                    try:
                        conn.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS,
                                                mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                    except Exception:
                        pass
                if n_imu == 0 and (now - t_conn) > NO_IMU_TIMEOUT_S:
                    summary = "，".join(
                        f"{k}×{v}" for k, v in sorted(msg_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
                    ) or "无"
                    self.sig_error.emit(
                        "已连接飞控并收到心跳，但 7 秒内没有收到任何 IMU 数据（HIGHRES_IMU / RAW_IMU），\n"
                        "因此无法计算姿态，界面保持“等待数据”。\n\n"
                        f"期间收到的消息：{summary}\n\n"
                        "常见原因与处理：\n"
                        "① 飞控机架设成了 HIL（SYS_AUTOSTART=1001“HIL Quadcopter X”/SYS_HITL=1）：\n"
                        "   此时飞控在等 CopterSim 喂仿真数据，自身不产生姿态/IMU。\n"
                        "   处理：QGC 里机架改选“Generic Quadrotor X”并应用，或运行\n"
                        "   py -3 tools/fc_mode.py normal 一键切回，然后飞控会重启；\n"
                        "② 传感器未启动/未校准：插上 QGC 按提示完成陀螺仪、加速度计校准；\n"
                        "③ 线缆或端口：本机为 USB 虚拟串口，无需改波特率，可换一根带数据的 USB 线。")
                    break
                m = None
                try:
                    m = conn.recv_match(blocking=True, timeout=0.2)
                except Exception as e:
                    if not self._stop:
                        self.sig_error.emit(f"读取串口/UDP 失败：{e}")
                    break
                if m is None:
                    emit_batch()
                    if (not warned_no_imu) and (now - t_conn > 4.0) and latest_att is not None:
                        warned_no_imu = True
                        self.sig_status.emit("已收到姿态，但尚未收到 IMU 数据（HIGHRES_IMU/RAW_IMU）……")
                    continue

                mt = m.get_type()
                msg_counts[mt] = msg_counts.get(mt, 0) + 1
                if mt == "ATTITUDE":
                    roll = float(m.roll)
                    pitch = float(m.pitch)
                    yaw = float(getattr(m, "yaw", math.nan))
                    if math.isfinite(roll) and math.isfinite(pitch):
                        latest_att = (roll, pitch, yaw)

                elif mt == "HIGHRES_IMU":
                    ax, ay, az = float(m.xacc), float(m.yacc), float(m.zacc)
                    gx, gy, gz = float(m.xgyro), float(m.ygyro), float(m.zgyro)
                    if not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
                        continue
                    last_highres = now
                    t_fc = float(m.time_usec) * 1e-6 if getattr(m, "time_usec", 0) else None
                    t = next_sample_time(t_fc, now)
                    r, p, y = latest_att if latest_att else (math.nan, math.nan, math.nan)
                    batch.append((t, ax, ay, az, gx, gy, gz, r, p, y))
                    n_imu += 1

                elif mt == "RAW_IMU":
                    # 旧固件无 HIGHRES_IMU 时兜底：RAW_IMU 单位 mG / mrad/s
                    if now - last_highres < 1.0:
                        continue
                    ax = float(m.xacc) * GRAVITY / 1000.0
                    ay = float(m.yacc) * GRAVITY / 1000.0
                    az = float(m.zacc) * GRAVITY / 1000.0
                    gx = float(m.xgyro) / 1000.0
                    gy = float(m.ygyro) / 1000.0
                    gz = float(m.zgyro) / 1000.0
                    if not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
                        continue
                    t_fc = float(m.time_usec) * 1e-6 if getattr(m, "time_usec", 0) else None
                    t = next_sample_time(t_fc, now)
                    r, p, y = latest_att if latest_att else (math.nan, math.nan, math.nan)
                    batch.append((t, ax, ay, az, gx, gy, gz, r, p, y))
                    n_imu += 1

                if batch and (len(batch) >= 10 or (time.time() - last_flush) > 0.06):
                    emit_batch()

            emit_batch()
        except Exception as e:  # 连接失败/串口不存在等
            if not self._stop:
                self.sig_error.emit(f"连接或通信异常：{e}")
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            self._conn = None
            self.sig_status.emit("连接已关闭")
