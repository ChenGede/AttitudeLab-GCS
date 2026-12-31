"""本地模拟飞控测试：UDP 发送 MAVLink（HEARTBEAT/ATTITUDE/HIGHRES_IMU），
验证 实机采集 → 在线估计 → 录制 CSV → 自动载入回放 全链路（无需真实飞控）。

运行：  python tools/test_live_sim.py
（需要的端口：本机 UDP 14555，地面站 UDP 模式默认监听的是 14550，互不冲突）
"""

from __future__ import annotations

import math
import os
import socket
import sys
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pymavlink import mavutil  # noqa: E402
from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

PORT = 14555
G = 9.80665
FS = 50.0


class FakePixhawk(threading.Thread):
    """50Hz 发送正弦滚转/俯仰激励的假飞控（原始 UDP 套接字发送 MAVLink v2 报文）。"""

    def __init__(self, port: int = PORT, duration: float = 10.0) -> None:
        super().__init__(daemon=True)
        self.port = port
        self.duration = duration
        self.stop_evt = threading.Event()

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))  # 随机本地端口，避免与地面站监听的端口冲突
        addr = ("127.0.0.1", self.port)
        mav = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        t0 = time.time()
        t_us0 = 500_000_000
        k = 0
        while not self.stop_evt.is_set() and (time.time() - t0) < self.duration:
            t = time.time() - t0
            roll = 0.18 * math.sin(2 * math.pi * 0.25 * t)
            pitch = 0.14 * math.sin(2 * math.pi * 0.18 * t + 0.6) + 0.05
            droll = 0.18 * 2 * math.pi * 0.25 * math.cos(2 * math.pi * 0.25 * t)
            dpitch = 0.14 * 2 * math.pi * 0.18 * math.cos(2 * math.pi * 0.18 * t + 0.6)
            ax = G * math.sin(pitch)
            ay = -G * math.cos(pitch) * math.sin(roll)
            az = -G * math.cos(pitch) * math.cos(roll)
            yaw = 0.6 * math.sin(2 * math.pi * 0.1 * t)
            dyaw = 0.6 * 2 * math.pi * 0.1 * math.cos(2 * math.pi * 0.1 * t)
            gx, gy, gz = droll, dpitch, dyaw
            t_us = t_us0 + int(t * 1e6)
            if k % 25 == 0:
                msg = mavlink2.MAVLink_heartbeat_message(
                    mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4,
                    0, 0, mavutil.mavlink.MAV_STATE_ACTIVE, 3)
                sock.sendto(msg.pack(mav), addr)
            msg = mavlink2.MAVLink_attitude_message(
                int(t * 1000), roll + 0.003, pitch - 0.003, yaw, gx, gy, gz)
            sock.sendto(msg.pack(mav), addr)
            msg = mavlink2.MAVLink_highres_imu_message(
                t_us, ax, ay, az, gx, gy, gz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0x1FFF)
            sock.sendto(msg.pack(mav), addr)
            k += 1
            time.sleep(0.02)
        try:
            sock.close()
        except Exception:
            pass


def main() -> int:
    from app.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow(auto_demo=False)
    win.resize(1300, 800)
    win.show()
    QTest.qWait(200)

    sender = FakePixhawk(duration=12.0)
    sender.start()

    # 直接以 UDP 模式启动连接（等价于界面：数据源选 UDP / 仿真 → 点击“连接”）
    win.mode = "udp"
    win.mode_combo.blockSignals(True)
    win.mode_combo.setCurrentIndex(2)
    win.mode_combo.blockSignals(False)
    win._sync_mode_widgets()
    win._start_live(f"udpin:0.0.0.0:{PORT}", None)

    t_wait = time.time()
    while time.time() - t_wait < 6.0 and not (win.live_connected and win.ds is not None and len(win.ds) >= 60):
        QTest.qWait(100)
    if not win.live_connected:
        print("[FAIL] 未连接成功")
        return 1
    print(f"[OK] 已连接，在线样本数={len(win.ds) if win.ds else 0}, results keys={list(win.results.keys()) if win.results else None}")

    # 开始录制，录 2.5 s 后停止（停止后自动断开并载入回放）
    win._on_record_clicked()
    rec = win.recorder
    assert rec is not None, "录制器未创建"
    QTest.qWait(2500)
    n_rec = rec.count
    rec_path = str(rec.path)
    t0 = time.time()
    win._on_record_clicked()
    while time.time() - t0 < 5.0 and win.mode != "offline":
        QTest.qWait(100)
    sender.stop_evt.set()
    sender.join(timeout=2.0)

    ok = (win.mode == "offline" and win.ds is not None and win.ds.name.endswith(".csv")
          and win.ds.n > 30 and win.results is not None and len(win.rows) >= 4
          and win.ds.yaw_px4 is not None)  # 偏航角应随录制 CSV 一并保存并回放
    print(f"[{'OK' if ok else 'FAIL'}] 录制并回放：{os.path.basename(rec_path)} 录制样本={n_rec}，回放样本={len(win.ds) if win.ds else 0}")
    if win.rows:
        for r in win.rows:
            print("   ", r["label"], "RMSE_roll=", None if r["rmse_roll"] is None else round(r["rmse_roll"], 3),
                  "RMSE_pitch=", None if r["rmse_pitch"] is None else round(r["rmse_pitch"], 3),
                  "状态=", r["status"])
    win.close()
    QTest.qWait(100)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
