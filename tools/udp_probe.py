"""UDP 探测工具：查 CopterSim 到底往哪些端口发数据。

用法（CopterSim 仿真运行中，在工程根目录执行）：
    py -3 tools/udp_probe.py

行为：
    - 同时监听 UDP 14550（QGC/GCS 通道）和 20101（CopterSim SDK 回传通道）
    - 每秒往 CopterSim 的 UDP收端口 20100 发一个 MAVLink 心跳，触发其转发
    - 打印每个端口收到的包：来源、长度、MAVLink 消息类型统计
    - 运行约 15 秒后自动结束并汇总；Ctrl+C 可提前停
"""
from __future__ import annotations

import select
import socket
import time
from collections import Counter

from pymavlink import mavutil

LISTEN_PORTS = [14550, 20101]
COPTERSIM_RECV_PORT = 20100
RUN_SECONDS = 15


def main() -> int:
    socks: dict[int, socket.socket] = {}
    for port in LISTEN_PORTS:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
        except OSError as e:
            print(f"端口 {port} 绑定失败（可能被 QGC/GCS 占用）：{e}")
            continue
        s.setblocking(False)
        socks[port] = s
        print(f"正在监听 UDP {port} ...")
    if not socks:
        print("没有可监听的端口，请先关闭 QGroundControl 和 AttitudeLab GCS 再试。")
        return 1

    # 用 pymavlink 生成标准 MAVLink 心跳包，发往 CopterSim 的接收端口
    mav = mavutil.mavlink.MAVLink(None, srcSystem=255, srcComponent=190)
    hb = mav.heartbeat_encode(
        mavutil.mavlink.MAV_TYPE_GCS,
        mavutil.mavlink.MAV_AUTOPILOT_INVALID,
        0, 0, mavutil.mavlink.MAV_STATE_ACTIVE,
    ).pack(mav)

    parsers = {port: mavutil.mavlink.MAVLink(None) for port in socks}
    stats: dict[int, Counter] = {port: Counter() for port in socks}
    raw_lens: dict[int, Counter] = {port: Counter() for port in socks}
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print(f"每秒向 127.0.0.1:{COPTERSIM_RECV_PORT} 发送 MAVLink 心跳，探测 {RUN_SECONDS} 秒……")
    print("（请确保 CopterSim 已开始仿真、3DDisplay 里飞机能动）\n")
    start = time.time()
    last_send = 0.0
    try:
        while time.time() - start < RUN_SECONDS:
            now = time.time()
            if now - last_send >= 1.0:
                send_sock.sendto(hb, ("127.0.0.1", COPTERSIM_RECV_PORT))
                last_send = now
            ready, _, _ = select.select(list(socks.values()), [], [], 0.2)
            for s in ready:
                port = s.getsockname()[1]
                try:
                    data, addr = s.recvfrom(65535)
                except OSError:
                    continue
                raw_lens[port][len(data)] += 1
                msgs = parsers[port].parse_buffer(data) or []
                for m in msgs:
                    stats[port][m.get_type()] += 1
                if sum(raw_lens[port].values()) <= 3:
                    print(f"[{port}] 收到 {len(data)} 字节 from {addr}，"
                          f"MAVLink 消息: {[m.get_type() for m in msgs] or '无（非MAVLink数据）'}")
    except KeyboardInterrupt:
        print("\n手动停止。")

    print("\n===== 探测汇总 =====")
    for port in LISTEN_PORTS:
        if port not in socks:
            print(f"端口 {port}: 未能监听（被占用）")
            continue
        total = sum(raw_lens[port].values())
        print(f"端口 {port}: 共收到 {total} 个 UDP 包")
        if total:
            print(f"  包长分布: {dict(raw_lens[port].most_common(5))}")
            print(f"  MAVLink 消息类型: {dict(stats[port].most_common(10)) or '无'}")
    print("\n把上面汇总截图发给 Muse 即可。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
