"""Unity 状态广播: HITL 仿真状态以 JSON 经 UDP 发到 127.0.0.1:19090。

Unity 端脚本见项目 unity/QuadReceiver.cs。无人接收时 UDP 发送无副作用。
"""
from __future__ import annotations

import json
import socket

_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_ADDR = ("127.0.0.1", 19090)


def send_state(st: dict) -> None:
    try:
        msg = json.dumps({
            "pos": list(st.get("pos", (0, 0, 0))),      # NED m
            "vel": list(st.get("vel", (0, 0, 0))),      # NED m/s
            "euler": list(st.get("euler", (0, 0, 0))),  # roll pitch yaw rad
            "motor": list(st.get("motor", (0, 0, 0, 0))),
            "armed": bool(st.get("armed", False)),
            "on_ground": bool(st.get("on_ground", True)),
        }).encode()
        _sock.sendto(msg, _ADDR)
    except OSError:
        pass
