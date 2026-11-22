# -*- coding: utf-8 -*-
"""策略服务的客户端（跑在仿真进程里，只需要 numpy + socket）。

用法：
    from policy_client import PolicyClient
    cli = PolicyClient()
    actions = cli.act(img_rgb_uint8, state6_deg, n=20)   # -> (n, 6) 度
"""
import json
import socket
import struct
import time

import numpy as np


class PolicyClient:
    def __init__(self, host="127.0.0.1", port=5555, timeout=60.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)

    def act(self, image_rgb, state6, task="Grab the green cube", n=20):
        """image_rgb: (H,W,3) uint8；state6: 6 个关节角（度）。返回 (n,6) 度。"""
        h, w = image_rgb.shape[:2]
        head = json.dumps({
            "h": int(h), "w": int(w),
            "state": [float(x) for x in state6],
            "task": task, "n": int(n),
        }).encode("utf-8")
        self.sock.sendall(struct.pack("<I", len(head)) + head)
        self.sock.sendall(np.ascontiguousarray(image_rgb, np.uint8).tobytes())

        ln = struct.unpack("<I", self._recv_exact(4))[0]
        resp = json.loads(self._recv_exact(ln).decode("utf-8"))
        return np.asarray(resp["actions"], np.float32), float(resp.get("ms", 0.0))

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("服务端断开")
            buf.extend(chunk)
        return bytes(buf)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    import cv2
    import sys
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (90, 90, 90)
    cli = PolicyClient()
    t0 = time.time()
    a, ms = cli.act(img, [42.3, 43.0, -35.8, 78.8, -10.7, 32.0], n=5)
    print(f"往返 {time.time()-t0:.2f}s  服务端推理 {ms:.0f}ms")
    print("动作形状", a.shape)
    print(np.round(a, 1))
