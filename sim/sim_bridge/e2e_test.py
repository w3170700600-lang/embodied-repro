# -*- coding: utf-8 -*-
"""End-to-end test: spawn policy_server, connect client, infer, cleanup."""
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "D:/smolvla-env/Scripts/python.exe"
SERVER = os.path.join(HERE, "policy_server.py")
PORT = 5557
CAP = "server_e2e.log"


def wait_port(port, timeout=120.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def main():
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    log = open(os.path.join(HERE, CAP), "w", encoding="utf-8")
    cmd = [PY, SERVER, "--port", str(PORT), "--device", "cuda",
           "--n-action", "20", "--num-steps", "10"]
    print("start server:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_port(PORT, timeout=150.0):
            print("!! server did not listen within 150s, log tail:", flush=True)
            log.flush()
            print(open(os.path.join(HERE, CAP), encoding="utf-8", errors="replace").read()[-2000:])
            return 1
        print("server listening on 127.0.0.1:%d" % PORT, flush=True)

        sys.path.insert(0, HERE)
        from policy_client import PolicyClient
        cli = PolicyClient(port=PORT, timeout=60.0)

        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (90, 120, 140)
        img[160:320, 240:400] = (30, 200, 60)
        state = [42.3, 43.0, -35.8, 78.8, -10.7, 32.0]

        for k in range(3):
            t0 = time.time()
            actions, ms = cli.act(img, state, n=20)
            print("call %d: roundtrip %.0fms  server %.0fms  shape %s  first %s" % (
                k + 1, (time.time() - t0) * 1000, ms, actions.shape, np.round(actions[0], 1)),
                flush=True)
        cli.close()

        assert actions.shape == (20, 6), actions.shape
        assert np.isfinite(actions).all(), "actions contain NaN/Inf"
        print("", flush=True)
        print(">>> E2E PASS: client->server OK, actions finite and correct shape.", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print("server cleaned up.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
