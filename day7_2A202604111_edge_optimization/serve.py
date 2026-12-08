"""Local HTTP inference service for metric depth + 3D point cloud (stdlib HTTP server).

Endpoints:
- GET  /health   -> {"backend": "torch", "input_size": ..., "threads": ...}
- POST /perceive -> accepts raw PNG/JPEG bytes, returns 3D geometry stats + sampled XYZ points.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch

from geometry import xyz_from_depth
from metric_depth import MetricDepth

SIZE = int(os.getenv("SIZE", "196"))
THREADS = int(os.getenv("THREADS", "4"))
SUBSAMPLE = int(os.getenv("SUBSAMPLE", "4"))
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

K = np.array([[258.65, 0.0, 159.5], [0.0, 258.65, 119.5], [0.0, 0.0, 1.0]])
_EST = None


def get_estimator():
    global _EST
    if _EST is None:
        torch.set_num_threads(THREADS)
        _EST = MetricDepth("cpu", SIZE)
    return _EST


def make_handler(estimator, size, threads, subsample):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return  # keep benchmark output clean

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "backend": "torch",
                    "input_size": size,
                    "threads": threads,
                    "subsample_step": subsample,
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/perceive":
                self._send_json(404, {"error": "not found"})
                return
            t0 = time.perf_counter()
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 5_000_000:
                self._send_json(413, {"error": "invalid payload size"})
                return
            raw = self.rfile.read(length)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape[:2] not in ((240, 320), (480, 640)):
                self._send_json(400, {"error": "expected calibrated 320x240 or 640x480 image"})
                return
            if im.shape[:2] == (480, 640):
                im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
            z = estimator.predict(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            mask = np.isfinite(z) & (z > 0.001) & (z <= 5.0)
            if subsample > 1:
                z_sub = z[::subsample, ::subsample]
                m_sub = mask[::subsample, ::subsample]
                K_sub = K.copy()
                K_sub[0, 0] /= subsample
                K_sub[1, 1] /= subsample
                K_sub[0, 2] /= subsample
                K_sub[1, 2] /= subsample
                pts, _ = xyz_from_depth(z_sub, K_sub, m_sub)
            else:
                pts, _ = xyz_from_depth(z, K, mask)
            step = max(1, len(pts) // 100 + 1)
            self._send_json(200, {
                "frame": "camera_optical",
                "unit": "m",
                "coverage": float(mask.mean()),
                "point_count": int(len(pts)),
                "points_sample": pts[::step].tolist(),
                "server_ms": 1000.0 * (time.perf_counter() - t0),
            })

    return Handler


def start_server(host=HOST, port=PORT, size=SIZE, threads=THREADS, subsample=SUBSAMPLE):
    torch.set_num_threads(threads)
    est = MetricDepth("cpu", size)
    server = ThreadingHTTPServer((host, port), make_handler(est, size, threads, subsample))
    return server


if __name__ == "__main__":
    srv = start_server()
    print(f"Serving on http://{HOST}:{PORT} (size={SIZE}, threads={THREADS}, subsample={SUBSAMPLE})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
