"""Day 07 · Topic 04: Edge Optimization 3D benchmark + local HTTP E2E evaluation."""
import csv
import json
import resource
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
ROBOT_DIR = REPO_ROOT / "src" / "robot"
if str(ROBOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROBOT_DIR))
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from geometry import transform_xyz, xyz_from_depth  # noqa: E402
from metric_depth import MetricDepth  # noqa: E402
from perc3d import metrics as perc_metrics  # noqa: E402
from serve import start_server  # noqa: E402


def peak_rss_mb():
    """Return peak resident set size in MB (macOS ru_maxrss is in bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def load_frame(rgb_path, depth_path):
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    depth = np.where(raw > 0, raw / 5000.0, np.nan).astype(np.float32)
    return rgb, depth


def colorize_depth(depth, vmin=0.5, vmax=4.0):
    norm = np.clip((depth - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    u8 = (np.nan_to_num(norm, nan=0.0) * 255).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~np.isfinite(depth)] = (30, 30, 30)
    return vis


def save_pareto_plot(summary_rows, out_path):
    """Draw Pareto chart: p95 latency (ms) vs AbsRel across configurations."""
    w, h = 760, 420
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    x0, x1, y0, y1 = 80, 710, 55, 355
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (180, 180, 180), 1)
    cv2.putText(canvas, "Pareto: p95 Latency (ms) vs AbsRel (test split)", (x0, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 35, 55), 2)

    max_ms = max(r["p95_ms"] for r in summary_rows) * 1.15
    min_rel = 0.08
    max_rel = max(0.22, max(r["abs_rel"] for r in summary_rows) * 1.1)

    for xv in np.linspace(0, max_ms, 5):
        px = int(x0 + (xv / max_ms) * (x1 - x0))
        cv2.line(canvas, (px, y0), (px, y1), (235, 235, 235), 1)
        cv2.putText(canvas, f"{xv:.0f}ms", (px - 18, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
    for yv in np.linspace(min_rel, max_rel, 5):
        py = int(y1 - ((yv - min_rel) / (max_rel - min_rel)) * (y1 - y0))
        cv2.line(canvas, (x0, py), (x1, py), (235, 235, 235), 1)
        cv2.putText(canvas, f"{yv:.2f}", (x0 - 45, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)

    palette = [(180, 60, 40), (30, 120, 200), (30, 160, 80), (140, 60, 170), (20, 130, 130)]
    for idx, r in enumerate(summary_rows):
        px = int(x0 + (r["p95_ms"] / max_ms) * (x1 - x0))
        py = int(y1 - ((r["abs_rel"] - min_rel) / (max_rel - min_rel)) * (y1 - y0))
        c = palette[idx % len(palette)]
        cv2.circle(canvas, (px, py), 7, c, -1)
        cv2.putText(canvas, f"{r['config']} ({r['p95_ms']:.0f}ms, {r['abs_rel']:.3f})",
                    (min(px + 10, x1 - 210), max(py - 8, y0 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, c, 1)

    cv2.imwrite(str(out_path), canvas)


def save_failure_case(rgb, gt, pred_392, pred_196, out_path):
    err = np.abs(pred_196 - gt)
    tiles = [
        ("RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
        ("Ground Truth (m)", colorize_depth(gt, 0.5, 3.5)),
        ("torch_392_t4 (m)", colorize_depth(pred_392, 0.5, 3.5)),
        ("torch_196_t4 (m)", colorize_depth(pred_196, 0.5, 3.5)),
        ("|196 - GT| Error (0..0.5m)", colorize_depth(err, 0.0, 0.5)),
        ("Diff |392 - 196| (0..0.5m)", colorize_depth(np.abs(pred_392 - pred_196), 0.0, 0.5)),
    ]
    panels = []
    for title, im in tiles:
        panel = im.copy()
        cv2.rectangle(panel, (0, 0), (320, 24), (20, 25, 35), -1)
        cv2.putText(panel, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        panels.append(panel)
    cv2.imwrite(str(out_path), np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))


def main():
    cfg = yaml.safe_load((LAB_DIR / "config.yaml").read_text(encoding="utf-8"))
    K = np.array([
        [cfg["intrinsics"]["fx"], 0.0, cfg["intrinsics"]["cx"]],
        [0.0, cfg["intrinsics"]["fy"], cfg["intrinsics"]["cy"]],
        [0.0, 0.0, 1.0],
    ])
    # Verify geometry & rigid transformation
    p0 = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
    T = np.eye(4)
    T[0, 3] = 0.3
    assert np.allclose(transform_xyz(p0, T), [[0.3, 0.0, 2.0]])

    with open(LAB_DIR / "manifest.csv", newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    frames = []
    for row in manifest:
        rgb, gt = load_frame(REPO_ROOT / row["rgb"], REPO_ROOT / row["depth"])
        frames.append((row["id"], row["split"], rgb, gt, REPO_ROOT / row["rgb"]))

    metric_rows = []
    saved_preds = {}
    models_cache = {}

    for c in cfg["configs"]:
        name, size, threads, sub = c["name"], c["size"], c["threads"], c["subsample_step"]
        torch.set_num_threads(threads)
        if size not in models_cache:
            models_cache[size] = MetricDepth("cpu", size)
        est = models_cache[size]

        # Warm-up 2 runs
        for _ in range(2):
            _ = est.predict(frames[0][2])

        for frame_id, split, rgb, gt, _ in frames:
            t0 = time.perf_counter()
            z = est.predict(rgb)
            # Include back-projection in pipeline timing
            mask = np.isfinite(z) & (z > 0.001) & (z <= 5.0)
            if sub > 1:
                K_sub = K.copy()
                K_sub[0, 0] /= sub
                K_sub[1, 1] /= sub
                K_sub[0, 2] /= sub
                K_sub[1, 2] /= sub
                pts, _ = xyz_from_depth(z[::sub, ::sub], K_sub, mask[::sub, ::sub])
            else:
                pts, _ = xyz_from_depth(z, K, mask)
            ms = (time.perf_counter() - t0) * 1000.0

            gt_roi = np.where((gt > 0.001) & (gt <= 5.0), gt, np.nan)
            dm = perc_metrics.depth_metrics(z, gt_roi, median_scaling=False)
            xe = perc_metrics.xyz_error(z, gt_roi, K)
            metric_rows.append({
                "frame_id": frame_id,
                "split": split,
                "config": name,
                "size": size,
                "threads": threads,
                "subsample_step": sub,
                "abs_rel": dm["abs_rel"],
                "rmse": dm["rmse"],
                "delta1": dm["delta1"],
                "coverage": float(mask.mean()),
                "xyz_median_m": xe["xyz_median_m"],
                "xyz_p95_m": xe["xyz_p95_m"],
                "point_count": int(len(pts)),
                "latency_ms": ms,
                "peak_rss_mb": peak_rss_mb(),
            })
            if split == "test" and frame_id == "tum_03" and name in ("torch_392_t4", "torch_196_t4"):
                saved_preds[name] = z

    with open(LAB_DIR / "results" / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(metric_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(metric_rows)

    # Summarize test split
    by_cfg = defaultdict(list)
    for r in metric_rows:
        if r["split"] == "test":
            by_cfg[r["config"]].append(r)

    summary_rows = []
    print("\n=== TEST SPLIT BENCHMARK (frames tum_03..tum_07) ===")
    for c in cfg["configs"]:
        name = c["name"]
        rs = by_cfg[name]
        lats = [x["latency_ms"] for x in rs]
        row = {
            "config": name,
            "abs_rel": float(np.mean([x["abs_rel"] for x in rs])),
            "rmse": float(np.mean([x["rmse"] for x in rs])),
            "delta1": float(np.mean([x["delta1"] for x in rs])),
            "xyz_median_m": float(np.mean([x["xyz_median_m"] for x in rs])),
            "xyz_p95_m": float(np.mean([x["xyz_p95_m"] for x in rs])),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "point_count": int(np.mean([x["point_count"] for x in rs])),
            "peak_rss_mb": float(max(x["peak_rss_mb"] for x in rs)),
        }
        summary_rows.append(row)
        print(f"{name:20s} | AbsRel={row['abs_rel']:.4f} | RMSE={row['rmse']:.4f} | xyz_p95={row['xyz_p95_m']:.4f}m | p50={row['p50_ms']:.1f}ms | p95={row['p95_ms']:.1f}ms | pts={row['point_count']}")

    save_pareto_plot(summary_rows, LAB_DIR / "results" / "comparison.png")
    _, _, vis_rgb, vis_gt, _ = [f for f in frames if f[0] == "tum_03"][0]
    save_failure_case(vis_rgb, vis_gt, saved_preds["torch_392_t4"], saved_preds["torch_196_t4"],
                      LAB_DIR / "results" / "failure_cases.png")

    # E2E HTTP service benchmark using chosen best config (torch_196_t4_fast_pc)
    srv = start_server(host="127.0.0.1", port=0, size=196, threads=4, subsample=4)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read())
        print("\n=== HTTP SERVICE HEALTH ===", health)
        test_frames = [f for f in frames if f[1] == "test"]
        lat_rows = []
        # 3 warm-up + 15 measured requests
        for i in range(3 + 3 * len(test_frames)):
            frame_id, _, _, _, rgb_path = test_frames[i % len(test_frames)]
            payload = rgb_path.read_bytes()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/perceive",
                data=payload,
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            t0 = time.perf_counter()
            resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            if i >= 3:
                lat_rows.append({
                    "frame_id": frame_id,
                    "e2e_ms": e2e_ms,
                    "server_ms": resp["server_ms"],
                    "point_count": resp["point_count"],
                    "deadline_miss": int(e2e_ms > cfg["budget"]["deadline_ms"]),
                })
        with open(LAB_DIR / "results" / "latency.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["frame_id", "e2e_ms", "server_ms", "point_count", "deadline_miss"])
            w.writeheader()
            w.writerows(lat_rows)
        e2e_lats = [r["e2e_ms"] for r in lat_rows]
        misses = sum(r["deadline_miss"] for r in lat_rows)
        print(f"E2E HTTP (N={len(lat_rows)}): p50={np.percentile(e2e_lats, 50):.1f}ms | p95={np.percentile(e2e_lats, 95):.1f}ms | misses(>{cfg['budget']['deadline_ms']}ms)={misses}/{len(lat_rows)} | throughput={1000.0/np.mean(e2e_lats):.2f} req/s")
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
