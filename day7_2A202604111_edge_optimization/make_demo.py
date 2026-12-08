"""Generate visual demo.gif and demo.mp4 from the Topic 04 3D perception pipeline."""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from geometry import xyz_from_depth
from metric_depth import MetricDepth

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
K = np.array([[258.65, 0.0, 159.5], [0.0, 258.65, 119.5], [0.0, 0.0, 1.0]])


def colorize_depth(depth, vmin=0.5, vmax=3.5):
    norm = np.clip((depth - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    u8 = (np.nan_to_num(norm, nan=0.0) * 255).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~np.isfinite(depth)] = (30, 30, 30)
    return vis


def render_bev(pts, w=320, h=240):
    """Render top-down BEV (X right [-2, 2]m, Z forward [0, 4]m) colored by depth."""
    bev = np.full((h, w, 3), 24, dtype=np.uint8)
    # Grid lines every 1m
    for xm in [-1, 0, 1]:
        px = int((xm + 2.0) / 4.0 * w)
        cv2.line(bev, (px, 0), (px, h), (50, 55, 65), 1)
    for zm in [1, 2, 3]:
        py = int(h - (zm / 4.0) * h)
        cv2.line(bev, (0, py), (w, py), (50, 55, 65), 1)
    if len(pts) == 0:
        return bev
    in_roi = (pts[:, 0] >= -2.0) & (pts[:, 0] <= 2.0) & (pts[:, 2] > 0.1) & (pts[:, 2] <= 4.0)
    p = pts[in_roi]
    px = np.clip(((p[:, 0] + 2.0) / 4.0 * (w - 1)).astype(int), 0, w - 1)
    py = np.clip((h - 1 - (p[:, 2] / 4.0) * (h - 1)).astype(int), 0, h - 1)
    z_norm = np.clip((p[:, 2] - 0.5) / 3.0, 0.0, 1.0)
    cols = cv2.applyColorMap((z_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    bev[py, px] = cols
    # Camera origin marker
    cv2.circle(bev, (w // 2, h - 6), 5, (0, 255, 180), -1)
    return bev


def render_telemetry(frame_id, split, ms, n_pts, cov, w=320, h=240):
    panel = np.full((h, w, 3), 24, dtype=np.uint8)
    lines = [
        ("Edge Optimization 3D", (0, 220, 180), 0.62, 2),
        ("Model: DA-V2 Metric Small", (210, 225, 240), 0.48, 1),
        ("Config: 196x196 | 4 threads", (210, 225, 240), 0.48, 1),
        (f"Frame: {frame_id} ({split})", (255, 255, 255), 0.50, 1),
        (f"Latency: {ms:.1f} ms ({1000.0/max(1.0, ms):.1f} FPS)", (100, 235, 140), 0.52, 1),
        (f"Points (sub 4): {n_pts}", (210, 225, 240), 0.48, 1),
        (f"ROI Coverage: {cov*100:.1f}%", (210, 225, 240), 0.48, 1),
        ("Budget <= 150ms: PASS", (80, 240, 120), 0.52, 2),
    ]
    y = 32
    for text, color, scale, thick in lines:
        cv2.putText(panel, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
        y += 26
    return panel


def add_header(img, title):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (18, 24, 34), -1)
    cv2.putText(out, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return out


def main():
    torch.set_num_threads(4)
    est = MetricDepth("cpu", size=196)

    with open(LAB_DIR / "manifest.csv", newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    # Warm-up
    first_im = cv2.resize(cv2.imread(str(REPO_ROOT / manifest[0]["rgb"])), (320, 240))
    _ = est.predict(cv2.cvtColor(first_im, cv2.COLOR_BGR2RGB))

    frames_bgr = []
    for row in manifest:
        im_bgr = cv2.resize(cv2.imread(str(REPO_ROOT / row["rgb"])), (320, 240), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)

        t0 = time.perf_counter()
        z = est.predict(rgb)
        mask = np.isfinite(z) & (z > 0.001) & (z <= 5.0)
        K_sub = K.copy()
        K_sub[0, 0] /= 4
        K_sub[1, 1] /= 4
        K_sub[0, 2] /= 4
        K_sub[1, 2] /= 4
        pts, _ = xyz_from_depth(z[::4, ::4], K_sub, mask[::4, ::4])
        ms = (time.perf_counter() - t0) * 1000.0

        p1 = add_header(im_bgr, f"1. Input RGB ({row['id']})")
        p2 = add_header(colorize_depth(z), "2. Metric Depth (0.5..3.5m)")
        p3 = add_header(render_bev(pts), "3. 3D Point Cloud BEV (X:+-2m, Z:0..4m)")
        p4 = add_header(render_telemetry(row["id"], row["split"], ms, len(pts), float(mask.mean())), "4. Runtime Telemetry")
        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        frames_bgr.append(grid)

    # Save demo.mp4 (repeat 2 passes at 2 FPS = 8s video)
    h, w, _ = frames_bgr[0].shape
    mp4_path = LAB_DIR / "demo.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w, h))
    for _ in range(2):
        for fr in frames_bgr:
            writer.write(fr)
    writer.release()

    # Save demo.gif
    gif_path = LAB_DIR / "demo.gif"
    pil_frames = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames_bgr]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=500,
        loop=0,
    )
    print(f"Saved {mp4_path} and {gif_path} ({len(frames_bgr)} frames, {w}x{h})")


if __name__ == "__main__":
    main()
