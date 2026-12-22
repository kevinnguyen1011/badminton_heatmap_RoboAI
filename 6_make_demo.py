# -*- coding: utf-8 -*-
"""
BUOC 5: Xuat video demo (< 2 phut) chia doi man hinh CHI NUA SAN voi LIVE HEATMAP CHI TIET:
- Ben trai: video goc (vien xanh nua san + bbox do + dau chan xanh la, DA LOC TRONG TAI)
- Ben phai: so do NUA SAN 2D chuan BWF voi HEATMAP TICH LUY TRUC TIEP
            dung cung thuat toan sigma nho + log1p + percentile 98.5% nhu anh mau
            + cham do vi tri hien tai cua VDV

Chay: python 6_make_demo.py
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

import config
import court_utils

# Toc do tua video demo (3 = quet moi 3 frame -> 1 phut demo cho thay 3 phut tran dau,
# giup heatmap day dan va chi tiet nhanh hon ma van < 2 phut). Doi ve 1 neu muon toc do 1x.
DEMO_SPEED_X = 3
DEMO_VIDEO_LEN_SEC = 60  # Do dai file demo xuat ra (60 giay < 2 phut)


def make_gaussian_kernel(radius, sigma):
    """Tao nhan Gaussian 2D nho, sac net de cac vung nhiet khong bi nhoe."""
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel.astype(np.float32)


def add_heat_point(heat_acc, px, py, kernel, radius):
    """Cong nhan Gaussian tai toa do pixel (px, py) tren ban do nhiet tich luy."""
    h, w = heat_acc.shape
    x1 = max(0, px - radius)
    y1 = max(0, py - radius)
    x2 = min(w, px + radius + 1)
    y2 = min(h, py + radius + 1)
    if x1 >= x2 or y1 >= y2:
        return

    kx1 = x1 - (px - radius)
    ky1 = y1 - (py - radius)
    kx2 = kx1 + (x2 - x1)
    ky2 = ky1 + (y2 - y1)
    heat_acc[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]


def make_reference_lut_bgr():
    """Bang mau 256 muc (BGR) giong anh mau: xanh duong -> xanh ngoc -> vang xanh -> cam -> do nau."""
    anchors = np.array([
        [0.00,  30, 115, 184],  # Xanh duong diu
        [0.28,  33, 143, 199],  # Xanh duong sang
        [0.50,  31, 199, 173],  # Xanh ngoc (aqua/teal)
        [0.72, 204, 212,  41],  # Vang xanh (lime-yellow)
        [0.87, 219, 122,  26],  # Cam am
        [1.00, 173,  56,  20],  # Do nau (dinh nong)
    ], dtype=np.float32)

    xs = anchors[:, 0]
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    grid = np.linspace(0.0, 1.0, 256)
    lut[:, 0, 2] = np.clip(np.interp(grid, xs, anchors[:, 1]), 0, 255).astype(np.uint8)  # R
    lut[:, 0, 1] = np.clip(np.interp(grid, xs, anchors[:, 2]), 0, 255).astype(np.uint8)  # G
    lut[:, 0, 0] = np.clip(np.interp(grid, xs, anchors[:, 3]), 0, 255).astype(np.uint8)  # B
    return lut


REF_LUT_BGR = make_reference_lut_bgr()


def render_live_heatmap_panel(canvas_h, heat_acc, to_px, canvas_w, curr_pts_m=None, t_sec=0.0, total_pts=0):
    """
    Ve bang NUA SAN 2D ben phai voi log1p + percentile 98.5%
    de chi tiet ro net tung cum di chuyen giong het anh de bai.
    """
    base = np.full((canvas_h, canvas_w, 3), (226, 226, 226), dtype=np.uint8)
    tl = to_px(0, 0)
    br = to_px(config.COURT_W, config.HALF_L)
    cv2.rectangle(base, tl, br, (106, 157, 58), -1)

    court_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    court_mask[tl[1]:br[1] + 1, tl[0]:br[0] + 1] = True

    nz = heat_acc[(heat_acc > 1e-4) & court_mask]
    if nz.size > 0:
        heat_log = np.log1p(heat_acc * 0.9)
        nz_log = heat_log[(heat_acc > 1e-4) & court_mask]

        # Giu nguong toi thieu o vai giay dau de khong bi chop do choi
        vmax = float(np.percentile(nz_log, 98.5))
        if total_pts < 30:
            vmax = max(vmax, 1.35)

        if vmax > 0:
            norm_vis = np.power(np.clip(heat_log / vmax, 0.0, 1.0), 0.85)
            heat_u8 = (norm_vis * 255).astype(np.uint8)
            colormap = cv2.LUT(cv2.cvtColor(heat_u8, cv2.COLOR_GRAY2BGR), REF_LUT_BGR)

            mask = (norm_vis > 0.10) & court_mask
            alpha = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
            alpha[mask] = np.clip(0.58 + norm_vis[mask] * 0.34, 0.58, 0.90)[:, None]

            base = (colormap.astype(np.float32) * alpha + base.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    # Ve vach san BWF sac net de len tren heatmap
    white = (255, 255, 255)
    w = config.COURT_W
    h = config.HALF_L
    sm = config.SINGLE_MARGIN
    ss = config.SHORT_SERVICE_DIST
    lb = config.LONG_SERVICE_BACK
    cx = w / 2.0

    cv2.rectangle(base, to_px(0, 0), to_px(w, h), white, 2)
    cv2.line(base, to_px(sm, 0), to_px(sm, h), white, 2)
    cv2.line(base, to_px(w - sm, 0), to_px(w - sm, h), white, 2)
    cv2.line(base, to_px(0, ss), to_px(w, ss), white, 2)
    cv2.line(base, to_px(0, h - lb), to_px(w, h - lb), white, 2)
    cv2.line(base, to_px(cx, ss), to_px(cx, h), white, 2)
    cv2.line(base, to_px(-0.08, 0), to_px(w + 0.08, 0), (56, 67, 92), 4)  # Luoi nau diu

    # Ve vi tri hien tai cua VDV
    if curr_pts_m:
        for xm, ym in curr_pts_m:
            cv2.circle(base, to_px(xm, ym), 7, (0, 0, 255), -1)
            cv2.circle(base, to_px(xm, ym), 9, white, 2)

    cv2.putText(
        base,
        f"LIVE HEATMAP ({DEMO_SPEED_X}x) | {t_sec:5.1f}s | N={total_pts}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (45, 45, 45),
        2,
    )
    return base


def main():
    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay file weights: {config.MODEL_WEIGHTS}\n"
            "Hay chay 3_train_yolo.py truoc."
        )

    H, court_poly = court_utils.get_homography_and_polygon(config.VIDEO_PATH)
    poly_int = court_poly.astype(np.int32)
    model = YOLO(config.MODEL_WEIGHTS)
    cap = cv2.VideoCapture(config.VIDEO_PATH)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_out_frames = int(fps * DEMO_VIDEO_LEN_SEC)

    pad = 45
    scale = (vid_h - 2 * pad) / config.HALF_L
    canvas_w = int(config.COURT_W * scale) + 2 * pad

    def to_px(xm, ym):
        return (int(pad + xm * scale), int(pad + ym * scale))

    # Nhan Gaussian nho va sac net (tuong duong ~8 cm tren san thuc)
    heat_acc = np.zeros((vid_h, canvas_w), dtype=np.float32)
    sigma = max(5.5, 0.08 * scale)
    radius = int(np.ceil(3.0 * sigma))
    kernel = make_gaussian_kernel(radius=radius, sigma=sigma)

    out_w = vid_w + canvas_w
    writer = cv2.VideoWriter(
        config.DEMO_VIDEO_OUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, vid_h),
    )

    frame_idx = 0
    written_frames = 0
    total_pts = 0
    print(
        f"[INFO] Dang xuat video demo CHI TIET ({DEMO_VIDEO_LEN_SEC}s @ {DEMO_SPEED_X}x -> "
        f"hien thi {DEMO_VIDEO_LEN_SEC * DEMO_SPEED_X}s tran dau) -> '{config.DEMO_VIDEO_OUT}'..."
    )

    while cap.isOpened() and written_frames < max_out_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % DEMO_SPEED_X == 0:
            cv2.polylines(frame, [poly_int], isClosed=True, color=(0, 255, 0), thickness=2)

            results = model.predict(frame, conf=config.CONF_THRESHOLD, verbose=False)
            players = court_utils.filter_player_boxes(results[0].boxes, H)

            curr_pts_m = []
            for p in players:
                x1, y1, x2, y2 = p["xyxy"]
                court_utils.draw_player_box_and_foot(frame, x1, y1, x2, y2)
                xm, ym = p["foot_m"]
                curr_pts_m.append((xm, ym))

                px, py = to_px(xm, ym)
                add_heat_point(heat_acc, px, py, kernel, radius)
                total_pts += 1

            t_sec = frame_idx / fps
            court_panel = render_live_heatmap_panel(
                vid_h, heat_acc, to_px, canvas_w,
                curr_pts_m=curr_pts_m, t_sec=t_sec, total_pts=total_pts,
            )
            writer.write(np.hstack([frame, court_panel]))
            written_frames += 1

            if written_frames % 100 == 0:
                print(f"  -> Da render {written_frames}/{max_out_frames} frames (t_tran={t_sec:.1f}s) | N={total_pts} diem")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[DONE] Da xuat video demo '{config.DEMO_VIDEO_OUT}' ({written_frames} frames, ~{written_frames/fps:.1f}s).")


if __name__ == "__main__":
    main()
