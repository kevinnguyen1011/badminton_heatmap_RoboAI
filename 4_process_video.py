# -*- coding: utf-8 -*-
"""
BUOC 3: Chon 4 goc NUA SAN GAN, chay YOLOv8 tren video 10 phut,
loc bo trong tai / giam bien / ben kia luoi, quy doi Homography,
luu foot_points.csv va tu dong xuat anh heatmap nua san.
Chay: python 03_process_video.py
"""

import csv
import importlib
import os
import time
import cv2
from ultralytics import YOLO

import config
import court_utils


def process_video():
    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay file weights: {config.MODEL_WEIGHTS}\n"
            "Hay chay 02_train_yolo.py (hoac copy best.pt vao thu muc weights/)."
        )

    H, _ = court_utils.get_homography_and_polygon(config.VIDEO_PATH)
    model = YOLO(config.MODEL_WEIGHTS)
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    rows = []
    frame_idx = 0
    processed = 0
    t_start = time.time()

    print(
        f"[INFO] Quet NUA SAN GAN: {total_frames} frames (~{total_frames/fps/60:.1f} phut) "
        f"| stride={config.FRAME_STRIDE} | max_players={config.MAX_PLAYERS}..."
    )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % config.FRAME_STRIDE == 0:
            processed += 1
            results = model.predict(frame, conf=config.CONF_THRESHOLD, verbose=False)
            players = court_utils.filter_player_boxes(results[0].boxes, H)

            t_sec = round(frame_idx / fps, 2)
            for p in players:
                xm, ym = p["foot_m"]
                rows.append((frame_idx, t_sec, xm, ym))

        frame_idx += 1
        if frame_idx % 500 == 0:
            print(f"  -> Da duyet {frame_idx}/{total_frames} frames | Thu duoc {len(rows)} diem hop le")

    cap.release()
    elapsed = time.time() - t_start
    print(f"[INFO] Hoan tat trong {elapsed:.1f}s | Da xu ly {processed} frames ({processed/max(elapsed,1e-6):.1f} FPS)")

    with open(config.CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "time_sec", "x_m", "y_m"])
        writer.writerows(rows)

    print(f"[DONE] Da luu {len(rows)} diem NUA SAN vao '{config.CSV_OUTPUT}'.")


def main():
    process_video()
    plotter = importlib.import_module("5_plot_heatmap")
    plotter.main()


if __name__ == "__main__":
    main()
