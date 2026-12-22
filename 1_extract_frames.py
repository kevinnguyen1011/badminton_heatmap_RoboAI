# -*- coding: utf-8 -*-
"""
BUOC 1: Trich xuat khung hinh tu video tran dau de gan nhan (dataset).
Chay: python 01_extract_frames.py
"""

import os
import cv2
import config


def main():
    if not os.path.exists(config.VIDEO_PATH):
        raise FileNotFoundError(
            f"Khong tim thay video: {config.VIDEO_PATH}\n"
            f"Hay dat file video ten 'input_match.mp4' vao thu muc: {config.BASE_DIR}"
        )

    os.makedirs(config.DATASET_RAW_DIR, exist_ok=True)
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * config.EXTRACT_INTERVAL_SEC))

    frame_idx = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            out_path = os.path.join(config.DATASET_RAW_DIR, f"frame_{saved:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"[DONE] Da trich xuat {saved} anh vao '{config.DATASET_RAW_DIR}'.")
    print("Buoc tiep theo:")
    print("  1. Loc bo anh mo / nghi giua hiep / quay can canh.")
    print("  2. Gan nhan class 'player' (om sat tu dinh dau den day giay) theo dinh dang YOLO.")
    print("  3. Dat vao thu muc dataset/ va tao file dataset/data.yaml, sau do chay 02_train_yolo.py.")


if __name__ == "__main__":
    main()
