# -*- coding: utf-8 -*-
"""
TU DONG GAN NHAN (CHI VDV TRONG NUA SAN - LOAI BO TRONG TAI / NGUOI NGOAI SAN).
Su dung 4 goc nua san trong court_points.json de loc chinh xac bang Homography.
Chay: python auto_label.py
"""

import os
import random
import shutil
import cv2
from ultralytics import YOLO

import config
import court_utils


def main():
    raw_dir = os.path.join(config.BASE_DIR, "dataset_raw")
    dataset_dir = os.path.join(config.BASE_DIR, "dataset")

    # Lay ma tran Homography cua nua san de loai trong tai / nguoi ngoai san
    H, _ = court_utils.get_homography_and_polygon(config.VIDEO_PATH)
    model = YOLO("yolov8n.pt")

    images = []
    for root, _, files in os.walk(raw_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(os.path.join(root, file))

    print(f"[INFO] Tim thay {len(images)} anh trong dataset_raw...")
    random.shuffle(images)

    split_idx = int(len(images) * 0.8)
    splits = {"train": images[:split_idx], "val": images[split_idx:]}

    total_boxes = 0
    for split_name, img_list in splits.items():
        img_out_dir = os.path.join(dataset_dir, "images", split_name)
        lbl_out_dir = os.path.join(dataset_dir, "labels", split_name)
        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(lbl_out_dir, exist_ok=True)

        for img_path in img_list:
            filename = os.path.basename(img_path)
            name_no_ext = os.path.splitext(filename)[0]
            shutil.copy(img_path, os.path.join(img_out_dir, filename))

            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            results = model(img_path, classes=[0], conf=0.45, verbose=False)
            players = court_utils.filter_player_boxes(results[0].boxes, H)

            txt_path = os.path.join(lbl_out_dir, f"{name_no_ext}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                for p in players:
                    x1, y1, x2, y2 = p["xyxy"]
                    xc = ((x1 + x2) / 2.0) / img_w
                    yc = ((y1 + y2) / 2.0) / img_h
                    bw = (x2 - x1) / img_w
                    bh = (y2 - y1) / img_h
                    f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                    total_boxes += 1

    yaml_content = f"""path: {dataset_dir.replace(os.sep, '/')}
train: images/train
val: images/val

nc: 1
names: ['player']
"""
    os.makedirs(dataset_dir, exist_ok=True)
    with open(os.path.join(dataset_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"[DONE] Da tu dong gan nhan {len(images)} anh ({total_boxes} bbox VDV trong nua san, da loc trong tai)!")


if __name__ == "__main__":
    main()
