# -*- coding: utf-8 -*-
"""
BUOC 2: Huan luyen va danh gia mo hinh YOLOv8 tren dataset tu tao.
Chay: python 02_train_yolo.py
"""

import os
import shutil
from ultralytics import YOLO
import config


def main():
    if not os.path.exists(config.DATA_YAML):
        raise FileNotFoundError(
            f"Khong tim thay file cau hinh dataset: {config.DATA_YAML}\n"
            "Hay hoan tat gan nhan (auto_label.py) va tao file dataset/data.yaml truoc khi train."
        )

    base_model = "yolov8n.yaml" if config.TRAIN_FROM_SCRATCH else "yolov8n.pt"
    epochs = max(config.TRAIN_EPOCHS, 150) if config.TRAIN_FROM_SCRATCH else config.TRAIN_EPOCHS

    print(f"[INFO] Bat dau train: model={base_model}, epochs={epochs}, imgsz={config.TRAIN_IMGSZ}, device={config.TRAIN_DEVICE}")
    model = YOLO(base_model)
    model.train(
        data=config.DATA_YAML,
        epochs=20,
        imgsz=config.TRAIN_IMGSZ,
        batch=config.TRAIN_BATCH,
        patience=15,
        fliplr=0.5,   # Hop le voi goc quay doi xung phia sau san
        flipud=0.0,   # KHONG lat doc (pha vo phoi canh goc quay)
        mosaic=0.8,
        device=config.TRAIN_DEVICE,
        project=os.path.join(config.BASE_DIR, "runs", "train"),
        name="badminton_player",
        exist_ok=True,
    )

    metrics = model.val()
    print("\n===== KET QUA DANH GIA TREN TAP VALIDATION =====")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP@50    : {metrics.box.map50:.4f}")
    print(f"mAP@50-95 : {metrics.box.map:.4f}")

    best_src = os.path.join(config.BASE_DIR, "runs", "train", "badminton_player", "weights", "best.pt")
    if os.path.exists(best_src):
        os.makedirs(config.WEIGHTS_DIR, exist_ok=True)
        shutil.copy2(best_src, config.MODEL_WEIGHTS)
        print(f"[DONE] Da luu file trong so tot nhat tai: {config.MODEL_WEIGHTS}")


if __name__ == "__main__":
    main()
