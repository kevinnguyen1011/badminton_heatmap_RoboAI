# -*- coding: utf-8 -*-
"""
BUOC 4: Doc file foot_points.csv (CHI NUA SAN), in bang thong ke % vung hoat dong
va xuat 1 anh heatmap duy nhat: output_heatmap_half.png
(Su dung luoi 2D + GaussianBlur + bang mau tuy chinh giong anh mau:
 xanh duong -> xanh ngoc -> vang xanh -> cam -> do nau, khong vien tim toi, khong vong dong muc.)

Chay: python 5_plot_heatmap.py
"""

import csv
import os
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import config
import court_utils


def make_reference_colormap():
    """Bang mau nhiet tuy chinh giong anh mau (khong co vien tim/den)."""
    stops = [
        (0.00, (0.12, 0.45, 0.72, 0.00)),  # Trong suot hoan toan
        (0.10, (0.12, 0.45, 0.72, 0.72)),  # Xanh duong diu (vung thap)
        (0.32, (0.13, 0.56, 0.78, 0.78)),  # Xanh duong sang
        (0.52, (0.12, 0.78, 0.68, 0.82)),  # Xanh ngoc (aqua/teal)
        (0.72, (0.80, 0.83, 0.16, 0.86)),  # Vang xanh (lime-yellow)
        (0.87, (0.86, 0.48, 0.10, 0.90)),  # Cam am
        (1.00, (0.68, 0.22, 0.08, 0.94)),  # Do nau (diem nong nhat)
    ]
    return LinearSegmentedColormap.from_list("badminton_ref", stops, N=256)


def load_points(csv_path=None):
    csv_path = csv_path or config.CSV_OUTPUT
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Chua co file '{csv_path}'!\n"
            "Hay chay 'python 4_process_video.py' truoc de quet nua san va tao CSV."
        )

    xs, ys = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x_m"]))
            ys.append(float(row["y_m"]))
    return np.array(xs), np.array(ys)


def print_zone_stats(ys):
    """In thong ke % thoi gian hoat dong theo 3 vung chien thuat (dien vao bao cao)."""
    total = len(ys)
    if total == 0:
        return
    front = np.sum(ys <= 1.98) / total * 100
    mid = np.sum((ys > 1.98) & (ys <= 4.50)) / total * 100
    back = np.sum(ys > 4.50) / total * 100

    print("\n THONG KE VUNG HOAT DONG NUA SAN ")
    print(f"Vung truoc (0.00 - 1.98 m, sat luoi) : {front:5.1f}%")
    print(f"Vung giua  (1.98 - 4.50 m, phong thu): {mid:5.1f}%")
    print(f"Vung sau   (> 4.50 m, cuoi san)      : {back:5.1f}%")
    print(f"Tong so diem hop le                  : {total} diem")


def build_smooth_heatmap(xs, ys, grid_w=360, grid_h=395, sigma=4.5):
    """
    Tao luoi mat do 2D, lam muot bang GaussianBlur va nen theo log/percentile
    de 1 diem dung yen khong lan at toan bo vung di chuyen thuc te.
    """
    hist, _, _ = np.histogram2d(
        ys,
        xs,
        bins=[grid_h, grid_w],
        range=[[0.0, config.HALF_L], [0.0, config.COURT_W]],
    )
    heat = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Dung log1p + cat nguong percentile 98.5% de vung xanh ngoc / vang / cam / do noi ro nhu anh mau
    nonzero = heat[heat > 1e-4]
    if nonzero.size == 0:
        return np.zeros_like(heat)

    heat = np.log1p(heat * 3.0)
    nz_log = heat[heat > 1e-4]
    vmax = float(np.percentile(nz_log, 98.5))
    if vmax > 0:
        heat = np.clip(heat / vmax, 0.0, 1.0)
        heat = np.power(heat, 0.85)
    return heat


def main():
    xs, ys = load_points()
    if len(xs) == 0:
        print("[WARN] File CSV khong co diem toa do nao.")
        return

    print_zone_stats(ys)

    fig, ax = plt.subplots(figsize=(6, 6.6), dpi=220)
    court_utils.draw_half_court_mpl(ax)

    if len(xs) > 5:
        heat = build_smooth_heatmap(xs, ys, grid_w=360, grid_h=395, sigma=4.5)
        cmap = make_reference_colormap()
        ax.imshow(
            heat,
            extent=[0.0, config.COURT_W, config.HALF_L, 0.0],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
            aspect="equal",
            zorder=2,
        )

    ax.set_title("heatmap các vận động viên nửa sân cầu", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(config.HEATMAP_OUT, dpi=220)
    plt.close(fig)
    print(f"[DONE] Da xuat '{config.HEATMAP_OUT}'.")


if __name__ == "__main__":
    main()
