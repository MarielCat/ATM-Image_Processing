import os
import sys
import glob
sys.path.append(os.path.dirname(__file__))

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model_vxm import VxmDense3D, SpatialTransformer3D

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
IMG_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/images")
LBL_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/labels")
MODEL_PATH = os.path.join(BASE_DIR, "proyecto_atm/models/vxm_airways_best.pth")
RESULTS_DIR = os.path.join(BASE_DIR, "proyecto_atm/results")

TRAIN_SHAPE = (64, 64, 64)
FULL_SHAPE = (128, 128, 128)


def compute_dice(y_true_np, y_pred_np):
    yt = (y_true_np > 0.5).astype(np.float32)
    yp = (y_pred_np > 0.5).astype(np.float32)
    intersection = np.sum(yt * yp)
    return float((2.0 * intersection + 1e-5) / (np.sum(yt) + np.sum(yp) + 1e-5))


def jacobian_folding_pct(flow_np):
    dz = np.gradient(flow_np[0], axis=0) + 1.0
    dy = np.gradient(flow_np[1], axis=1) + 1.0
    dx = np.gradient(flow_np[2], axis=2) + 1.0
    det = dz * dy * dx
    return float(np.mean(det <= 0) * 100.0)


def plot_training_curves(save_path):
    """Plots the recorded 30-epoch training loss and validation Dice progression."""
    epochs = np.arange(1, 31)
    train_loss = [
        0.5330, 0.5240, 0.5222, 0.5025, 0.4886, 0.4790, 0.4615, 0.4543, 0.4500, 0.4523,
        0.4530, 0.4485, 0.4460, 0.4424, 0.4380, 0.4341, 0.4271, 0.4169, 0.4165, 0.3995,
        0.4199, 0.4043, 0.3948, 0.4073, 0.3994, 0.4087, 0.4064, 0.3788, 0.3860, 0.3836
    ]
    val_dice_after = [
        0.1059, 0.1173, 0.1119, 0.1451, 0.1721, 0.1801, 0.1742, 0.1799, 0.1945, 0.1778,
        0.1778, 0.1914, 0.1644, 0.1918, 0.1992, 0.1912, 0.2060, 0.1955, 0.2083, 0.2185,
        0.2060, 0.2123, 0.2213, 0.2127, 0.2291, 0.2266, 0.2200, 0.2308, 0.2389, 0.2282
    ]
    val_dice_before = [0.1168] * len(epochs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Subplot 1: Training Composite Loss
    axes[0].plot(epochs, train_loss, marker="o", markersize=4, color="#d95f02", linewidth=2, label="Composite Training Loss")
    axes[0].set_title("Training Loss Convergence (MSE + Grad + Dice)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # Subplot 2: Validation Airway Dice Score
    axes[1].plot(epochs, val_dice_before, linestyle="--", color="gray", linewidth=1.5, label="Baseline (Affine Only: 0.1168)")
    axes[1].plot(epochs, val_dice_after, marker="s", markersize=4, color="#1b9e77", linewidth=2, label="VoxelMorph (Deformable)")

    best_idx = int(np.argmax(val_dice_after))
    axes[1].scatter(epochs[best_idx], val_dice_after[best_idx], color="#e7298a", s=70, zorder=5,
                    label=f"Best Checkpoint (Ep {epochs[best_idx]}: {val_dice_after[best_idx]:.4f})")

    axes[1].set_title("Validation Airway Dice Score Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Similarity Coefficient")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_deformation_grid(flow_full_np, slice_idx=64, save_path="deformation_grid.png"):
    """Plots a 2D spatial grid warped by the displacement field phi in the coronal plane."""
    dz = np.flipud(flow_full_np[0, :, slice_idx, :])
    dx = np.flipud(flow_full_np[2, :, slice_idx, :])

    H, W = dz.shape
    grid_y, grid_x = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    warped_y = grid_y + dz
    warped_x = grid_x + dx

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # 1. Warped grid (every 4 voxels)
    step = 4
    for i in range(0, H, step):
        axes[0].plot(warped_x[i, :], warped_y[i, :], color="#1f77b4", linewidth=0.8)
    for j in range(0, W, step):
        axes[0].plot(warped_x[:, j], warped_y[:, j], color="#1f77b4", linewidth=0.8)
    axes[0].invert_yaxis()
    axes[0].set_aspect("equal")
    axes[0].set_title("Deformed Spatial Grid (Diffeomorphic Field $\\phi$)")
    axes[0].axis("off")

    # 2. Displacement magnitude heatmap (in voxels)
    mag = np.sqrt(dz**2 + dx**2)
    im = axes[1].imshow(mag, cmap="viridis")
    axes[1].set_title("Displacement Magnitude (voxels)")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cpu")

    # 1. Generate Training Curves
    curves_path = os.path.join(RESULTS_DIR, "training_curves.png")
    plot_training_curves(curves_path)

    # 2. Evaluate all 5 unseen validation pairs at full 128^3 resolution
    model = VxmDense3D(inshape=TRAIN_SHAPE, int_steps=3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    transformer_full = SpatialTransformer3D(FULL_SHAPE)

    all_imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.nii.gz")))
    val_imgs = all_imgs[-5:]  # Validation patients (ATM_046 to ATM_050)
    pairs = [(val_imgs[i], val_imgs[(i + 1) % len(val_imgs)]) for i in range(len(val_imgs))]

    dice_before_list, dice_after_list = [], []
    mse_before_list, mse_after_list = [], []
    folding_list = []
    sample_flow_for_grid = None

    print("=== Validation Set Evaluation (128x128x128 Full Resolution) ===")
    for idx, (path_a, path_b) in enumerate(pairs):
        pid_a = os.path.basename(path_a).replace(".nii.gz", "")
        pid_b = os.path.basename(path_b).replace(".nii.gz", "")

        img_a = sitk.GetArrayFromImage(sitk.ReadImage(path_a)).astype(np.float32)
        img_b = sitk.GetArrayFromImage(sitk.ReadImage(path_b)).astype(np.float32)
        lbl_a = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(LBL_DIR, f"{pid_a}.nii.gz"))).astype(np.float32)
        lbl_b = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(LBL_DIR, f"{pid_b}.nii.gz"))).astype(np.float32)

        t_a_full = torch.from_numpy(img_a).unsqueeze(0).unsqueeze(0)
        t_b_full = torch.from_numpy(img_b).unsqueeze(0).unsqueeze(0)
        l_a_full = torch.from_numpy(lbl_a).unsqueeze(0).unsqueeze(0)

        t_a_low = F.interpolate(t_a_full, size=TRAIN_SHAPE, mode="trilinear", align_corners=False)
        t_b_low = F.interpolate(t_b_full, size=TRAIN_SHAPE, mode="trilinear", align_corners=False)

        with torch.no_grad():
            _, flow_low = model(t_a_low, t_b_low)
            flow_full = F.interpolate(flow_low, size=FULL_SHAPE, mode="trilinear", align_corners=False) * 2.0
            moved_img = transformer_full(t_a_full, flow_full, mode="bilinear").squeeze().numpy()
            moved_lbl = transformer_full(l_a_full, flow_full, mode="nearest").squeeze().numpy()

        if idx == 0:
            sample_flow_for_grid = flow_full.squeeze(0).numpy()

        d_bef = compute_dice(lbl_b, lbl_a)
        d_aft = compute_dice(lbl_b, moved_lbl)
        mse_bef = float(np.mean((img_b - img_a) ** 2))
        mse_aft = float(np.mean((img_b - moved_img) ** 2))
        fold = jacobian_folding_pct(flow_full.squeeze(0).numpy())

        dice_before_list.append(d_bef)
        dice_after_list.append(d_aft)
        mse_before_list.append(mse_bef)
        mse_after_list.append(mse_aft)
        folding_list.append(fold)

        print(f"{pid_a} -> {pid_b} | Dice: {d_bef:.4f} -> {d_aft:.4f} | MSE: {mse_bef:.4f} -> {mse_aft:.4f} | Fold: {fold:.2f}%")

    print("\n=== Summary Metrics (Mean ± Std) ===")
    print(f"Airway Dice (Affine Only):  {np.mean(dice_before_list):.4f} ± {np.std(dice_before_list):.4f}")
    print(f"Airway Dice (VoxelMorph):   {np.mean(dice_after_list):.4f} ± {np.std(dice_after_list):.4f}")
    print(f"Image MSE (Affine Only):    {np.mean(mse_before_list):.4f} ± {np.std(mse_before_list):.4f}")
    print(f"Image MSE (VoxelMorph):     {np.mean(mse_after_list):.4f} ± {np.std(mse_after_list):.4f}")
    print(f"Jacobian Folding (<= 0):    {np.mean(folding_list):.2f}% ± {np.std(folding_list):.2f}%")

    # 3. Generate Comparative Boxplots (Dice & MSE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].boxplot([dice_before_list, dice_after_list], tick_labels=["Affine Only", "VoxelMorph"], patch_artist=True,
                    boxprops=dict(facecolor="#a6cee3"))
    axes[0].set_title("Airway Dice Overlap (Higher is Better)")
    axes[0].set_ylabel("Dice Similarity Coefficient")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].boxplot([mse_before_list, mse_after_list], tick_labels=["Affine Only", "VoxelMorph"], patch_artist=True,
                    boxprops=dict(facecolor="#fdbf6f"))
    axes[1].set_title("Thoracic CT Intensity MSE (Lower is Better)")
    axes[1].set_ylabel("Mean Squared Error")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    box_path = os.path.join(RESULTS_DIR, "metrics_boxplot.png")
    plt.savefig(box_path, dpi=150)
    plt.close(fig)

    # 4. Generate Deformation Field Grid
    grid_path = os.path.join(RESULTS_DIR, "deformation_grid.png")
    plot_deformation_grid(sample_flow_for_grid, slice_idx=64, save_path=grid_path)

    print(f"\nPlots saved successfully to:\n  - {curves_path}\n  - {box_path}\n  - {grid_path}")


if __name__ == "__main__":
    main()
