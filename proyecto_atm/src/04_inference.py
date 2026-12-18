import os
import sys
sys.path.append(os.path.dirname(__file__))

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from model_vxm import VxmDense3D, SpatialTransformer3D

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
IMG_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/images")
LBL_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/labels")
MODEL_PATH = os.path.join(BASE_DIR, "proyecto_atm/models/vxm_airways_best.pth")
RESULTS_DIR = os.path.join(BASE_DIR, "proyecto_atm/results")

TRAIN_SHAPE = (64, 64, 64)
FULL_SHAPE = (128, 128, 128)


def jacobian_determinant(flow_np):
    """Percentage of voxels where the deformation folds (determinant of the Jacobian <= 0)."""
    grads = [np.gradient(flow_np[i]) for i in range(3)]
    J = np.empty(flow_np.shape[1:] + (3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            J[..., i, j] = grads[i][j] + (1.0 if i == j else 0.0)
    return np.mean(np.linalg.det(J) <= 0) * 100.0


def global_ncc(a, b):
    """Normalized cross-correlation between two volumes (1 = same intensity pattern)."""
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8))


def register_patient_a_to_b(patient_a="ATM_097", patient_b="ATM_098"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cpu")

    model = VxmDense3D(inshape=TRAIN_SHAPE, int_steps=3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    sitk_a = sitk.ReadImage(os.path.join(IMG_DIR, f"{patient_a}.nii.gz"))
    sitk_b = sitk.ReadImage(os.path.join(IMG_DIR, f"{patient_b}.nii.gz"))
    lbl_a_sitk = sitk.ReadImage(os.path.join(LBL_DIR, f"{patient_a}.nii.gz"))
    lbl_b_sitk = sitk.ReadImage(os.path.join(LBL_DIR, f"{patient_b}.nii.gz"))

    t_a_full = torch.from_numpy(sitk.GetArrayFromImage(sitk_a).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    t_b_full = torch.from_numpy(sitk.GetArrayFromImage(sitk_b).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    l_a_full = torch.from_numpy(sitk.GetArrayFromImage(lbl_a_sitk).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    l_b_full = torch.from_numpy(sitk.GetArrayFromImage(lbl_b_sitk).astype(np.float32)).unsqueeze(0).unsqueeze(0)

    t_a_low = F.interpolate(t_a_full, size=TRAIN_SHAPE, mode="trilinear", align_corners=False)
    t_b_low = F.interpolate(t_b_full, size=TRAIN_SHAPE, mode="trilinear", align_corners=False)

    with torch.no_grad():
        _, flow_low = model(t_a_low, t_b_low)
        flow_full = F.interpolate(flow_low, size=FULL_SHAPE, mode="trilinear", align_corners=False) * 2.0

        transformer_full = SpatialTransformer3D(FULL_SHAPE)
        moved_a_full = transformer_full(t_a_full, flow_full, mode="bilinear")
        moved_lbl_full = transformer_full(l_a_full, flow_full, mode="nearest")

    def dice(y_t, y_p):
        y_p = (y_p > 0.5).float()
        return (2.0 * (y_t * y_p).sum() + 1e-5) / (y_t.sum() + y_p.sum() + 1e-5)

    d_before = dice(l_b_full, l_a_full).item()
    d_after = dice(l_b_full, moved_lbl_full).item()
    folding = jacobian_determinant(flow_full.squeeze(0).numpy())

    print(f"=== Result: {patient_a} transformed to {patient_b} ===")
    print(f"Airway Dice (Before -> After): {d_before:.4f} -> {d_after:.4f}")
    a_np, b_np, w_np = t_a_full.squeeze().numpy(), t_b_full.squeeze().numpy(), moved_a_full.squeeze().numpy()
    print(f"CT MSE      (Before -> After): {np.mean((b_np - a_np) ** 2):.4f} -> {np.mean((b_np - w_np) ** 2):.4f}")
    print(f"CT NCC      (Before -> After): {global_ncc(b_np, a_np):.4f} -> {global_ncc(b_np, w_np):.4f}")
    print(f"Voxels with folding (Jacobian <= 0): {folding:.2f}%")

    out_img_arr = moved_a_full.squeeze().numpy()
    out_lbl_arr = (moved_lbl_full.squeeze().numpy() > 0.5).astype(np.uint8)

    out_img_sitk = sitk.GetImageFromArray(out_img_arr)
    out_img_sitk.CopyInformation(sitk_b)
    sitk.WriteImage(out_img_sitk, os.path.join(RESULTS_DIR, f"{patient_a}_to_{patient_b}_ct.nii.gz"))

    out_lbl_sitk = sitk.GetImageFromArray(out_lbl_arr)
    out_lbl_sitk.CopyInformation(sitk_b)
    sitk.WriteImage(out_lbl_sitk, os.path.join(RESULTS_DIR, f"{patient_a}_to_{patient_b}_mask.nii.gz"))

    print(f"Files saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    register_patient_a_to_b("ATM_097", "ATM_098")
