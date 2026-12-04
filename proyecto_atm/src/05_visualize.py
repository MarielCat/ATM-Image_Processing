import os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
IMG_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/images")
LBL_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/labels")
RESULTS_DIR = os.path.join(BASE_DIR, "proyecto_atm/results")


def generate_visual_comparisons(patient_a="ATM_046", patient_b="ATM_047", slice_idx=64):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Cargar volúmenes CT (Móvil A, Fijo B, Transformado A->B)
    a_ct_path = os.path.join(IMG_DIR, f"{patient_a}.nii.gz")
    b_ct_path = os.path.join(IMG_DIR, f"{patient_b}.nii.gz")
    w_ct_path = os.path.join(RESULTS_DIR, f"{patient_a}_to_{patient_b}_ct.nii.gz")

    # 2. Cargar máscaras bronquiales
    a_mk_path = os.path.join(LBL_DIR, f"{patient_a}.nii.gz")
    b_mk_path = os.path.join(LBL_DIR, f"{patient_b}.nii.gz")
    w_mk_path = os.path.join(RESULTS_DIR, f"{patient_a}_to_{patient_b}_mask.nii.gz")

    for path in [a_ct_path, b_ct_path, w_ct_path, a_mk_path, b_mk_path, w_mk_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Falta el archivo requerido: {path}. Ejecuta primero 04_inference.py.")

    a_ct = sitk.GetArrayFromImage(sitk.ReadImage(a_ct_path))
    b_ct = sitk.GetArrayFromImage(sitk.ReadImage(b_ct_path))
    w_ct = sitk.GetArrayFromImage(sitk.ReadImage(w_ct_path))

    a_mk = sitk.GetArrayFromImage(sitk.ReadImage(a_mk_path))
    b_mk = sitk.GetArrayFromImage(sitk.ReadImage(b_mk_path))
    w_mk = sitk.GetArrayFromImage(sitk.ReadImage(w_mk_path))

    # Figura 1: Cortes coronales CT y error residual
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(np.flipud(a_ct[:, slice_idx, :]), cmap="gray")
    axes[0].set_title(f"{patient_a} (Moving)")

    axes[1].imshow(np.flipud(b_ct[:, slice_idx, :]), cmap="gray")
    axes[1].set_title(f"{patient_b} (Fixed)")

    axes[2].imshow(np.flipud(w_ct[:, slice_idx, :]), cmap="gray")
    axes[2].set_title(f"Warped {patient_a} -> {patient_b}")

    residual = np.abs(b_ct[:, slice_idx, :] - w_ct[:, slice_idx, :])
    axes[3].imshow(np.flipud(residual), cmap="hot")
    axes[3].set_title("Residual Error |B - Warped|")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    ct_fig_path = os.path.join(RESULTS_DIR, "comparacion_ct.png")
    plt.savefig(ct_fig_path, dpi=150)
    plt.close(fig)

    # Figura 2: Proyección MIP 2D del árbol bronquial (Rojo=B, Verde=A, Amarillo=Coincidencia)
    mip_b = np.flipud(np.max(b_mk, axis=1))
    mip_a = np.flipud(np.max(a_mk, axis=1))
    mip_w = np.flipud(np.max(w_mk, axis=1))

    before_rgb = np.stack([mip_b, mip_a, np.zeros_like(mip_b)], axis=-1).astype(float)
    after_rgb = np.stack([mip_b, mip_w, np.zeros_like(mip_b)], axis=-1).astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(before_rgb)
    axes[0].set_title("Before (Red=B, Green=A, Yellow=Overlap)")

    axes[1].imshow(after_rgb)
    axes[1].set_title("After (Red=B, Green=Warped A, Yellow=Overlap)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    airways_fig_path = os.path.join(RESULTS_DIR, "comparacion_airways.png")
    plt.savefig(airways_fig_path, dpi=150)
    plt.close(fig)

    print(f"Figuras guardadas exitosamente en:\n  - {ct_fig_path}\n  - {airways_fig_path}")


if __name__ == "__main__":
    generate_visual_comparisons("ATM_046", "ATM_047", slice_idx=64)