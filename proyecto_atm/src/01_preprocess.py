import os
import sys
import glob
import tempfile
import subprocess
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
RAW_IMG_DIR = os.path.join(BASE_DIR, "TrainBatch1/imagesTr")
RAW_LBL_DIR = os.path.join(BASE_DIR, "TrainBatch1/labelsTr")
OUT_IMG_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/images")
OUT_LBL_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/labels")

TARGET_SPACING = [2.0, 2.0, 2.0]
TARGET_SIZE = (128, 128, 128)
MAX_PATIENTS = 100


def to_lps(img):
    """Reorients a scan to the LPS anatomical orientation, so all patients share the same axes."""
    return sitk.DICOMOrient(img, "LPS")


def load_nifti_smart(path, is_label=False):
    """Reads a NIfTI file (repairing corrupted GZIP headers if needed) and reorients it to LPS."""
    return to_lps(_read_nifti(path, is_label))


def _read_nifti(path, is_label=False):
    pixel_type = sitk.sitkUInt8 if is_label else sitk.sitkInt16
    try:
        return sitk.ReadImage(path, pixel_type)
    except RuntimeError:
        # Some ATM'22 masks have extra bytes before the GZIP header: skip them and read again
        with open(path, "rb") as f:
            raw_data = f.read()

        gz_offset = raw_data.find(b"\x1f\x8b\x08")
        if gz_offset == -1:
            raise ValueError(f"No GZIP header found in {path}")

        with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=True) as tmp:
            tmp.write(raw_data[gz_offset:])
            tmp.flush()
            del raw_data
            img = sitk.ReadImage(tmp.name, pixel_type)

        if is_label:
            arr = (sitk.GetArrayFromImage(img) > 0).astype(np.uint8)
            clean_img = sitk.GetImageFromArray(arr)
            clean_img.CopyInformation(img)
            return clean_img

        return img


def resample_and_pad(image, is_label=False):
    orig_spacing = image.GetSpacing()
    orig_size = image.GetSize()
    new_size = [
        int(round(orig_size[i] * (orig_spacing[i] / TARGET_SPACING[i])))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(TARGET_SPACING)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())

    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1000)

    resampled = resampler.Execute(image)
    arr = sitk.GetArrayFromImage(resampled)

    pad_val = 0 if is_label else -1000
    result = np.full(TARGET_SIZE, pad_val, dtype=arr.dtype)

    src_slices, dst_slices = [], []
    for i in range(3):
        if arr.shape[i] >= TARGET_SIZE[i]:
            start = (arr.shape[i] - TARGET_SIZE[i]) // 2
            src_slices.append(slice(start, start + TARGET_SIZE[i]))
            dst_slices.append(slice(0, TARGET_SIZE[i]))
        else:
            start = (TARGET_SIZE[i] - arr.shape[i]) // 2
            src_slices.append(slice(0, arr.shape[i]))
            dst_slices.append(slice(start, start + arr.shape[i]))

    result[tuple(dst_slices)] = arr[tuple(src_slices)]

    out_img = sitk.GetImageFromArray(result)
    out_img.SetSpacing(TARGET_SPACING)
    return out_img


def normalize_hu(sitk_img):
    arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    arr = np.clip(arr, -1000.0, 400.0)
    arr = (arr + 1000.0) / 1400.0
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(sitk_img)
    return out


def denormalize_hu_for_reg(sitk_img):
    arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    arr = arr * 1400.0 - 1000.0
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(sitk_img)
    return out


def affine_register(fixed_img, moving_img_int16, moving_lbl):
    moving_img = sitk.Cast(moving_img_int16, sitk.sitkFloat32)

    # Initialize by matching the center of mass of the patient's body (air = 0),
    # instead of the center of the image box (more robust to different fields of view)
    body = lambda im: sitk.Clamp(sitk.Cast(im, sitk.sitkFloat32), sitk.sitkFloat32, -1000.0, 400.0) + 1000.0
    initial_transform = sitk.CenteredTransformInitializer(
        body(fixed_img),
        body(moving_img),
        sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.02)
    registration.SetInterpolator(sitk.sitkLinear)

    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=80,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(initial_transform, inPlace=False)

    final_transform = registration.Execute(fixed_img, moving_img)

    reg_img = sitk.Resample(
        moving_img, fixed_img, final_transform, sitk.sitkLinear, -1000.0
    )
    reg_lbl = sitk.Resample(
        moving_lbl, fixed_img, final_transform, sitk.sitkNearestNeighbor, 0
    )
    return reg_img, reg_lbl


def process_single_worker(img_path, ref_out_img_path=None):
    filename = os.path.basename(img_path)
    patient_id = filename.replace("_0000.nii.gz", "")
    lbl_path = os.path.join(RAW_LBL_DIR, filename)

    out_img_path = os.path.join(OUT_IMG_DIR, f"{patient_id}.nii.gz")
    out_lbl_path = os.path.join(OUT_LBL_DIR, f"{patient_id}.nii.gz")

    mov_img = load_nifti_smart(img_path, is_label=False)
    mov_img_res = resample_and_pad(mov_img, is_label=False)
    del mov_img

    mov_lbl = load_nifti_smart(lbl_path, is_label=True)
    mov_lbl_res = resample_and_pad(mov_lbl, is_label=True)
    del mov_lbl

    if ref_out_img_path is None:
        norm_img = normalize_hu(mov_img_res)
        sitk.WriteImage(norm_img, out_img_path)
        sitk.WriteImage(mov_lbl_res, out_lbl_path)
    else:
        fixed_norm = sitk.ReadImage(ref_out_img_path, sitk.sitkFloat32)
        fixed_hu = denormalize_hu_for_reg(fixed_norm)

        reg_img, reg_lbl = affine_register(fixed_hu, mov_img_res, mov_lbl_res)
        reg_norm = normalize_hu(reg_img)

        sitk.WriteImage(reg_norm, out_img_path)
        sitk.WriteImage(reg_lbl, out_lbl_path)


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_LBL_DIR, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(RAW_IMG_DIR, "*_0000.nii.gz")))[:MAX_PATIENTS]
    if not img_paths:
        raise FileNotFoundError(f"No images found in {RAW_IMG_DIR}")

    ref_img_path = img_paths[0]
    ref_id = os.path.basename(ref_img_path).replace("_0000.nii.gz", "")
    ref_out_img = os.path.join(OUT_IMG_DIR, f"{ref_id}.nii.gz")

    if not os.path.exists(ref_out_img):
        subprocess.run([sys.executable, __file__, "--worker", ref_img_path], check=True)

    pending_paths = []
    for p in img_paths[1:]:
        pid = os.path.basename(p).replace("_0000.nii.gz", "")
        if not (
            os.path.exists(os.path.join(OUT_IMG_DIR, f"{pid}.nii.gz"))
            and os.path.exists(os.path.join(OUT_LBL_DIR, f"{pid}.nii.gz"))
        ):
            pending_paths.append(p)

    print(f"Already processed: {len(img_paths) - len(pending_paths)} | Pending to process: {len(pending_paths)}")

    for img_path in tqdm(pending_paths, desc="Completing remaining scans"):
        patient_id = os.path.basename(img_path).replace("_0000.nii.gz", "")
        res = subprocess.run(
            [sys.executable, __file__, "--worker", img_path, ref_out_img]
        )
        if res.returncode != 0:
            print(f"\n[WARNING] {patient_id} failed (exit code {res.returncode}), skipping...")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        ref_arg = sys.argv[3] if len(sys.argv) >= 4 else None
        process_single_worker(sys.argv[2], ref_arg)
    else:
        main()