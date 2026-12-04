# 3D Inter-Subject Airway Tree & Thoracic CT Registration using VoxelMorph

This is a complete 3D medical image registration pipeline in PyTorch designed to morph a moving patient's thoracic CT scan and bronchial airway segmentation (Patient $A$) into the anatomical space of a fixed target patient (Patient $B$). The dataset used comes from the **Airway Tree Modeling (ATM'22)** challenge (`TrainBatch1`).

Because inter-subject pulmonary registration involves large global differences (ribcage size, inspiration depth) alongside fine tubular branching structures, the pipeline combines **classical affine pre-alignment** with a **diffeomorphic 3D U-Net (VoxelMorph)** trained under semi-supervised guidance (intensity similarity + deformation smoothness + airway Dice overlap).

---

## 1. Project Structure

```text
Project 2/
├── TrainBatch1/                     # Raw dataset (nnU-Net format, ignored in Git)
│   ├── imagesTr/                    # Raw thoracic CT scans (ATM_XXX_0000.nii.gz)
│   └── labelsTr/                    # Raw binary airway masks (ATM_XXX_0000.nii.gz)
└── proyecto_atm/
    ├── data_processed/              # Generated during Step 1 (ignored in Git)
    │   ├── images/                  # Resampled, affine-aligned, normalized CTs (128x128x128)
    │   └── labels/                  # Resampled, affine-aligned binary masks (128x128x128)
    ├── models/
    │   └── vxm_airways_best.pth     # Best model checkpoint based on validation Dice
    ├── results/
    │   ├── ATM_046_to_ATM_047_ct.nii.gz
    │   ├── ATM_046_to_ATM_047_mask.nii.gz
    │   ├── comparacion_ct.png
    │   └── comparacion_airways.png
    └── src/
        ├── 01_preprocess.py         # Smart NIfTI loader, resampling, affine registration, HU norm
        ├── 02_dataset.py            # PyTorch Dataset with on-the-fly downsampling (64x64x64)
        ├── model_vxm.py             # Pure PyTorch 3D VoxelMorph + Scaling & Squaring + Losses
        ├── 03_train.py              # Semi-supervised training loop (MSE + Grad L2 + Dice)
        ├── 04_inference.py          # Multi-resolution inference, Jacobian check & NIfTI export
        └── 05_visualize.py          # Generates coronal CT and MIP airway comparison figures
```

---

## 2. Setup & Installation


### 1. Clone the Repository & Create a Virtual Environment
1. Clone this repository and navigate to the project root directory:
   ```bash
   git clone <YOUR_REPOSITORY_URL>
   cd <YOUR_REPOSITORY_FOLDER>
   ```

2. Create and activate an isolated Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Upgrade `pip` and install the required Python dependencies:
   ```bash
   pip install --upgrade pip
   pip install torch numpy SimpleITK matplotlib tqdm
   ```
   *(Optional: If running on a CPU-only Linux machine and you want a faster, lightweight PyTorch installation without CUDA binaries, run:)*
   ```bash
   pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install numpy SimpleITK matplotlib tqdm
   ```

### 2. Download & Extract the Dataset
Because raw medical CT volumes are excluded from Git via `.gitignore`, download them separately:

1. Download **`TrainBatch1.rar`** from the official **Airway Tree Modeling (ATM'22)** challenge repository (Grand Challenge / Zenodo).
2. Place `TrainBatch1.rar` inside the root directory of this project (at the exact same level as `proyecto_atm/`).
3. Install `unrar` (if not already installed on Linux) and extract the archive:
   ```bash
   sudo apt update && sudo apt install -y unrar
   unrar x TrainBatch1.rar
   ```
4. Verify that the extracted folders are named `imagesTr` and `labelsTr` inside `TrainBatch1/`.

---

## 3. Step-by-Step Execution Guide

Run all commands from the **project root directory**:

### Step 1: Preprocessing & Affine Pre-Alignment
Resamples the first 50 patients to `2.0 x 2.0 x 2.0 mm` isotropic spacing, crops/pads them to `128 x 128 x 128`, repairs corrupted NIfTI label padding headers, normalizes Hounsfield Units (`[-1000, 400]` $\rightarrow$ `[0, 1]`), and performs 3D affine registration against reference patient `ATM_001`:
```bash
python3 proyecto_atm/src/01_preprocess.py
```
* **Expected output:** Creates `proyecto_atm/data_processed/images/` and `labels/` containing 50 `.nii.gz` files each (~3–4 minutes). Each patient runs in an isolated subprocess (`subprocess.run`) to prevent RAM spikes.

### Step 2: Train the 3D VoxelMorph Model
Trains the diffeomorphic 3D U-Net on 45 patients (downsampled on the fly to `64 x 64 x 64` for CPU/RAM efficiency) while validating on 5 held-out patients (`ATM_046`–`ATM_050`):
```bash
python3 proyecto_atm/src/03_train.py
```
* **Expected output:** Logs training loss and validation airway Dice score across 30 epochs (~5 minutes on a standard laptop CPU) and saves the best model checkpoint to `proyecto_atm/models/vxm_airways_best.pth`.

### Step 3: Run Inference (Transform Patient A into Patient B)
Loads the trained checkpoint, predicts the dense displacement field $\phi$ for unseen validation pair `ATM_046` $\rightarrow$ `ATM_047`, upsamples $\phi$ back to `128 x 128 x 128`, and warps the full-resolution CT and airway mask:
```bash
python3 proyecto_atm/src/04_inference.py
```
* **Expected output:** Prints the before/after Dice score and Jacobian determinant folding percentage (`<= 0`), and saves:
  * `proyecto_atm/results/ATM_046_to_ATM_047_ct.nii.gz`
  * `proyecto_atm/results/ATM_046_to_ATM_047_mask.nii.gz`

*(To register any other pair of patients, open `proyecto_atm/src/04_inference.py` and edit the patient IDs in the last line: `register_patient_a_to_b("ATM_048", "ATM_049")`.)*

### Step 4: Generate Visual Comparison Figures
Generates the coronal CT slice comparison (`comparacion_ct.png`) and the 2D Maximum Intensity Projection (MIP) airway overlay (`comparacion_airways.png`) inside `proyecto_atm/results/`:
```bash
python3 proyecto_atm/src/05_visualize.py
```

---

## 4. Technical Pipeline Overview

1. **Corrupted Header Recovery (`load_nifti_smart`):** Several raw mask files in `labelsTr/` contained leading null-byte (`0x00`) padding before the GZIP magic bytes (`0x1f 0x8b 0x08`). A custom binary parser locates the true GZIP stream offset and reconstructs valid NIfTI volumes while preserving spatial metadata.
2. **Isotropic Resampling & Center Padding/Cropping:** CT scans and masks are resampled to `2.0 x 2.0 x 2.0 mm` spacing (trilinear for CT, nearest-neighbor for masks) and standardized to `128 x 128 x 128`.
3. **Global Affine Registration:** Aligns all patients to `ATM_001` using a 3D Affine transformation (`SimpleITK.ImageRegistrationMethod` optimizing Mattes Mutual Information).
4. **Diffeomorphic 3D VoxelMorph (`model_vxm.py`):** Predicts a 3D velocity field via a lightweight U-Net and applies 3 steps of *Scaling and Squaring* (`VecInt3D`) to guarantee a smooth, invertible displacement field $\phi$.
5. **Composite Loss Function:**
   $$\mathcal{L}_{total} = \mathcal{L}_{MSE}(I_B, I_A \circ \phi) + \lambda \mathcal{L}_{grad}(\phi) + \gamma \mathcal{L}_{Dice}(S_B, S_A \circ \phi)$$
   with weights $\lambda = 0.05$ and $\gamma = 0.5$.

---

## 5. Results & Interpretation

### Quantitative Progression
* **Validation Airway Dice Score:** Improved from **`0.1168`** (after affine registration alone) to **`0.2389`** (after VoxelMorph deformable registration) across unseen validation pairs—more than **doubling** anatomical overlap.

### Visual Interpretation
1. **Bronchial Tree Alignment (`comparacion_airways.png`):**
   * In the Maximum Intensity Projection (MIP) overlay (**Red** = Fixed Patient $B$, **Green** = Moving Patient $A$, **Yellow** = Exact Overlap), the initial affine alignment shows a clear horizontal shift in the trachea and main carina.
   * After VoxelMorph warping, the **trachea turns almost entirely yellow** and the primary bronchial bifurcation shifts upward to match Patient $B$'s geometry, confirming successful macro-anatomical registration.
2. **Thoracic CT Deformation (`comparacion_ct.png`):**
   * Comparing *Moving Patient A* against *Warped A $\rightarrow$ B* demonstrates that the network vertically elongates the ribcage and curves the apical lung boundaries to match the narrower, taller thoracic cavity of Patient $B$.

---

## 6. Limitations & Known Failure Modes

* **Inter-Subject Topological Differences (Distal Branches):** Subsegmental and terminal bronchioles vary naturally in branching topology across individuals (e.g., bifurcations vs. trifurcations). Peripheral branches remain partially unmatched because no smooth one-to-one diffeomorphism can map non-existent branches without tearing tissue.
* **Resolution Bottleneck (`64³` Training Grid):** Downsampling to `64 x 64 x 64` to fit CPU/RAM constraints smooths out fine 1–2 voxel distal airways, restricting the displacement field to coarse regional deformations.
* **Contrast Sensitivity in MSE Loss:** The residual error map (`|B - Warped|`) exhibits high intensity differences in the mediastinum and diaphragm because Patient $B$ contains bright intravenous contrast in the heart and aorta whereas Patient $A$ is a non-contrast scan. Mean Squared Error (`MSE`) penalizes raw pixel intensity differences rather than local structural correlation (such as `LNCC`).
* **Boundary Zero-Padding Artifacts:** Mild wave-like artifacts appear near the upper shoulder corners of the warped CT when displacement vectors sample outside the `128³` field of view using zero-padding (`padding_mode="zeros"`).