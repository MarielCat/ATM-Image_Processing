# ATM Registration — Group 1

**Inter-patient registration of thoracic CT scans (ATM'22) with VoxelMorph**

Lucila Borinsky, Sahara Mariel Monroy Romero, Diego Bonelli · INSA Lyon

This project registers the chest CT scan and the airway tree of one patient (moving image, patient A) onto another patient (fixed image, patient B). The data comes from the **Airway Tree Modeling (ATM'22)** challenge (`TrainBatch1`).

The pipeline has two stages:
1. **Classical affine pre-alignment** (SimpleITK, Mattes mutual information) to remove global differences in position, size and orientation.
2. **Diffeomorphic VoxelMorph** (3D U-Net + scaling and squaring, implemented in PyTorch) to learn the local deformations. It is trained with a semi-supervised loss: intensity similarity (MSE) + smoothness of the deformation + airway Dice overlap.

---

## 1. Project structure

```text
ATM-Image_Processing/
├── TrainBatch1/                 # Raw dataset (not in Git)
│   ├── imagesTr/                # CT scans  (ATM_XXX_0000.nii.gz)
│   └── labelsTr/                # Airway masks (ATM_XXX_0000.nii.gz)
└── proyecto_atm/
    ├── data_processed/          # Created by step 1 (not in Git)
    │   ├── images/              # Reoriented, resampled, affine-aligned, normalized CTs (128^3)
    │   └── labels/              # Same transformations for the airway masks
    ├── models/
    │   └── vxm_airways_best.pth # Trained model (best validation Dice)
    ├── results/                 # Figures and training history
    └── src/
        ├── 01_preprocess.py     # NIfTI repair, LPS reorientation, resampling, HU normalization, affine registration
        ├── 02_dataset.py        # PyTorch Dataset (cached in RAM, downsampled to 64^3)
        ├── model_vxm.py         # VoxelMorph (U-Net, scaling and squaring, spatial transformer) and losses
        ├── 03_train.py          # Training (MSE + smoothness + Dice), CPU or GPU
        ├── 04_inference.py      # Registers one pair at 128^3 and prints Dice, MSE, NCC and folding
        ├── 05_visualize.py      # Coronal CT comparison and airway MIP overlay for that pair
        └── 06_metrics_plots.py  # Evaluation of all validation pairs + training curves, boxplots, deformation grid
```

---

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy SimpleITK matplotlib tqdm
```

### Dataset
1. Download `TrainBatch1.rar` (ATM'22 training data) from Zenodo.
2. Extract it in the project root, so that `TrainBatch1/imagesTr` and `TrainBatch1/labelsTr` exist.
   - Linux: `sudo apt install unrar && unrar x TrainBatch1.rar`
   - macOS: `brew install unar && unar TrainBatch1.rar`

---

## 3. How to run

Run all commands from the project root, with the virtual environment activated.

**Step 1 — Preprocessing (≈ 4 min for 100 patients)**
```bash
python3 proyecto_atm/src/01_preprocess.py
```
Takes the first 100 scans (sorted by name), reorients them to LPS, resamples them to 2 × 2 × 2 mm, crops/pads them to 128 × 128 × 128, clips intensities to [-1000, 400] HU and scales them to [0, 1]. Every patient is then aligned to the reference patient `ATM_001` with an affine registration initialized at the center of mass of the body. Each patient runs in a separate process to limit RAM usage.

**Step 2 — Training**
```bash
python3 proyecto_atm/src/03_train.py        # CPU
python3 proyecto_atm/src/03_train.py gpu    # Apple GPU (MPS) or NVIDIA GPU (CUDA), if available
```
The last 5 preprocessed patients are kept for validation; the other 95 are used for training, with a new random (moving, fixed) pair at every step. Volumes are downsampled to 64³. Training runs for 200 epochs and saves the model with the best validation Dice to `proyecto_atm/models/vxm_airways_best.pth` and the curves to `proyecto_atm/results/training_history.json`.

**Step 3 — Evaluation and figures**
```bash
python3 proyecto_atm/src/06_metrics_plots.py   # all validation pairs + training curves, boxplots, deformation grid
python3 proyecto_atm/src/04_inference.py       # example pair ATM_097 -> ATM_098 (saves the warped CT and mask)
python3 proyecto_atm/src/05_visualize.py       # CT and airway figures for that pair
```
To register another pair, change the patient IDs in the last line of `04_inference.py` and `05_visualize.py`.

---

## 4. Results

Evaluation at full resolution (128³) on the 5 validation pairs (ATM_097 → ATM_098, ATM_098 → ATM_099, ATM_099 → ATM_100, ATM_100 → ATM_108, ATM_108 → ATM_097), model trained on 95 patients for 200 epochs:

| Metric (mean over 5 pairs) | Affine only | Affine + VoxelMorph |
|---|---|---|
| Airway Dice (higher is better) | 0.027 | **0.357** |
| CT intensity MSE (lower is better) | 0.109 | **0.037** |
| CT intensity NCC (higher is better) | 0.538 | **0.836** |
| Voxels with folding (Jacobian ≤ 0) | – | 0.33 % |

- The trachea and the main bronchi are well aligned after VoxelMorph (`results/comparacion_airways.png`).
- Small distal branches stay partly unmatched, because the airway branching is different in every person.
- The pair ATM_099 → ATM_100 is a failure case (Dice 0.04 after registration).

## 5. Limitations
- Training at 64³ (≈ 4 mm voxels) loses the thinnest bronchi.
- Only 5 validation pairs, also used to select the best epoch, so the numbers are an estimate.
- The MSE loss is sensitive to contrast differences between scans (e.g. intravenous contrast in only one patient).
