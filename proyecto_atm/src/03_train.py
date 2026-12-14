import os
import sys
import json
import importlib

# Mac GPU (MPS): if an operation is not supported on the GPU, run it on the CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

sys.path.append(os.path.dirname(__file__))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_vxm import VxmDense3D, mse_loss, dice_loss, grad_loss

dataset_mod = importlib.import_module("02_dataset")
AirwayRegistrationDataset = dataset_mod.AirwayRegistrationDataset

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
IMG_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/images")
LBL_DIR = os.path.join(BASE_DIR, "proyecto_atm/data_processed/labels")
MODEL_DIR = os.path.join(BASE_DIR, "proyecto_atm/models")
RESULTS_DIR = os.path.join(BASE_DIR, "proyecto_atm/results")

INSHAPE = (64, 64, 64)
EPOCHS = 100
BATCH_SIZE = 1
LR = 3e-4

WEIGHT_SIM = 1.0
WEIGHT_GRAD = 0.05
WEIGHT_DICE = 0.5


def compute_dice_score(y_true, y_pred):
    y_pred_bin = (y_pred > 0.5).float()
    intersection = torch.sum(y_true * y_pred_bin)
    return (2.0 * intersection + 1e-5) / (torch.sum(y_true) + torch.sum(y_pred_bin) + 1e-5)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    # Device: "cpu" (default) or "gpu" -> Apple GPU (mps) on a Mac, NVIDIA GPU (cuda) elsewhere.
    # Usage:  python3 proyecto_atm/src/03_train.py gpu
    want_gpu = len(sys.argv) > 1 and sys.argv[1].lower() == "gpu"
    if want_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    elif want_gpu and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        if want_gpu:
            print("No GPU found: training on CPU.")
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    print(f"Training VoxelMorph locally on {device.type.upper()} ({torch.get_num_threads()} CPU threads)...")

    train_ds = AirwayRegistrationDataset(IMG_DIR, LBL_DIR, split="train", val_count=5, target_shape=INSHAPE)
    val_ds = AirwayRegistrationDataset(IMG_DIR, LBL_DIR, split="val", val_count=5, target_shape=INSHAPE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = VxmDense3D(inshape=INSHAPE, int_steps=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_dice = 0.0
    history = {"train_loss": [], "val_dice_before": [], "val_dice_after": []}
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
        for mov_img, mov_lbl, fix_img, fix_lbl in pbar:
            mov_img, mov_lbl, fix_img, fix_lbl = [t.to(device) for t in (mov_img, mov_lbl, fix_img, fix_lbl)]
            optimizer.zero_grad()

            moved_img, flow = model(mov_img, fix_img)
            moved_lbl = model.transformer(mov_lbl, flow, mode="bilinear")

            l_sim = mse_loss(fix_img, moved_img)
            l_grad = grad_loss(flow)
            l_dice = dice_loss(fix_lbl, moved_lbl)

            loss = (WEIGHT_SIM * l_sim) + (WEIGHT_GRAD * l_grad) + (WEIGHT_DICE * l_dice)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= len(train_loader)

        model.eval()
        val_dice_before = 0.0
        val_dice_after = 0.0

        with torch.no_grad():
            for mov_img, mov_lbl, fix_img, fix_lbl in val_loader:
                mov_img, mov_lbl, fix_img, fix_lbl = [t.to(device) for t in (mov_img, mov_lbl, fix_img, fix_lbl)]
                moved_img, flow = model(mov_img, fix_img)
                moved_lbl = model.transformer(mov_lbl, flow, mode="bilinear")

                val_dice_before += compute_dice_score(fix_lbl, mov_lbl).item()
                val_dice_after += compute_dice_score(fix_lbl, moved_lbl).item()

        val_dice_before /= len(val_loader)
        val_dice_after /= len(val_loader)

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | Loss: {train_loss:.4f} | "
            f"Airway Dice (Before -> After): {val_dice_before:.4f} -> {val_dice_after:.4f}"
        )

        # Save the curves after every epoch (used by 06_metrics_plots.py)
        history["train_loss"].append(train_loss)
        history["val_dice_before"].append(val_dice_before)
        history["val_dice_after"].append(val_dice_after)
        with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
            json.dump(history, f, indent=1)

        if val_dice_after > best_val_dice:
            best_val_dice = val_dice_after
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(MODEL_DIR, "vxm_airways_best.pth"))

    print(f"Training completed. Best validation Dice: {best_val_dice:.4f}")


if __name__ == "__main__":
    main()