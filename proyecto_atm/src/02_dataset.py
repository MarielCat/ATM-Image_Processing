import os
import glob
import random
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class AirwayRegistrationDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, split="train", val_count=5, target_shape=(64, 64, 64), seed=42):
        all_imgs = sorted(glob.glob(os.path.join(img_dir, "*.nii.gz")))
        if len(all_imgs) <= val_count:
            raise ValueError(f"More than {val_count} patients are required to split train/val.")

        if split == "train":
            self.img_paths = all_imgs[:-val_count]
        elif split == "val":
            self.img_paths = all_imgs[-val_count:]
        else:
            raise ValueError("split must be 'train' or 'val'")

        self.lbl_dir = lbl_dir
        self.split = split
        self.target_shape = target_shape

        if self.split == "val":
            rng = random.Random(seed)
            self.val_pairs = []
            for i in range(len(self.img_paths)):
                j = rng.choice([k for k in range(len(self.img_paths)) if k != i])
                self.val_pairs.append((i, j))

        # Load every patient only ONCE and keep it in RAM
        # Before, every training step re-read and re-resized two NIfTI files from disk
        self.cache = [self._load_volume(p) for p in self.img_paths]

    def __len__(self):
        return len(self.img_paths)

    def _load_volume(self, img_path):
        pid = os.path.basename(img_path)
        lbl_path = os.path.join(self.lbl_dir, pid)

        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype(np.float32)
        lbl_arr = sitk.GetArrayFromImage(sitk.ReadImage(lbl_path)).astype(np.float32)

        # Temporarily add Batch and Channel dimensions for interpolation: (1, 1, 128, 128, 128)
        img_t = torch.from_numpy(img_arr).unsqueeze(0).unsqueeze(0)
        lbl_t = torch.from_numpy(lbl_arr).unsqueeze(0).unsqueeze(0)

        if img_t.shape[2:] != self.target_shape:
            img_t = F.interpolate(img_t, size=self.target_shape, mode="trilinear", align_corners=False)
            lbl_t = F.interpolate(lbl_t, size=self.target_shape, mode="nearest")

        # Return (1, 64, 64, 64)
        return img_t.squeeze(0), lbl_t.squeeze(0)

    def __getitem__(self, idx):
        if self.split == "train":
            idx_a = idx
            idx_b = random.choice([i for i in range(len(self.img_paths)) if i != idx_a])
        else:
            idx_a, idx_b = self.val_pairs[idx]

        mov_img, mov_lbl = self.cache[idx_a]
        fix_img, fix_lbl = self.cache[idx_b]

        return mov_img, mov_lbl, fix_img, fix_lbl
