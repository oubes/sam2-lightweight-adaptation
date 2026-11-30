import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class ISICDataset(Dataset):
    def __init__(self, root, split="train", image_size=1024, subset=None, seed=42):
        self.img_dir    = os.path.join(root, split, "images")
        self.mask_dir   = os.path.join(root, split, "masks")
        self.image_size = image_size

        names = sorted(f for f in os.listdir(self.img_dir) if f.endswith(".jpg"))
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        stem = os.path.splitext(name)[0]

        img  = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, f"{stem}_segmentation.png")).convert("L")

        img  = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        img  = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy((np.array(mask) > 127).astype(np.float32))[None]

        return img, mask, name

train_ds = ISICDataset("data/", split="train", subset=10)
val_ds   = ISICDataset("data/", split="val")
train_dl = DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2)
