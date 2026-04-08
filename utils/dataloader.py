'''import os
import cv2
import torch
from torch.utils.data import Dataset

class DroneStitchDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.samples = os.listdir(root)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder = os.path.join(self.root, self.samples[idx])

        img1_path = os.path.join(folder, "img1.jpg")
        img2_path = os.path.join(folder, "img2.jpg")

        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)

        if img1 is None or img2 is None:
            raise ValueError(f"Images not found in {folder}")

        img1 = cv2.resize(img1, (256, 256))
        img2 = cv2.resize(img2, (256, 256))

        img1 = torch.tensor(img1).permute(2, 0, 1).float() / 255.0
        img2 = torch.tensor(img2).permute(2, 0, 1).float() / 255.0

        return img1, img2
'''
import os
import cv2
import torch
from torch.utils.data import Dataset

class DroneStitchDataset(Dataset):
    def __init__(self, root):
        self.input1_dir = os.path.join(root, "input1")
        self.input2_dir = os.path.join(root, "input2")
        self.samples = sorted(os.listdir(self.input1_dir))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname = self.samples[idx]

        img1_path = os.path.join(self.input1_dir, fname)
        img2_path = os.path.join(self.input2_dir, fname)

        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)

        if img1 is None or img2 is None:
            raise ValueError(f"Images not found: {img1_path} / {img2_path}")

        img1 = cv2.resize(img1, (256, 256))
        img2 = cv2.resize(img2, (256, 256))

        img1 = torch.tensor(img1).permute(2, 0, 1).float() / 255.0
        img2 = torch.tensor(img2).permute(2, 0, 1).float() / 255.0

        return img1, img2