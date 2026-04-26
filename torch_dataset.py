import torch
from torch.utils.data import Dataset
import os
import cv2
import numpy as np
import random

from preprocess import preprocess_image, imagenet_normalize, IMG_SIZE


class SegmentationTorchDataset(Dataset):

    def __init__(self, image_dir, mask_dir, augment=True):

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment

        images = sorted(os.listdir(image_dir))
        masks = set(os.listdir(mask_dir))

        self.images = [
            img for img in images
            if img.replace(".jpg", ".png") in masks
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_name = self.images[idx]

        image_path = os.path.join(self.image_dir, img_name)

        mask_path = os.path.join(
            self.mask_dir,
            img_name.replace(".jpg", ".png")
        )

        # RGB float image in [0,1]
        image = preprocess_image(image_path)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))

        mask = (mask > 127).astype(np.float32)

        # -------- AUGMENTATION --------

        if self.augment:

            # Geometric transforms
            if random.random() > 0.5:
                image = np.fliplr(image)
                mask = np.fliplr(mask)

            if random.random() > 0.5:
                image = np.flipud(image)
                mask = np.flipud(mask)

            if random.random() > 0.5:
                image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)

            # Photometric augmentation: random brightness / contrast jitter (in [0,1] space)
            if random.random() > 0.5:
                alpha = 1.0 + random.uniform(-0.2, 0.2)  # contrast
                beta = random.uniform(-0.1, 0.1)         # brightness
                image = image * alpha + beta
                image = np.clip(image, 0.0, 1.0)

        # DeepLabV3 (pretrained ResNet) expects ImageNet-normalized inputs
        image = imagenet_normalize(image)

        image = torch.tensor(image.copy()).permute(2,0,1).float()
        mask = torch.tensor(mask.copy()).unsqueeze(0).float()

        return image, mask