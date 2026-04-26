import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1):

        super().__init__()

        self.smooth = smooth

    def forward(self, pred, target):

        pred = torch.sigmoid(pred)

        intersection = (pred * target).sum()

        dice = (2 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1 - dice


class BCEDiceLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()

    def forward(self, pred, target):

        bce_loss = self.bce(pred, target)

        dice_loss = self.dice(pred, target)

        return bce_loss + 2 * dice_loss