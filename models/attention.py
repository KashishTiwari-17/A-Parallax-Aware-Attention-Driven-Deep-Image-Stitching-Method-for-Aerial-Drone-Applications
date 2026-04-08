import torch
import torch.nn as nn

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        # Channel-wise average and max
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate and apply convolution
        concat = torch.cat([avg_map, max_map], dim=1)
        attention = torch.sigmoid(self.conv(concat))

        return x * attention
