import torch.nn as nn
import torch.nn.functional as F
from models.encoder import Encoder
from models.attention import SpatialAttention

class StitchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.attention = SpatialAttention()
        self.decoder = nn.Conv2d(128, 3, kernel_size=1)

    def forward(self, img1, img2):
        f1 = self.encoder(img1)
        f2 = self.encoder(img2)

        fused = self.attention(f1 + f2)
        out = self.decoder(fused)

        # 🔥 UPSAMPLE back to input size
        out = F.interpolate(out, size=(256, 256), mode="bilinear", align_corners=False)

        return out
