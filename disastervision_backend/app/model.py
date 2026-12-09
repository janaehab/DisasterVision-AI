"""Exact E04 model definition from the archived E11 evaluator."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

class MultiScaleSiameseResNet18(nn.Module):
    """Retain E03's deep features and add shallow, spatially aware differences."""
    stage_channels = (64, 128, 256, 512)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.fc = nn.Linear(2 * sum(self.stage_channels), 4)

    def fused_features(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError("Expected concatenated pre/post RGB crops: [B, 6, H, W]")
        pre, post = images[:, :3], images[:, 3:]
        # Same joint batch-normalization statistics as E03.
        e = self.encoder
        x = torch.cat((pre, post), dim=0)
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        shallow = []
        for stage in (e.layer1, e.layer2, e.layer3):
            x = stage(x)
            pre_map, post_map = x.chunk(2, dim=0)
            # Calculate absolute differences BEFORE pooling, so spatially
            # opposite changes cannot cancel in the global feature average.
            post_vec = e.avgpool(post_map).flatten(1)
            change_vec = e.avgpool((post_map - pre_map).abs()).flatten(1)
            shallow.extend((post_vec, change_vec))
        # Keep the exact E03 deep feature calculation, including pooling first.
        x = e.layer4(x)
        pre_vec, post_vec = e.avgpool(x).flatten(1).chunk(2, dim=0)
        deep = (post_vec, (post_vec - pre_vec).abs())
        return torch.cat((*deep, *shallow), dim=1)

    def forward(self, images):
        return self.fc(self.fused_features(images))
