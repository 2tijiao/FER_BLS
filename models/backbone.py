import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


def _strip_module_prefix(state_dict):
    """Handle checkpoints saved from DataParallel (keys start with 'module.')."""
    if not isinstance(state_dict, dict):
        return state_dict
    # common: {'state_dict': {...}}
    if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
        state_dict = state_dict['state_dict']
    # if keys already clean, return as-is
    keys = list(state_dict.keys())
    if keys and all(not k.startswith('module.') for k in keys):
        return state_dict
    return {k.replace('module.', '', 1): v for k, v in state_dict.items()}


class ResNet_18(nn.Module):
    """ResNet-18 backbone + linear classifier.

    Torch/Torchvision compatibility notes (torch==1.8.1 + cu11, torchvision==0.9.x):
    - Use `pretrained=` API (valid in torchvision 0.9.x)
    - Load checkpoints with `map_location` to avoid CUDA device id issues
    - Strip 'module.' prefixes if checkpoint was saved with DataParallel
    """

    def __init__(self, num_classes=7, pretrained=False, ckpt_path='./models/resnet18_msceleb.pth'):
        super().__init__()

        # torchvision 0.9.x supports `pretrained=`
        resnet18 = torchvision.models.resnet18(pretrained=bool(pretrained))

        # Optional: load external pretrained weights (e.g., msceleb)
        if ckpt_path is not None and os.path.exists(ckpt_path):
            # map_location='cpu' keeps it safe across machines; you can .cuda() the model later
            ckpt = torch.load(ckpt_path, map_location='cpu')
            sd = _strip_module_prefix(ckpt)
            # strict=False makes it robust if classifier head differs
            missing, unexpected = resnet18.load_state_dict(sd, strict=False)
            # If you want strict loading, set strict=True and ensure keys match exactly.
            # We keep it non-strict for better portability across checkpoints.

        self.base = nn.Sequential(*list(resnet18.children())[:-2])

        self.output = nn.Sequential(nn.Dropout(0.5), Flatten())
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image):
        feature_map = self.base(image)
        # global average pooling
        feature_map = F.avg_pool2d(feature_map, feature_map.size()[2:])
        feature = self.output(feature_map)          # (B, 512)
        feature = F.normalize(feature, dim=1)
        out = self.classifier(feature)
        return out, feature
