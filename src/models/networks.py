"""MONAI 3D U-Net and 3D DenseNet-121 model builders."""

import torch.nn as nn
from monai.networks.nets import DenseNet121, UNet


def build_segmentation_model() -> nn.Module:
    """Build a 3D U-Net for binary lung nodule segmentation."""
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    )


def build_classification_model() -> nn.Module:
    """Build a 3D DenseNet-121 for benign vs. malignant classification."""
    return DenseNet121(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
    )
