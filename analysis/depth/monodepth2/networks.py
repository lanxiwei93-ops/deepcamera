"""Monodepth2 encoder/decoder modules adapted for runtime inference.

Adapted from Niantic Monodepth2 reference implementation.
Monodepth2 license is non-commercial use only.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import torchvision.models as models

from analysis.depth.monodepth2.base_layers import Conv3x3, ConvBlock, upsample


class _ResNetMultiImageInput(models.ResNet):
    """ResNet variant supporting stacked multi-frame inputs."""

    def __init__(self, block, layers, num_input_images: int = 1) -> None:
        super().__init__(block, layers)
        self.inplanes = 64
        self.conv1 = nn.Conv2d(
            int(num_input_images) * 3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)


def _resnet_multiimage_input(num_layers: int, pretrained: bool, num_input_images: int) -> nn.Module:
    if num_layers not in (18, 50):
        raise ValueError("Only ResNet-18/50 are supported for multi-image input")
    blocks = {18: [2, 2, 2, 2], 50: [3, 4, 6, 3]}[num_layers]
    block_type = {18: models.resnet.BasicBlock, 50: models.resnet.Bottleneck}[num_layers]
    model = _ResNetMultiImageInput(block_type, blocks, num_input_images=num_input_images)
    if not pretrained:
        return model
    key = f"resnet{num_layers}"
    weights = model_zoo.load_url(models.resnet.model_urls[key])  # type: ignore[attr-defined]
    weights["conv1.weight"] = torch.cat([weights["conv1.weight"]] * num_input_images, 1) / num_input_images
    model.load_state_dict(weights)
    return model


def _build_resnet(factory, pretrained: bool) -> nn.Module:
    """Compatibility wrapper across torchvision versions."""
    try:
        return factory(weights=None if not pretrained else "DEFAULT")
    except TypeError:
        return factory(pretrained=pretrained)


class ResnetEncoder(nn.Module):
    """Monodepth2 ResNet encoder."""

    def __init__(self, num_layers: int, pretrained: bool, num_input_images: int = 1) -> None:
        super().__init__()
        self.num_ch_enc = np.array([64, 64, 128, 256, 512])
        factories = {
            18: models.resnet18,
            34: models.resnet34,
            50: models.resnet50,
            101: models.resnet101,
            152: models.resnet152,
        }
        if num_layers not in factories:
            raise ValueError(f"Unsupported ResNet depth: {num_layers}")
        if num_input_images > 1:
            self.encoder = _resnet_multiimage_input(num_layers, pretrained, num_input_images)
        else:
            self.encoder = _build_resnet(factories[num_layers], pretrained)
        if num_layers > 34:
            self.num_ch_enc[1:] *= 4

    def forward(self, input_image: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        x = (input_image - 0.45) / 0.225
        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        features.append(self.encoder.relu(x))
        features.append(self.encoder.layer1(self.encoder.maxpool(features[-1])))
        features.append(self.encoder.layer2(features[-1]))
        features.append(self.encoder.layer3(features[-1]))
        features.append(self.encoder.layer4(features[-1]))
        return features


class DepthDecoder(nn.Module):
    """Monodepth2 depth decoder."""

    def __init__(
        self,
        num_ch_enc: np.ndarray,
        scales=range(4),
        num_output_channels: int = 1,
        use_skips: bool = True,
    ) -> None:
        super().__init__()
        self.num_output_channels = int(num_output_channels)
        self.use_skips = bool(use_skips)
        self.scales = list(scales)
        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])
        self.convs: OrderedDict[tuple[object, ...], nn.Module] = OrderedDict()
        for i in range(4, -1, -1):
            in_ch0 = int(self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1])
            out_ch0 = int(self.num_ch_dec[i])
            self.convs[("upconv", i, 0)] = ConvBlock(in_ch0, out_ch0)
            in_ch1 = out_ch0 + (int(self.num_ch_enc[i - 1]) if self.use_skips and i > 0 else 0)
            out_ch1 = int(self.num_ch_dec[i])
            self.convs[("upconv", i, 1)] = ConvBlock(in_ch1, out_ch1)
        for s in self.scales:
            self.convs[("dispconv", int(s))] = Conv3x3(int(self.num_ch_dec[int(s)]), self.num_output_channels)
        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features: list[torch.Tensor]) -> dict[tuple[str, int], torch.Tensor]:
        outputs: dict[tuple[str, int], torch.Tensor] = {}
        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            merged = [upsample(x)]
            if self.use_skips and i > 0:
                merged.append(input_features[i - 1])
            x = self.convs[("upconv", i, 1)](torch.cat(merged, 1))
            if i in self.scales:
                outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))
        return outputs
