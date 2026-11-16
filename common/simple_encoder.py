"""A deliberately small convolutional encoder (in place of ResNet-18) to test whether the quantum embedding
matters more when the classical encoder is weak.

3 x [Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2] with 16, 32, 64 channels, then global average pooling:
32x32x3 image -> 64-dim feature (about 23.6k parameters, vs 11.2M for ResNet-18). The d-dim output layer
(Linear 64 -> d) is added by each model, as for ResNet-18 (Linear 512 -> d)."""
import torch.nn as nn

SIMPLE_CNN_OUT = 64


def simple_cnn_features():
    layers, c_in = [], 3
    for c_out in (16, 32, SIMPLE_CNN_OUT):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
