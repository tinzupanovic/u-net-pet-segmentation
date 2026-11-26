import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .blocks import DoubleConv


class ResNet18UNet(nn.Module):
    def __init__(self, num_classes=3, weights=None):
        super().__init__()
        encoder = resnet18(weights=weights)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        self.up4 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec4 = DoubleConv(128, 64)
        self.up5 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec5 = DoubleConv(32, 32)
        self.final_conv = nn.Conv2d(32, num_classes, 1)

        preprocessing = ResNet18_Weights.DEFAULT.transforms()
        self.register_buffer("input_mean", torch.tensor(preprocessing.mean).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(preprocessing.std).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.input_mean) / self.input_std
        e0 = self.stem(x)
        e1 = self.layer1(self.pool(e0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)
        d1 = self.up1(e4)
        d1 = torch.cat([d1, e3], dim=1)
        d1 = self.dec1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e1], dim=1)
        d3 = self.dec3(d3)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, e0], dim=1)
        d4 = self.dec4(d4)

        d5 = self.up5(d4)
        d5 = self.dec5(d5)
        return self.final_conv(d5)
