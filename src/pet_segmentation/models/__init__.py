from torchvision.models import ResNet18_Weights

from .resnet_unet import ResNet18UNet
from .unet import UNet

MODEL_NAMES = ("scratch", "resnet18")


def create_model(name, pretrained=False):
    if name == "scratch":
        return UNet(num_classes=3)
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        return ResNet18UNet(num_classes=3, weights=weights)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}.")


__all__ = ["UNet", "ResNet18UNet", "create_model"]
