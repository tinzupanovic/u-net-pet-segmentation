import random

import numpy as np
import torch


def select_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available on this machine.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available on this machine.")
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model, name, lr=1e-3, encoder_lr=1e-4, weight_decay=0.01):
    if name == "scratch":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    prefixes = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")
    encoder, decoder = [], []
    for key, parameter in model.named_parameters():
        (encoder if key.startswith(prefixes) else decoder).append(parameter)
    return torch.optim.AdamW([
        {"params": encoder, "lr": encoder_lr},
        {"params": decoder, "lr": lr},
    ], weight_decay=weight_decay)
