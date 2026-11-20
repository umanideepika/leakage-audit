"""CNN probe model (ResNet-18 or EfficientNet-B0 via torchvision) with the same interface as the
scikit-learn wrappers in `classifier.py`: `fit(X, y)`, `predict(X)`,
`predict_proba(X)` with columns aligned to `classes_`.

Why a CNN at all: the papers reporting 95-99% accuracy on the Kaggle
Alzheimer's benchmark use CNNs, and leakage helps a model that can memorise
a subject's slices far more than a low-capacity model on subject-level
features (experiment 002 on the full OASIS-1 cohort found no detectable
inflation for logistic regression). A leakage audit of that literature needs
the same model class. A second architecture (`arch="efficientnet_b0"`)
checks that the result does not hinge on ResNet-18.

Inputs are uint8 grayscale arrays of shape (N, H, W). They are scaled to
[0, 1], replicated to 3 channels and ImageNet-normalised (the pretrained
weights expect that). No data augmentation is applied: the two experimental
arms must differ only in the split.

Determinism: torch, numpy and the data-loader order are seeded from `seed`.
GPU kernels (MPS/CUDA) are not bit-for-bit deterministic, so repeated runs
can differ in the last digits. This is reported, not hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
ARCHITECTURES = ("resnet18", "efficientnet_b0")


def _device(preference: str):
    import torch

    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_tensor(images: np.ndarray, device):
    import torch

    if images.ndim != 3 or images.dtype != np.uint8:
        raise ValueError(f"expected uint8 array of shape (N, H, W), got {images.dtype} {images.shape}")
    x = torch.from_numpy(images).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device)


@dataclass
class CNNClassifier:
    seed: int
    epochs: int = 8
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    pretrained: bool = True  # ImageNet weights (downloaded once by torchvision and cached)
    arch: str = "resnet18"  # one of ARCHITECTURES
    device: str = "auto"
    classes_: np.ndarray = field(default=None, init=False)
    train_losses_: list = field(default_factory=list, init=False)
    _model: object = field(default=None, init=False, repr=False)
    _device: object = field(default=None, init=False, repr=False)

    def _build(self, n_classes: int):
        import torch
        from torchvision import models

        torch.manual_seed(self.seed)
        if self.arch == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if self.pretrained else None)
            model.fc = torch.nn.Linear(model.fc.in_features, n_classes)
        elif self.arch == "efficientnet_b0":
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if self.pretrained else None)
            model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, n_classes)
        else:
            raise ValueError(f"unknown arch {self.arch!r}; expected one of {ARCHITECTURES}")
        return model

    def fit(self, images: np.ndarray, labels: np.ndarray) -> "CNNClassifier":
        import torch

        labels = np.asarray(labels)
        self.classes_ = np.unique(labels)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes to fit")
        y = torch.from_numpy(np.searchsorted(self.classes_, labels)).long()

        self._device = _device(self.device)
        self._model = self._build(len(self.classes_)).to(self._device)
        optimiser = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.CrossEntropyLoss()
        rng = np.random.default_rng(self.seed)

        self.train_losses_ = []
        self._model.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(labels))
            total, count = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = _to_tensor(images[idx], self._device)
                yb = y[idx].to(self._device)
                optimiser.zero_grad()
                loss = loss_fn(self._model(xb), yb)
                loss.backward()
                optimiser.step()
                total += float(loss.detach()) * len(idx)
                count += len(idx)
            self.train_losses_.append(total / count)
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("CNNClassifier.predict_proba() called before fit()")
        self._model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(images), 256):
                logits = self._model(_to_tensor(images[start : start + 256], self._device))
                out.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)))

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(images).argmax(axis=1)]
