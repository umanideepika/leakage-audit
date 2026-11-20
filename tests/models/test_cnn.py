import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from leakaudit.models.cnn import CNNClassifier  # noqa: E402


def _toy(n=48, size=32, seed=0):
    """Two visually distinct classes: bright square top-left vs bottom-right."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 40, size=(n, size, size)).astype(np.uint8)
    y = np.array(["A", "B"] * (n // 2))
    for i, label in enumerate(y):
        if label == "A":
            x[i, :12, :12] = 220
        else:
            x[i, -12:, -12:] = 220
    return x, y


def test_cnn_learns_a_trivially_separable_task_on_cpu():
    x, y = _toy()
    model = CNNClassifier(seed=0, epochs=6, batch_size=16, lr=1e-3, pretrained=False, device="cpu").fit(x, y)
    assert list(model.classes_) == ["A", "B"]
    proba = model.predict_proba(x)
    assert proba.shape == (48, 2) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert (model.predict(x) == y).mean() > 0.9
    assert model.train_losses_[-1] < model.train_losses_[0]


def test_cnn_is_seed_deterministic_on_cpu():
    x, y = _toy()
    kw = dict(epochs=1, batch_size=16, pretrained=False, device="cpu")
    a = CNNClassifier(seed=3, **kw).fit(x, y).predict_proba(x[:5])
    b = CNNClassifier(seed=3, **kw).fit(x, y).predict_proba(x[:5])
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_cnn_input_validation():
    x, y = _toy()
    with pytest.raises(ValueError, match="uint8"):
        CNNClassifier(seed=0, epochs=1, pretrained=False, device="cpu").fit(x.astype(np.float32), y)
    with pytest.raises(ValueError, match="two classes"):
        CNNClassifier(seed=0, epochs=1, pretrained=False, device="cpu").fit(x, np.array(["A"] * len(x)))
    with pytest.raises(RuntimeError, match="before fit"):
        CNNClassifier(seed=0).predict_proba(x)


def test_cnn_efficientnet_b0_trains_and_predicts_on_cpu():
    x, y = _toy(n=16)
    model = CNNClassifier(seed=0, epochs=1, batch_size=8, pretrained=False, device="cpu", arch="efficientnet_b0").fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (16, 2) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)


def test_cnn_rejects_unknown_arch():
    x, y = _toy(n=16)
    with pytest.raises(ValueError, match="unknown arch"):
        CNNClassifier(seed=0, epochs=1, pretrained=False, device="cpu", arch="vgg").fit(x, y)


def test_strong_recipe_early_stops_and_restores_best_epoch():
    x, y = _toy()
    vx, vy = _toy(n=16, seed=1)
    model = CNNClassifier(seed=0, epochs=12, batch_size=16, lr=1e-3, pretrained=False, device="cpu",
                          augment=True, label_smoothing=0.1, schedule="cosine", patience=2).fit(x, y, vx, vy)
    assert len(model.val_accs_) <= 12
    assert model.best_epoch_ == int(np.argmax(model.val_accs_))
    # the restored weights are the best epoch's: its validation accuracy is reproduced
    assert (model.predict(vx) == vy).mean() == pytest.approx(max(model.val_accs_))


def test_patience_without_validation_data_is_rejected():
    x, y = _toy()
    with pytest.raises(ValueError, match="needs val_images"):
        CNNClassifier(seed=0, epochs=1, pretrained=False, device="cpu", patience=2).fit(x, y)


def test_augmentation_keeps_shape_and_changes_pixels():
    x, _ = _toy(n=4)
    from leakaudit.models.cnn import _to_tensor
    model = CNNClassifier(seed=0, pretrained=False, device="cpu")
    xb = _to_tensor(x, torch.device("cpu"))
    out = model._augment(xb, torch.Generator().manual_seed(0))
    assert out.shape == xb.shape and not torch.allclose(out, xb)
