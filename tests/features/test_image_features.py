import numpy as np
import pytest
from PIL import Image

from leakaudit.features.image_features import PIXEL_FEATURE_COLUMNS, extract_pixel_features


def test_extract_pixel_features_on_a_solid_color_image(tmp_path):
    path = tmp_path / "solid.jpg"
    Image.new("L", (16, 16), color=128).save(path, quality=100)

    features = extract_pixel_features(path)

    assert features["pixel_mean"] == pytest.approx(128, abs=1)
    assert features["pixel_std"] == pytest.approx(0, abs=1)
    assert features["pixel_p25"] == pytest.approx(128, abs=1)
    assert features["pixel_p50"] == pytest.approx(128, abs=1)
    assert features["pixel_p75"] == pytest.approx(128, abs=1)


def test_extract_pixel_features_on_a_known_two_tone_image(tmp_path):
    # Half the pixels at 0, half at 255 -- mean and std are exactly computable
    # for the uncompressed array; JPEG is lossy, so allow a small tolerance.
    arr = np.zeros((10, 10), dtype=np.uint8)
    arr[:5, :] = 255
    path = tmp_path / "two_tone.jpg"
    Image.fromarray(arr).save(path, quality=100)

    features = extract_pixel_features(path)

    assert features["pixel_mean"] == pytest.approx(127.5, abs=5)
    assert features["pixel_p25"] < features["pixel_p75"]


def test_all_declared_columns_are_present(tmp_path):
    path = tmp_path / "img.jpg"
    Image.new("L", (8, 8), color=64).save(path)

    features = extract_pixel_features(path)

    assert set(features.keys()) == set(PIXEL_FEATURE_COLUMNS)
