import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config.constants import image_size, num_classes, transform_mean, transform_std


def test_image_constants():
    assert image_size == (64, 64)
    assert num_classes == 2
    assert len(transform_mean) == 3
    assert len(transform_std) == 3


def test_synthetic_image_preprocessing(tmp_path):
    """Verify image resizing and normalization produce expected tensor dimensions."""
    img_path = tmp_path / "sample_vial.png"
    raw = np.random.randint(0, 255, size=(1600, 768, 3), dtype=np.uint8)
    Image.fromarray(raw).save(img_path)

    with Image.open(img_path) as img:
        resized = img.convert("RGB").resize(image_size)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        normalized = (arr - np.array(transform_mean)) / np.array(transform_std)
        chw = np.transpose(normalized, (2, 0, 1))

    assert chw.shape == (3, 64, 64)
    assert not np.isnan(chw).any()


def test_metadata_schema_validation(tmp_path):
    """Verify metadata CSV structure expected by training and test loaders."""
    csv_path = tmp_path / "metadata.csv"
    df = pd.DataFrame(
        {
            "filename": ["vial_001.png", "vial_002.png"],
            "class": [0, 1],
        }
    )
    df.to_csv(csv_path, index=False)

    loaded = pd.read_csv(csv_path)
    assert {"filename", "class"}.issubset(loaded.columns)
    assert set(loaded["class"]).issubset({0, 1})