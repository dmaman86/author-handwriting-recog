from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.datasets.builders.author_dataset_builder import AuthorDataset, PatchDataset
from src.datasets.stores import HandwritingDatasetStore
from src.io.exceptions import DeserializationError
from src.io.file_system import FileSystem
from src.io.serializers import ZarrSerializer


def _make_author_dataset(label_id: int, n_train: int, n_val: int, n_test: int) -> AuthorDataset:
    def _patches(n: int) -> PatchDataset:
        return PatchDataset(
            images=np.full((n, 16, 32), fill_value=label_id + 1, dtype=np.uint8),
            labels=np.full((n,), fill_value=label_id, dtype=np.int32),
        )

    return AuthorDataset(
        train=_patches(n_train),
        val=_patches(n_val),
        test=_patches(n_test),
    )


def test_handwriting_dataset_store_v2_roundtrip(tmp_path: Path) -> None:
    fs = FileSystem()
    store = HandwritingDatasetStore(ZarrSerializer(fs))
    filename = "dataset_test.zarr"

    store.append_author(tmp_path, filename, _make_author_dataset(0, 10, 3, 4))
    store.append_author(tmp_path, filename, _make_author_dataset(1, 8, 2, 5))
    store.save_metadata(
        tmp_path,
        filename,
        {"author_names": ["author_0", "author_1"], "num_authors": 2},
    )

    loaded = store.load(tmp_path / filename)
    assert loaded.train_images.shape == (18, 16, 32)
    assert loaded.val_images.shape == (5, 16, 32)
    assert loaded.test_images.shape == (9, 16, 32)
    assert isinstance(loaded.train_labels, np.ndarray)
    assert isinstance(loaded.val_labels, np.ndarray)
    assert isinstance(loaded.test_labels, np.ndarray)
    assert loaded.metadata["schema_version"] == 2
    assert loaded.metadata["author_names"] == ["author_0", "author_1"]


def test_handwriting_dataset_store_rejects_mismatched_lengths(tmp_path: Path) -> None:
    fs = FileSystem()
    store = HandwritingDatasetStore(ZarrSerializer(fs))

    bad_dataset = AuthorDataset(
        train=PatchDataset(
            images=np.zeros((5, 16, 32), dtype=np.uint8),
            labels=np.zeros((4,), dtype=np.int32),
        ),
        val=PatchDataset(
            images=np.zeros((2, 16, 32), dtype=np.uint8),
            labels=np.zeros((2,), dtype=np.int32),
        ),
        test=PatchDataset(
            images=np.zeros((2, 16, 32), dtype=np.uint8),
            labels=np.zeros((2,), dtype=np.int32),
        ),
    )

    with pytest.raises(ValueError, match="Mismatch between train images and labels"):
        store.append_author(tmp_path, "bad.zarr", bad_dataset)


def test_handwriting_dataset_store_rejects_legacy_non_test_schema(tmp_path: Path) -> None:
    fs = FileSystem()
    serializer = ZarrSerializer(fs)
    store = HandwritingDatasetStore(serializer)

    # Write a legacy v1 store with non_test/test instead of train/val/test
    serializer.save(
        tmp_path,
        {
            "non_test": {
                "images": np.zeros((4, 16, 32), dtype=np.uint8),
                "labels": np.zeros((4,), dtype=np.int32),
            },
            "test": {
                "images": np.zeros((2, 16, 32), dtype=np.uint8),
                "labels": np.zeros((2,), dtype=np.int32),
            },
        },
        "legacy.zarr",
    )

    with pytest.raises(DeserializationError, match="legacy 'non_test'"):
        store.load(tmp_path / "legacy.zarr")
