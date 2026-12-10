from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from ...io.exceptions import DeserializationError
from ...io.serializers import ZarrSerializer

if TYPE_CHECKING:
    from ..builders.author_dataset_builder import AuthorDataset


@dataclass(frozen=True)
class RawHandwritingDataset:
    train_images: zarr.Array
    train_labels: np.ndarray
    val_images: zarr.Array
    val_labels: np.ndarray
    test_images: zarr.Array
    test_labels: np.ndarray
    metadata: dict[str, Any]


class HandwritingDatasetStore:
    """
    Single source of truth for the spatially partitioned handwriting dataset
    schema on disk (schema_version=2: train / val / test).
    """

    SCHEMA_VERSION = 2
    REQUIRED_SPLITS = ("train", "val", "test")
    REQUIRED_ARRAYS = ("images", "labels")

    def __init__(self, serializer: ZarrSerializer) -> None:
        self.serializer = serializer

    def append_author(
        self,
        directory: str | Path,
        filename: str,
        author_dataset: AuthorDataset,
    ) -> None:
        splits = {
            "train": author_dataset.train,
            "val": author_dataset.val,
            "test": author_dataset.test,
        }

        for split_name, split_data in splits.items():
            if len(split_data.images) != len(split_data.labels):
                raise ValueError(
                    f"Mismatch between {split_name} images and labels length: "
                    f"{len(split_data.images)} != {len(split_data.labels)}"
                )

        payload = {
            split_name: {
                "images": split_data.images,
                "labels": split_data.labels,
            }
            for split_name, split_data in splits.items()
        }
        self.serializer.append(directory=directory, data=payload, filename=filename)

    def save_metadata(
        self,
        directory: str | Path,
        filename: str,
        metadata: dict[str, Any],
    ) -> None:
        attrs = {"schema_version": self.SCHEMA_VERSION, **metadata}
        self.serializer.append(
            directory=directory,
            data={"attrs": attrs},
            filename=filename,
        )

    def load(self, dataset_path: str | Path) -> RawHandwritingDataset:
        root = self.serializer.load(dataset_path)

        for split in self.REQUIRED_SPLITS:
            if split not in root:
                hint = (
                    " (detected legacy 'non_test' split; regenerate dataset with "
                    "schema_version=2)"
                    if "non_test" in root
                    else ""
                )
                raise DeserializationError(
                    f"Missing required dataset split '{split}' in {dataset_path}{hint}."
                )
            group = root[split]
            for array_name in self.REQUIRED_ARRAYS:
                if array_name not in group:
                    raise DeserializationError(
                        f"Missing required array '{split}/{array_name}' in {dataset_path}."
                    )

        return RawHandwritingDataset(
            train_images=root["train"]["images"],
            train_labels=root["train"]["labels"][:],
            val_images=root["val"]["images"],
            val_labels=root["val"]["labels"][:],
            test_images=root["test"]["images"],
            test_labels=root["test"]["labels"][:],
            metadata=dict(root.attrs),
        )
