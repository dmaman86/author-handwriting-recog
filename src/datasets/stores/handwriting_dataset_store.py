from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import zarr

from ...io.exceptions import DeserializationError
from ...io.serializers import ZarrSerializer

if TYPE_CHECKING:
    from ..builders.author_dataset_builder import AuthorDataset

@dataclass(frozen=True)
class RawHandwritingDataset:
    test_images: zarr.Array
    test_labels: np.ndarray
    non_test_images: zarr.Array
    non_test_labels: np.ndarray
    metadata: dict[str, Any]


class HandwritingDatasetStore:
        """Single source of truth for the handwriting dataset schema on disk."""

        REQUIRED_SPLITS = ("test", "non_test")
        REQUIRED_ARRAYS = ("images", "labels")

        def __init__(self, serializer: ZarrSerializer) -> None:
            self.serializer = serializer

        def append_author(
            self,
            directory: str | Path,
            filename: str,
            author_dataset: AuthorDataset,
        ) -> None:
            if len(author_dataset.test.images) != len(author_dataset.test.labels):
                raise ValueError(
                    "Mismatch between test images and labels length: "
                    f"{len(author_dataset.test.images)} != {len(author_dataset.test.labels)}"
                )
            if len(author_dataset.non_test.images) != len(author_dataset.non_test.labels):
                raise ValueError(
                    "Mismatch between non_test images and labels length: "
                    f"{len(author_dataset.non_test.images)} != {len(author_dataset.non_test.labels)}"
                )

            payload = {
                "test": {
                    "images": author_dataset.test.images,
                    "labels": author_dataset.test.labels,
                },
                "non_test": {
                    "images": author_dataset.non_test.images,
                    "labels": author_dataset.non_test.labels,
                },
            }
            self.serializer.append(directory=directory, data=payload, filename=filename)

        def save_metadata(
            self,
            directory: str | Path,
            filename: str,
            metadata: dict[str, Any],
        ) -> None:
            self.serializer.append(
                directory=directory,
                data={"attrs": metadata},
                filename=filename,
            )

        def load(self, dataset_path: str | Path) -> RawHandwritingDataset:
            root = self.serializer.load(dataset_path)

            for split in self.REQUIRED_SPLITS:
                if split not in root:
                    raise DeserializationError(
                        f"Missing required dataset split '{split}' in {dataset_path}."
                    )
                group = root[split]
                for array_name in self.REQUIRED_ARRAYS:
                    if array_name not in group:
                        raise DeserializationError(
                            f"Missing required array '{split}/{array_name}' in {dataset_path}."
                        )

            return RawHandwritingDataset(
                test_images=root["test"]["images"],
                test_labels=root["test"]["labels"][:],
                non_test_images=root["non_test"]["images"],
                non_test_labels=root["non_test"]["labels"][:],
                metadata=dict(root.attrs),
            )