from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...io import LoggerFactory
from ..stores import HandwritingDatasetStore
from .zarr_loader import ZarrLoader


@dataclass
class DatasetSplit:
    labels: np.ndarray
    indices: np.ndarray
    loader: ZarrLoader
    author_ids: np.ndarray
    author_names: list[str]


class SelectiveDataLoader:
    """
    Loads pre-partitioned spatially disjoint train, val, and test splits for a
    selected subset of authors without random patch-level splitting.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        dataset_store: HandwritingDatasetStore,
        logger: LoggerFactory,
        seed: int | None = None,
    ) -> None:
        raw_dataset = dataset_store.load(dataset_path)

        self.images_train = raw_dataset.train_images
        self.labels_train = raw_dataset.train_labels

        self.images_val = raw_dataset.val_images
        self.labels_val = raw_dataset.val_labels

        self.images_test = raw_dataset.test_images
        self.labels_test = raw_dataset.test_labels

        self.metadata = raw_dataset.metadata
        self.author_names = self.metadata["author_names"]

        self.seed = seed
        self.authors = np.unique(self.labels_train)
        self.logger = logger

    def _select_author_indices(
        self,
        authors: np.ndarray | list[int] | range,
        labels: np.ndarray,
    ) -> np.ndarray:
        if isinstance(authors, range):
            authors = np.arange(authors.start, authors.stop)
        else:
            authors = np.asarray(authors)

        mask = np.isin(labels, authors)
        return np.where(mask)[0]

    def build(
        self,
        authors: np.ndarray | list[int] | range,
        validation_fraction: float | None = None,
    ) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
        if validation_fraction is not None:
            self.logger.warning(
                "validation_fraction is ignored: train and val splits are "
                "spatially pre-partitioned in the dataset."
            )

        train_idx = np.sort(self._select_author_indices(authors, self.labels_train))
        val_idx = np.sort(self._select_author_indices(authors, self.labels_val))
        test_idx = np.sort(self._select_author_indices(authors, self.labels_test))

        selected_author_ids = np.unique(self.labels_train[train_idx])
        selected_author_names = [self.author_names[i] for i in selected_author_ids]

        train_loader = ZarrLoader(images=self.images_train, indices=train_idx)
        val_loader = ZarrLoader(images=self.images_val, indices=val_idx)
        test_loader = ZarrLoader(images=self.images_test, indices=test_idx)

        self._log_stats(train_idx, val_idx, test_idx)

        train = DatasetSplit(
            labels=self.labels_train,
            indices=train_idx,
            loader=train_loader,
            author_ids=selected_author_ids,
            author_names=selected_author_names,
        )
        val = DatasetSplit(
            labels=self.labels_val,
            indices=val_idx,
            loader=val_loader,
            author_ids=selected_author_ids,
            author_names=selected_author_names,
        )
        test = DatasetSplit(
            labels=self.labels_test,
            indices=test_idx,
            loader=test_loader,
            author_ids=selected_author_ids,
            author_names=selected_author_names,
        )

        return train, val, test

    def _log_stats(
        self,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> None:
        total_non_test = len(train_idx) + len(val_idx)
        val_ratio = len(val_idx) / total_non_test if total_non_test > 0 else 0.0

        self.logger.info(
            f"Train: {len(train_idx)} | Val: {len(val_idx)} ({val_ratio:.2%}) | "
            f"Test: {len(test_idx)}"
        )

        for split_name, labels, idxs in (
            ("train", self.labels_train, train_idx),
            ("val", self.labels_val, val_idx),
            ("test", self.labels_test, test_idx),
        ):
            _, counts = np.unique(labels[idxs], return_counts=True)
            if counts.size > 0:
                self.logger.info(
                    f"Avg {split_name} patches per author: {np.mean(counts):.2f} | "
                    f"Min: {np.min(counts)} | Max: {np.max(counts)}"
                )

        self.logger.info(f"Image shape: {self.images_train.shape[1:]}")
        self.logger.info(f"Zarr chunk shape: {self.images_train.chunks}")
