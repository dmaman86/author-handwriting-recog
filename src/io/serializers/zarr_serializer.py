from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import zarr

from ..exceptions import DeserializationError, SerializationError
from .base_serializer import BaseSerializer

# Keep the Zarr v2 on-disk format: it stays readable by both zarr 2.x and
# 3.x and matches the datasets already generated and archived.
ZARR_FORMAT = 2
ATTRS_KEY = "attrs"


class ZarrSerializer(BaseSerializer):

    def __init__(
        self,
        file_system,
        compression_level: int = 5,
        chunk_size: int = 64,
    ) -> None:
        super().__init__(file_system)

        self.chunk_size = chunk_size

        self.compressor = numcodecs.Blosc(
            cname="zstd",
            clevel=compression_level,
            shuffle=numcodecs.Blosc.BITSHUFFLE,
        )

    @classmethod
    def extensions(cls) -> list[str]:
        return [".zarr"]

    def save(
            self, 
            directory: str | Path, 
            data: dict[str, Any],
            filename: str,
            **kwargs: Any
        ) -> None:
        self._write(directory=directory, data=data, filename=filename, mode="w")

    def append(
            self,
            directory: str | Path,
            data: dict[str, Any],
            filename: str,
            **kwargs: Any
    ) -> None:
        self._write(directory=directory, data=data, filename=filename, mode="a")

    def _write(
            self,
            directory: str | Path,
            data: dict[str, Any],
            filename: str,
            mode: str = "w"
    ) -> None:
        if not isinstance(data, dict) or not data:
            raise SerializationError("Data to save in Zarr must be a non-empty dict.")

        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename

        try:
            root = zarr.open_group(
                str(file_path),
                mode=mode,
                zarr_format=ZARR_FORMAT,
            )
            self._write_tree(root, data)
        except SerializationError:
            raise
        except Exception as e:
            raise SerializationError(f"Failed to write Zarr group at {file_path}: {e}") from e

    def _write_tree(self, group: zarr.Group, node: dict[str, Any]) -> None:
        for key, value in node.items():
            if key == ATTRS_KEY:
                if not isinstance(value, dict):
                    raise SerializationError(
                        f"Expected a dict for '{ATTRS_KEY}', got {type(value).__name__}"
                    )
                group.attrs.update(value)
            elif isinstance(value, dict):
                subgroup = group.require_group(key)
                self._write_tree(subgroup, value)
            elif isinstance(value, np.ndarray):
                self._append_array(group, key, value)
            else:
                raise SerializationError(
                    f"Unsupported value type for key '{key}': {type(value).__name__}. "
                    "Expected dict or np.ndarray."
                )

    def _append_array(self, group: zarr.Group, name: str, values: np.ndarray) -> None:
        if values.ndim == 0:
            raise SerializationError(
                f"Cannot append scalar value for array '{name}'. Expected an array with at least one dimension."
            )

        if name not in group:
            array = group.create_array(
                name,
                shape=(0, *values.shape[1:]),
                chunks=(self.chunk_size, *values.shape[1:]),
                dtype=values.dtype,
                compressors=self.compressor,
            )
        else:
            array = group[name]
            if array.shape[1:] != values.shape[1:]:
                raise SerializationError(
                    f"Incompatible shape for array '{name}': "
                    f"expected trailing shape {array.shape[1:]}, got {values.shape[1:]}"
                )

        if values.shape[0] == 0:
            return

        old_size = array.shape[0]
        new_size = old_size + values.shape[0]
        array.resize((new_size, *array.shape[1:]))
        array[old_size:new_size] = values

    def load(self, file_path: str | Path, **kwargs) -> zarr.Group:
        """Open a Zarr group in read-only mode."""
        dataset_path = self.normalize_path(file_path)

        if not self.fs.directory_exists(dataset_path):
            raise DeserializationError(f"Zarr store does not exist: {dataset_path}")

        try:
            return zarr.open_group(str(dataset_path), mode='r')
        except Exception as e:
            raise DeserializationError(f"Failed to open Zarr store: {dataset_path}") from e
