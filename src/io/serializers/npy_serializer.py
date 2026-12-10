from pathlib import Path
from typing import Any
import numpy as np
from ..exceptions import SerializationError, DeserializationError
from .base_serializer import BaseSerializer


class NpySerializer(BaseSerializer):
    """Serializer for NumPy .npy files."""

    @classmethod
    def extensions(cls) -> list[str]:
        return [".npy"]

    def save(self, directory: str | Path, data: np.ndarray, filename: str, **kwargs: Any) -> None:
        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename

        try:
            np.save(file_path, data, **kwargs)
        except (ValueError, TypeError, OSError) as e:
            raise SerializationError(f"Failed to save NumPy array to {file_path}: {e}") from e

    def load(self, file_path: str | Path, **kwargs: Any) -> np.ndarray:
        p = self.fs.ensure_file_exists(file_path)

        try:
            return np.load(p, **kwargs)
        except (ValueError, OSError, EOFError) as e:
            raise DeserializationError(f"Failed to load NumPy array from {p}: {e}") from e

