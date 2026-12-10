from pathlib import Path
from typing import Any
from scipy.io import loadmat

from ..exceptions import DeserializationError
from .base_serializer import BaseSerializer


class MatSerializer(BaseSerializer):
    """Serializer for MATLAB .mat files (read-only)."""

    @classmethod
    def extensions(cls) -> list[str]:
        return [".mat"]

    def save(self, directory: str | Path, data: dict[str, Any], filename: str, **kwargs: Any) -> None:
        raise NotImplementedError("Saving .mat files is not supported.")

    def load(self, file_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        p = self.fs.ensure_file_exists(file_path)

        try:
            return loadmat(p, **kwargs)
        except Exception as e:
            raise DeserializationError(f"Failed to load MATLAB .mat file from {p}: {e}") from e

