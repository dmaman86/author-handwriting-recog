from pathlib import Path
from typing import Any

from ..exceptions import DeserializationError, SerializationError
from .base_serializer import BaseSerializer


class KerasSerializer(BaseSerializer):
    """Serializer for Keras/TensorFlow model files."""

    @classmethod
    def extensions(cls) -> list[str]:
        return [".keras"]

    def save(self, directory: str | Path, data: Any, filename: str, **kwargs: Any) -> None:
        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename

        try:
            data.save(file_path, **kwargs)
        except Exception as e:
            raise SerializationError(f"Failed to save Keras model to {file_path}: {e}") from e

    def load(self, file_path: str | Path, compile: bool = False, **kwargs: Any) -> Any:
        p = self.fs.ensure_file_exists(file_path)

        try:
            from keras.models import load_model
            return load_model(p, compile=compile, **kwargs)
        except Exception as e:
            raise DeserializationError(f"Failed to load Keras model from {p}: {e}") from e

