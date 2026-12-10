import pickle
from pathlib import Path
from typing import Any

from ..exceptions import DeserializationError, SerializationError
from .base_serializer import BaseSerializer


class PickleSerializer(BaseSerializer):
    """Serializer for Python pickle files."""

    @classmethod
    def extensions(cls) -> list[str]:
        return [".pkl", ".pickle"]

    def save(self, directory: str | Path, data: Any, filename: str, **kwargs: Any) -> None:
        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename
        try:
            with file_path.open("wb") as f:
                pickle.dump(data, f, **kwargs)
        except (pickle.PicklingError, TypeError, AttributeError) as e:
            raise SerializationError(f"Failed to pickle data: {e}") from e
        except OSError as e:
            raise SerializationError(
                f"Failed to write pickle to {file_path}: {e}"
            ) from e

    def load(self, file_path: str | Path, **kwargs: Any) -> Any:
        p = self.fs.ensure_file_exists(file_path)  # Propaga FileNotFoundError
        try:
            with p.open("rb") as f:
                return pickle.load(f, **kwargs)
        except (pickle.UnpicklingError, AttributeError, EOFError, ImportError, ValueError) as e:
            raise DeserializationError(f"Failed to unpickle {p}: {e}") from e
        except OSError as e:
            raise DeserializationError(f"Failed to read pickle from {p}: {e}") from e
