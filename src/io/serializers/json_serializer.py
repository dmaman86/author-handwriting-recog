import json
from pathlib import Path
from typing import Any

from .base_serializer import BaseSerializer
from ..exceptions import SerializationError, DeserializationError


class JsonSerializer(BaseSerializer):
    """Serializer for JSON files."""

    @classmethod
    def extensions(cls) -> list[str]:
        return [".json"]

    def save(self, directory: str | Path, data: dict[str, Any], filename: str, **kwargs: Any) -> None:
        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename
        temp_path = file_path.with_name(f".{file_path.name}.tmp")

        dump_kwargs = {"indent": 4, "ensure_ascii": False, **kwargs}

        try:
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, **dump_kwargs)
            temp_path.replace(file_path)
        except (TypeError, ValueError) as e:
            temp_path.unlink(missing_ok=True)
            raise SerializationError(f"Failed to serialize data to JSON: {e}") from e
        except OSError as e:
            temp_path.unlink(missing_ok=True)
            raise SerializationError(f"Failed to write JSON to {file_path}: {e}") from e

    def load(self, file_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        p = self.fs.ensure_file_exists(file_path)

        try:
            with p.open("r", encoding="utf-8") as f:
                return json.load(f, **kwargs)
        except json.JSONDecodeError as e:
            raise DeserializationError(f"Invalid JSON in {p}: {e}") from e
        except OSError as e:
            raise DeserializationError(f"Failed to read JSON from {p}: {e}") from e

