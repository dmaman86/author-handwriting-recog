from pathlib import Path
from typing import TYPE_CHECKING, Any, Type

if TYPE_CHECKING:
    from .base_serializer import BaseSerializer
    from ..file_system import FileSystem

from ..exceptions import UnsupportedFormatError


class SerializerFactory:
    """
    Factory for managing serializers using a Registry Pattern
    with Dependency Injection and lazy instantiation.
    """

    # Class-level registry: {extension: SerializerClass}
    _registry: dict[str, Type["BaseSerializer"]] = {}

    # Instance cache: {SerializerClass: serializer_instance}
    _instances: dict[Type["BaseSerializer"], "BaseSerializer"] = {}

    # Injected FileSystem dependency
    _file_system: "FileSystem | None" = None

    # Serializer configuration: {serializer_name: config_dict}
    _serializer_config: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _normalize_extension(extension: str) -> str:
        ext = extension.lower()
        return ext if ext.startswith(".") else f".{ext}"

    @classmethod
    def initialize(
        cls,
        file_system: "FileSystem",
        serializer_config: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        cls._file_system = file_system
        cls._serializer_config = serializer_config or {}
        # Clear cache to force re-creation with new file_system
        cls._instances.clear()

    @classmethod
    def register(cls, serializer_class: Type["BaseSerializer"]) -> None:
        """
        Register a serializer class for all its supported extensions.
        """
        for extension in serializer_class.extensions():
            ext = cls._normalize_extension(extension)
            cls._registry[ext] = serializer_class

    @classmethod
    def _ensure_initialized(cls) -> None:
        if cls._file_system is None:
            # Auto-initialize with default FileSystem for convenience
            from ..file_system import FileSystem

            cls._file_system = FileSystem()

    @classmethod
    def get_by_extension(cls, extension: str) -> "BaseSerializer":
        """
        Get a serializer instance for the given extension (O(1) lookup, lazy instantiation).
        Raises:
            UnsupportedFormatError: If no serializer is found for the extension.
        """
        cls._ensure_initialized()

        ext = cls._normalize_extension(extension)
        serializer_class = cls._registry.get(ext)
        if serializer_class is None:
            raise UnsupportedFormatError(
                f"No serializer registered for extension: {extension}. "
                f"Available: {cls.list_extensions()}"
            )
        if serializer_class not in cls._instances:
            assert cls._file_system is not None, "Factory not initialized"
            config = cls._serializer_config.get(serializer_class.__name__, {})
            cls._instances[serializer_class] = serializer_class(cls._file_system, **config)

        return cls._instances[serializer_class]

    @classmethod
    def get_for_file(cls, file_path: str | Path) -> "BaseSerializer":
        ext = Path(file_path).suffix.lower()
        return cls.get_by_extension(ext)

    @classmethod
    def save(cls, directory: str | Path, data: Any, filename: str, **kwargs: Any) -> None:
        ext = Path(filename).suffix.lower()
        serializer = cls.get_by_extension(ext)
        serializer.save(directory, data, filename, **kwargs)

    @classmethod
    def load(cls, file_path: str | Path, **kwargs: Any) -> Any:
        serializer = cls.get_for_file(file_path)
        return serializer.load(file_path, **kwargs)

    @classmethod
    def clear_cache(cls) -> None:
        cls._instances.clear()

    @classmethod
    def list_extensions(cls) -> list[str]:
        return sorted(cls._registry.keys())
