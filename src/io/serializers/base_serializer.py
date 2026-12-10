from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..file_system import FileSystem


class BaseSerializer(ABC):
    """
    Base class for all serializers (JSON, Pickle, NPY,
    MAT, Images, Keras models, etc.)

    Responsibilities:
    - Define which extensions the serializer supports.
    - Provide a unified interface for saving and loading data.
    - Auto-register with SerializerFactory via __init_subclass__
    - Use injected FileSystem for file operations
    """

    def __init__(self, file_system: "FileSystem") -> None:
        self.fs = file_system

    def __init_subclass__(cls, abstract: bool = False, **kwargs: Any) -> None:
        """
        Automatically register each concrete serializer subclass
        with the SerializerFactory when the class is defined.
        """
        super().__init_subclass__(**kwargs)

        if not abstract:
            from .serializer_factory import SerializerFactory
            SerializerFactory.register(cls)

    @classmethod
    @abstractmethod
    def extensions(cls) -> list[str]:
        """
        Return list of file extensions this serializer handles.
        Returns:
            List of extensions (e.g., ['.json', '.txt'])
        """
        pass

    @abstractmethod
    def save(self, directory: str | Path, data: Any, filename: str, **kwargs: Any) -> None:
        """
        Save data to the given directory with the provided filename.
        """
        pass

    @abstractmethod
    def load(self, file_path: str | Path, **kwargs: Any) -> Any:
        """
        Load and return data from the given file path.
        """
        pass

    def normalize_path(self, path: str | Path) -> Path:
        """
        Helper method: convert any path input to a Path object.
        """
        return self.fs.to_path(path)
