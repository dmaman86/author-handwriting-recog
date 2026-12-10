from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..exceptions import DeserializationError, SerializationError
from .base_serializer import BaseSerializer


class ImageSerializer(BaseSerializer):
    """
    Serializer for image files using OpenCV.
    Supports common image formats: PNG, JPG, JPEG, BMP, TIFF.
    Automatically handles RGB to BGR conversion for OpenCV compatibility.
    """

    @classmethod
    def extensions(cls) -> list[str]:
        return [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

    def save(self, directory: str | Path, data: np.ndarray, filename: str, **kwargs: Any) -> None:
        dir_path = self.fs.ensure_directory(directory)
        file_path = dir_path / filename

        image_to_save = data

        if isinstance(data, np.ndarray) and data.ndim == 3:
            if data.shape[2] == 3:
                image_to_save = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
            elif data.shape[2] == 4:
                image_to_save = cv2.cvtColor(data, cv2.COLOR_RGBA2BGRA)

        try:
            success = cv2.imwrite(str(file_path), image_to_save)
            if not success:
                raise SerializationError(f"Failed to save image to {file_path}")
        except SerializationError:
            raise
        except Exception as e:
            raise SerializationError(f"Failed to save image to {file_path}: {e}") from e

    def load(self, file_path: str | Path, **kwargs: Any) -> np.ndarray:
        """
        Load image from file.

        Returns:
            Image data as numpy array: grayscale (H, W), RGB (H, W, 3), or RGBA (H, W, 4)
        """
        p = self.fs.ensure_file_exists(file_path)

        try:
            image = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise DeserializationError(f"Failed to load image from {p}")
            
            if image.ndim == 3:
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
            return image
        except DeserializationError:
            raise
        except Exception as e:
            raise DeserializationError(f"Error loading image from {p}: {e}") from e

