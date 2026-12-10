import tensorflow as tf

from .base_backbone import BaseBackbone


class ViTBackbone(BaseBackbone):

    def __init__(
        self,
        freeze_base: bool = True,
    ):
        self.freeze_base = freeze_base

    def build(self, inputs: tf.keras.Input) -> tf.Tensor:
        try:
            import keras_hub
        except ImportError as e:
            raise ImportError(
                "ViTBackbone requires 'keras-hub'. Install it with: pip install keras-hub"
            ) from e
        
        backbone = keras_hub.models.Backbone.from_preset(
            "vit_base_patch16_224_imagenet"
        )

        backbone.trainable = not self.freeze_base

        return backbone(inputs)
