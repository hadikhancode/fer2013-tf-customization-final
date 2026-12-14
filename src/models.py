"""Baseline / augmented / custom CNNs on 48x48x1 and a MobileNetV2 transfer model on 224x224x3."""
from tensorflow import keras
from tensorflow.keras import layers

from src.components import ResidualConv, SqueezeExcite2D, getActivation
from src.data import IMG_SIZE, TRANSFER_SIZE, NUM_CLASSES

FILTERS = (32, 64, 128, 256)


# Baseline / Augmented / CustomNet
def convBnAct(x, filters, activation):
  """Conv -> BN -> Act."""
  x = layers.Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
  x = layers.BatchNormalization()(x)
  return getActivation(activation)(x)


def buildCNN(activation='relu', residualSE=False, name=None):
  """Four stages of Conv-BN-Act on 48x48x1 -> GAP -> Dense(7).

  residualSE=True replaces each stage's second Conv-BN-Act with ResidualConv + SqueezeExcite2D
  (same conv size, so depth and parameter count stay close for the layer ablation).
  """
  inputs = keras.Input((IMG_SIZE, IMG_SIZE, 1))
  x = inputs
  for filters in FILTERS:
    x = convBnAct(x, filters, activation)
    if residualSE:
      x = ResidualConv(activation=activation)(x)
      x = SqueezeExcite2D(ratio=16, activation=activation)(x)
    else:
      x = convBnAct(x, filters, activation)
    x = layers.MaxPooling2D()(x)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.3)(x)
  outputs = layers.Dense(NUM_CLASSES, dtype='float32')(x)
  return keras.Model(inputs, outputs, name=name or f'cnn_{activation}_{"resse" if residualSE else "plain"}')


# Transfer Learning
def buildTransfer(weights='imagenet'):
  """MobileNetV2 backbone (frozen) on 224x224x3 -> GAP -> Dropout -> Dense(7). Returns (model, backbone)."""
  backbone = keras.applications.MobileNetV2(input_shape=(TRANSFER_SIZE, TRANSFER_SIZE, 3),
                                            include_top=False, weights=weights)
  backbone.trainable = False
  inputs = keras.Input((TRANSFER_SIZE, TRANSFER_SIZE, 3))
  x = layers.Rescaling(2.0, offset=-1.0)(inputs)
  x = backbone(x, training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.3)(x)
  outputs = layers.Dense(NUM_CLASSES, dtype='float32')(x)
  return keras.Model(inputs, outputs, name='transfer_mobilenetv2'), backbone


def unfreezeTop(backbone, numLayers=30):
  """Fine-tuning stage: unfreeze the top layers of the backbone, keep BatchNorm frozen."""
  backbone.trainable = True
  for layer in backbone.layers[:-numLayers]:
    layer.trainable = False
  for layer in backbone.layers:
    if isinstance(layer, layers.BatchNormalization):
      layer.trainable = False
