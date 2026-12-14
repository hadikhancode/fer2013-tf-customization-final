"""Smoke tests: every model builds, runs a training step, and outputs 7 finite logits."""
import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from src.data import NUM_CLASSES, IMG_SIZE, TRANSFER_SIZE
from src.models import buildCNN, buildTransfer, unfreezeTop
from src.train import makeLoss, makeMetrics, makeOptimizer


def oneTrainStep(model, inputShape, lossName='ce'):
  x = np.random.rand(4, *inputShape).astype('float32')
  y = tf.one_hot(np.arange(4) % NUM_CLASSES, NUM_CLASSES)
  model.compile(optimizer=makeOptimizer(1e-3, 10), loss=makeLoss(lossName), metrics=makeMetrics())
  history = model.fit(x, y, epochs=1, verbose=0)
  logits = model.predict(x, verbose=0)
  assert logits.shape == (4, NUM_CLASSES)
  assert np.all(np.isfinite(logits))
  assert np.isfinite(history.history['loss'][0])


@pytest.mark.parametrize('activation,residualSE,lossName', [
  ('relu', False, 'ce'), ('swish', True, 'ce'), ('hardswish', True, 'ls'), ('swish', True, 'focal')])
def test_cnn_trains_one_step(activation, residualSE, lossName):
  oneTrainStep(buildCNN(activation, residualSE), (IMG_SIZE, IMG_SIZE, 1), lossName)


def test_layer_ablation_params_match_closely():
  plain = buildCNN('swish', residualSE=False).count_params()
  custom = buildCNN('swish', residualSE=True).count_params()
  assert abs(custom - plain) / plain < 0.05


def test_transfer_frozen_and_finetune():
  model, backbone = buildTransfer(weights=None)
  assert not backbone.trainable
  oneTrainStep(model, (TRANSFER_SIZE, TRANSFER_SIZE, 3))
  unfreezeTop(backbone, 30)
  assert any(layer.trainable for layer in backbone.layers)
  oneTrainStep(model, (TRANSFER_SIZE, TRANSFER_SIZE, 3))
