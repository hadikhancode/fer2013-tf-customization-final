"""Unit tests for the custom components: shapes, numerical sanity, gradient flow."""
import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from src.components import (Swish, HardSwish, hardSwishFn, ResidualConv, SqueezeExcite2D,
                            LabelSmoothingCrossEntropy, FocalLossMulticlass, MacroF1,
                            TopKAccuracy, gradCheckHardSwish)


# Activations
def test_swish_shape_and_values():
  x = tf.constant([[-2.0, 0.0, 2.0]])
  y = Swish()(x)
  assert y.shape == x.shape
  np.testing.assert_allclose(y.numpy(), (x * tf.sigmoid(x)).numpy(), rtol=1e-6)


def test_learnable_swish_beta_is_positive_and_trainable():
  layer = Swish(learnableBeta=True, betaInit=1.5)
  layer(tf.zeros([1, 4]))
  assert len(layer.trainable_weights) == 1
  assert abs(float(layer.beta) - 1.5) < 1e-5


def test_hardswish_matches_formula():
  x = tf.constant([-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0])
  expected = x * tf.clip_by_value((x + 3.0) / 6.0, 0.0, 1.0)
  np.testing.assert_allclose(HardSwish()(x).numpy(), expected.numpy(), rtol=1e-6)


def test_hardswish_gradient_check():
  assert gradCheckHardSwish() < 1e-6


def test_hardswish_custom_backward_pieces():
  x = tf.constant([-4.0, 0.0, 4.0])
  with tf.GradientTape() as tape:
    tape.watch(x)
    y = hardSwishFn(x)
  g = tape.gradient(y, x).numpy()
  np.testing.assert_allclose(g, [0.0, 0.5, 1.0])


# Layers
@pytest.mark.parametrize('layer', [ResidualConv('swish'), ResidualConv('hardswish'),
                                   ResidualConv('relu'), SqueezeExcite2D(ratio=4)])
def test_layer_preserves_shape(layer):
  x = tf.random.normal([2, 12, 12, 16])
  assert layer(x, training=False).shape == x.shape


@pytest.mark.parametrize('layer', [Swish(), HardSwish(), Swish(learnableBeta=True),
                                   ResidualConv('swish'), SqueezeExcite2D(ratio=4)])
def test_gradients_are_finite(layer):
  x = tf.random.normal([2, 8, 8, 8])
  with tf.GradientTape() as tape:
    tape.watch(x)
    loss = tf.reduce_sum(layer(x, training=True) ** 2)
  variables = [x] + layer.trainable_variables
  grads = tape.gradient(loss, variables)
  for g in grads:
    assert g is not None
    assert np.all(np.isfinite(g.numpy()))


def test_residual_alpha_starts_at_init():
  layer = ResidualConv(alphaInit=0.5)
  layer(tf.zeros([1, 4, 4, 8]))
  assert abs(float(layer.alpha) - 0.5) < 1e-5


def test_mixed_precision_forward():
  keras.mixed_precision.set_global_policy('mixed_float16')
  try:
    x = tf.random.normal([2, 8, 8, 8])
    for layer in [Swish(learnableBeta=True), HardSwish(), ResidualConv('swish'), SqueezeExcite2D(4)]:
      y = layer(x, training=False)
      assert y.dtype == tf.float16
      assert np.all(np.isfinite(tf.cast(y, tf.float32).numpy()))
  finally:
    keras.mixed_precision.set_global_policy('float32')


def test_layer_serialization_round_trip():
  inputs = keras.Input((8, 8, 8))
  x = ResidualConv('hardswish')(inputs)
  outputs = SqueezeExcite2D(ratio=4)(x)
  model = keras.Model(inputs, outputs)
  clone = keras.Model.from_config(model.get_config())
  assert clone.output_shape == model.output_shape


# Losses
def test_losses_reduce_to_cross_entropy():
  yTrue = tf.one_hot([0, 3, 6], 7)
  logits = tf.random.normal([3, 7])
  ce = float(keras.losses.CategoricalCrossentropy(from_logits=True)(yTrue, logits))
  assert abs(float(LabelSmoothingCrossEntropy(eps=0.0)(yTrue, logits)) - ce) < 1e-5
  assert abs(float(FocalLossMulticlass(gamma=0.0)(yTrue, logits)) - ce) < 1e-5


def test_label_smoothing_matches_keras_builtin():
  yTrue = tf.one_hot([1, 2], 7)
  logits = tf.random.normal([2, 7])
  ours = float(LabelSmoothingCrossEntropy(eps=0.1)(yTrue, logits))
  keras_ls = float(keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)(yTrue, logits))
  assert abs(ours - keras_ls) < 1e-5


def test_label_smoothing_rejects_bad_eps():
  with pytest.raises(ValueError):
    LabelSmoothingCrossEntropy(eps=0.5)


def test_losses_are_stable_on_extreme_logits():
  yTrue = tf.one_hot([0, 1], 7)
  logits = tf.constant([[1000.0] + [-1000.0] * 6, [-1000.0] * 7])
  for loss in [LabelSmoothingCrossEntropy(0.1), FocalLossMulticlass(gamma=2.0)]:
    assert np.isfinite(float(loss(yTrue, logits)))


def test_focal_downweights_easy_examples():
  yTrue = tf.one_hot([0], 7)
  easy = tf.constant([[8.0] + [0.0] * 6])
  ce = float(keras.losses.CategoricalCrossentropy(from_logits=True)(yTrue, easy))
  assert float(FocalLossMulticlass(gamma=2.0)(yTrue, easy)) < ce


# Metrics
def test_macro_f1_perfect_and_streaming():
  metric = MacroF1(numClasses=7)
  y = tf.one_hot(np.arange(7), 7)
  metric.update_state(y[:4], y[:4])
  metric.update_state(y[4:], y[4:])
  assert abs(float(metric.result()) - 1.0) < 1e-6
  metric.reset_state()
  assert float(metric.result()) == 0.0


def test_macro_f1_matches_sklearn():
  from sklearn.metrics import f1_score
  rng = np.random.default_rng(0)
  yInt = rng.integers(0, 7, 200)
  logits = rng.normal(size=(200, 7)).astype('float32')
  metric = MacroF1(numClasses=7)
  metric.update_state(tf.one_hot(yInt, 7), logits)
  expected = f1_score(yInt, logits.argmax(1), average='macro')
  assert abs(float(metric.result()) - expected) < 1e-5


def test_topk_accuracy():
  yTrue = tf.one_hot([0, 1], 7)
  logits = tf.constant([[5.0, 4, 3, 2, 1, 0, -1],
                        [5.0, 4, 3, 2, 1, 0, -1]])
  top1, top5 = TopKAccuracy(k=1), TopKAccuracy(k=5)
  top1.update_state(yTrue, logits)
  top5.update_state(yTrue, logits)
  assert float(top1.result()) == 0.5
  assert float(top5.result()) == 1.0
