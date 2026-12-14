"""Custom activations, layers, losses and metrics (Keras subclassing)."""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# Activations
## Swish
@keras.utils.register_keras_serializable(package='custom')
class Swish(layers.Layer):
  """y = x * sigmoid(beta * x); beta = exp(log_beta) when learnable, else fixed."""

  def __init__(self, learnableBeta=False, betaInit=1.0, **kwargs):
    super().__init__(**kwargs)
    self.learnableBeta = bool(learnableBeta)
    self.betaInit = float(betaInit)

  def build(self, inputShape):
    if self.learnableBeta:
      self.logBeta = self.add_weight(name='logBeta', shape=(),
                                     initializer=keras.initializers.Constant(np.log(self.betaInit)),
                                     trainable=True)
    super().build(inputShape)

  @property
  def beta(self):
    if self.learnableBeta:
      return tf.exp(tf.cast(self.logBeta, tf.float32))
    return tf.constant(self.betaInit, dtype=tf.float32)

  def call(self, x):
    beta = tf.cast(self.beta, x.dtype)
    return x * tf.nn.sigmoid(beta * x)

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'learnableBeta': self.learnableBeta, 'betaInit': self.betaInit})
    return cfg


## HardSwish
@tf.custom_gradient
def hardSwishFn(x):
  """x * clip((x + 3) / 6, 0, 1) with a hand-written piecewise backward pass."""
  y = x * tf.clip_by_value((x + 3.0) / 6.0, 0.0, 1.0)

  def grad(dy):
    g = tf.where(x <= -3.0, tf.zeros_like(x),
                 tf.where(x >= 3.0, tf.ones_like(x), x / 3.0 + 0.5))
    return dy * g

  return y, grad


@keras.utils.register_keras_serializable(package='custom')
class HardSwish(layers.Layer):
  """Keras wrapper around hardSwishFn."""

  def call(self, x):
    return hardSwishFn(x)


def getActivation(name):
  """'relu' | 'swish' | 'hardswish' -> a new activation layer."""
  if name == 'swish':
    return Swish()
  if name == 'hardswish':
    return HardSwish()
  return layers.ReLU()


# Layers
## ResidualConv
@keras.utils.register_keras_serializable(package='custom')
class ResidualConv(layers.Layer):
  """Channel-preserving y = x + alpha * Dropout(BN(Act(Conv(x)))); alpha = exp(log_alpha)."""

  def __init__(self, activation='swish', dropout=0.1, alphaInit=1.0, **kwargs):
    super().__init__(**kwargs)
    self.activationName = activation
    self.dropoutRate = float(dropout)
    self.alphaInit = float(alphaInit)

  def build(self, inputShape):
    channels = int(inputShape[-1])
    self.conv = layers.Conv2D(channels, 3, padding='same', kernel_initializer='he_normal')
    self.act = getActivation(self.activationName)
    self.bn = layers.BatchNormalization(momentum=0.9)
    self.drop = layers.Dropout(self.dropoutRate)
    self.logAlpha = self.add_weight(name='logAlpha', shape=(),
                                    initializer=keras.initializers.Constant(np.log(self.alphaInit)),
                                    trainable=True)
    super().build(inputShape)

  @property
  def alpha(self):
    return tf.exp(tf.cast(self.logAlpha, tf.float32))

  def call(self, x, training=None):
    y = self.conv(x)
    y = self.act(y)
    y = self.bn(y, training=training)
    y = self.drop(y, training=training)
    return x + tf.cast(self.alpha, y.dtype) * y

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'activation': self.activationName, 'dropout': self.dropoutRate,
                'alphaInit': self.alphaInit})
    return cfg


## SqueezeExcite2D
@keras.utils.register_keras_serializable(package='custom')
class SqueezeExcite2D(layers.Layer):
  """GAP -> Dense(C/r) -> Act -> Dense(C) -> sigmoid gate, applied per channel."""

  def __init__(self, ratio=16, activation='relu', **kwargs):
    super().__init__(**kwargs)
    self.ratio = int(ratio)
    self.activationName = activation

  def build(self, inputShape):
    if len(inputShape) != 4:
      raise ValueError('SqueezeExcite2D expects [N, H, W, C].')
    channels = int(inputShape[-1])
    self.pool = layers.GlobalAveragePooling2D(keepdims=True)
    self.squeeze = layers.Dense(max(1, channels // self.ratio))
    self.act = getActivation(self.activationName)
    self.excite = layers.Dense(channels)
    super().build(inputShape)

  def call(self, x):
    s = self.pool(x)
    s = self.act(self.squeeze(s))
    gates = tf.nn.sigmoid(self.excite(s))
    return x * gates

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'ratio': self.ratio, 'activation': self.activationName})
    return cfg


# Losses
## LabelSmoothingCrossEntropy
@keras.utils.register_keras_serializable(package='custom')
class LabelSmoothingCrossEntropy(keras.losses.Loss):
  """Cross-entropy on logits with smoothed one-hot targets, eps in [0, 0.2]."""

  def __init__(self, eps=0.1, name='label_smoothing_ce', **kwargs):
    super().__init__(name=name, **kwargs)
    if not 0.0 <= eps <= 0.2:
      raise ValueError('eps must be in [0, 0.2].')
    self.eps = float(eps)

  def call(self, yTrue, yPred):
    logits = tf.cast(yPred, tf.float32)
    yTrue = tf.cast(yTrue, tf.float32)
    numClasses = tf.cast(tf.shape(logits)[-1], tf.float32)
    ySmooth = yTrue * (1.0 - self.eps) + self.eps / numClasses
    logProbs = tf.nn.log_softmax(logits, axis=-1)
    return -tf.reduce_sum(ySmooth * logProbs, axis=-1)

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'eps': self.eps})
    return cfg


## FocalLossMulticlass
@keras.utils.register_keras_serializable(package='custom')
class FocalLossMulticlass(keras.losses.Loss):
  """Softmax focal loss on logits: sum_c alpha_c * (1 - p_c)^gamma * -y_c * log p_c."""

  def __init__(self, alpha=None, gamma=2.0, name='focal_loss', **kwargs):
    super().__init__(name=name, **kwargs)
    self.alpha = alpha
    self.gamma = float(gamma)

  def call(self, yTrue, yPred):
    logits = tf.cast(yPred, tf.float32)
    yTrue = tf.cast(yTrue, tf.float32)
    logProbs = tf.nn.log_softmax(logits, axis=-1)
    probs = tf.exp(logProbs)
    focal = tf.pow(1.0 - probs, self.gamma) * (-yTrue * logProbs)
    if self.alpha is not None:
      focal = tf.constant(self.alpha, dtype=tf.float32) * focal
    return tf.reduce_sum(focal, axis=-1)

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'alpha': self.alpha, 'gamma': self.gamma})
    return cfg


# Metrics
## MacroF1
@keras.utils.register_keras_serializable(package='custom')
class MacroF1(keras.metrics.Metric):
  """Streaming macro-F1: per-class TP/FP/FN accumulated across batches, averaged over classes."""

  def __init__(self, numClasses=7, name='macroF1', **kwargs):
    super().__init__(name=name, **kwargs)
    self.numClasses = int(numClasses)
    shape = (self.numClasses,)
    self.tp = self.add_weight(name='tp', shape=shape, initializer='zeros')
    self.fp = self.add_weight(name='fp', shape=shape, initializer='zeros')
    self.fn = self.add_weight(name='fn', shape=shape, initializer='zeros')

  def update_state(self, yTrue, yPred, sample_weight=None):
    trueOh = tf.one_hot(tf.argmax(yTrue, axis=-1), self.numClasses)
    predOh = tf.one_hot(tf.argmax(yPred, axis=-1), self.numClasses)
    self.tp.assign_add(tf.reduce_sum(trueOh * predOh, axis=0))
    self.fp.assign_add(tf.reduce_sum((1.0 - trueOh) * predOh, axis=0))
    self.fn.assign_add(tf.reduce_sum(trueOh * (1.0 - predOh), axis=0))

  def result(self):
    precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
    recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
    f1 = tf.math.divide_no_nan(2.0 * precision * recall, precision + recall)
    support = tf.cast(self.tp + self.fn > 0, tf.float32)
    return tf.math.divide_no_nan(tf.reduce_sum(f1 * support), tf.reduce_sum(support))

  def reset_state(self):
    for v in (self.tp, self.fp, self.fn):
      v.assign(tf.zeros_like(v))

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'numClasses': self.numClasses})
    return cfg


## TopKAccuracy
@keras.utils.register_keras_serializable(package='custom')
class TopKAccuracy(keras.metrics.Metric):
  """Streaming top-k accuracy (k=1 is ordinary accuracy)."""

  def __init__(self, k=1, name=None, **kwargs):
    super().__init__(name=name or f'top{k}', **kwargs)
    self.k = int(k)
    self.correct = self.add_weight(name='correct', shape=(), initializer='zeros')
    self.total = self.add_weight(name='total', shape=(), initializer='zeros')

  def update_state(self, yTrue, yPred, sample_weight=None):
    trueIdx = tf.argmax(yTrue, axis=-1, output_type=tf.int32)
    hits = tf.math.in_top_k(trueIdx, tf.cast(yPred, tf.float32), self.k)
    self.correct.assign_add(tf.reduce_sum(tf.cast(hits, tf.float32)))
    self.total.assign_add(tf.cast(tf.size(trueIdx), tf.float32))

  def result(self):
    return tf.math.divide_no_nan(self.correct, self.total)

  def reset_state(self):
    self.correct.assign(0.0)
    self.total.assign(0.0)

  def get_config(self):
    cfg = super().get_config()
    cfg.update({'k': self.k})
    return cfg


# Gradient check
def gradCheckHardSwish(seed=42):
  """Max |analytic - numeric| Jacobian difference for hardSwishFn (float64, away from +-3)."""
  x64 = tf.random.uniform([4, 5], minval=-2.9, maxval=2.9, dtype=tf.float64, seed=seed)
  theoretical, numerical = tf.test.compute_gradient(hardSwishFn, [x64])
  return float(np.max(np.abs(theoretical[0] - numerical[0])))
