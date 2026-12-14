"""Data loading, splits, preprocessing and tf.data pipelines for FER-2013."""
import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
from sklearn.model_selection import train_test_split

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 48
TRANSFER_SIZE = 224


# Reproducibility
def set_seed(seed=42, deterministic=False):
  """Seed Python, NumPy and TensorFlow; optionally force deterministic ops."""
  os.environ['PYTHONHASHSEED'] = str(seed)
  random.seed(seed)
  np.random.seed(seed)
  tf.random.set_seed(seed)
  keras.utils.set_random_seed(seed)
  if deterministic:
    tf.config.experimental.enable_op_determinism()


# Dataset
def downloadFer():
  """Download FER-2013 from Kaggle (used on Colab) and return the folder with train/ and test/."""
  import kagglehub
  return kagglehub.dataset_download('msambare/fer2013')


def loadSplit(dataDir, split):
  """Read every image in dataDir/split/<class>/ into a uint8 array plus integer labels."""
  images, labels = [], []
  for label, name in enumerate(CLASS_NAMES):
    folder = os.path.join(dataDir, split, name)
    for fileName in sorted(os.listdir(folder)):
      img = Image.open(os.path.join(folder, fileName)).convert('L')
      images.append(np.array(img, dtype=np.uint8))
      labels.append(label)
  return np.stack(images)[..., np.newaxis], np.array(labels, dtype=np.int32)


def loadData(dataDir='data/fer2013', valFrac=0.1, seed=42, cachePath='data/fer2013_cache.npz'):
  """Load the official train/test split and carve a stratified validation set from train."""
  if os.path.exists(cachePath):
    cache = np.load(cachePath)
    xFull, yFull, xTest, yTest = cache['xFull'], cache['yFull'], cache['xTest'], cache['yTest']
  else:
    xFull, yFull = loadSplit(dataDir, 'train')
    xTest, yTest = loadSplit(dataDir, 'test')
    os.makedirs(os.path.dirname(cachePath), exist_ok=True)
    np.savez(cachePath, xFull=xFull, yFull=yFull, xTest=xTest, yTest=yTest)

  xTrain, xVal, yTrain, yVal = train_test_split(
    xFull, yFull, test_size=valFrac, stratify=yFull, random_state=seed)
  return {'xTrain': xTrain, 'yTrain': yTrain, 'xVal': xVal, 'yVal': yVal,
          'xTest': xTest, 'yTest': yTest}


## Splits
def classCounts(data):
  """Per-class image counts for train/val/test."""
  counts = pd.DataFrame({split: np.bincount(data[f'y{split}'], minlength=NUM_CLASSES)
                         for split in ['Train', 'Val', 'Test']}, index=CLASS_NAMES)
  counts.loc['total'] = counts.sum()
  return counts


# Preprocessing
def computeStats(xTrain):
  """Mean and std of the [0,1]-normalized training images (training split only)."""
  x = xTrain.astype('float32') / 255.0
  return float(x.mean()), float(x.std())


def standardize(images, mean, std):
  """[0,1] images -> dataset-standardized images."""
  return (images - mean) / std


def toTransfer(images):
  """48x48 grayscale -> 224x224 RGB for ImageNet backbones."""
  images = tf.image.grayscale_to_rgb(images)
  return tf.image.resize(images, (TRANSFER_SIZE, TRANSFER_SIZE))


# Data pipelines
## Augmentation
def buildAugmenter(seed=42):
  """Keras preprocessing layers used on the training set only."""
  return keras.Sequential([
    layers.RandomFlip('horizontal', seed=seed),
    layers.RandomRotation(0.1, seed=seed),
    layers.RandomZoom(0.1, seed=seed),
    layers.RandomContrast(0.1, seed=seed),
  ], name='augmenter')


## tf.data
def makeDataset(x, y, mean, std, training=False, augment=False, transfer=False,
                batchSize=64, seed=42):
  """Build a tf.data pipeline: cache -> shuffle -> batch -> augment -> scale -> prefetch."""
  ds = tf.data.Dataset.from_tensor_slices((x, y))
  ds = ds.map(lambda img, label: (tf.cast(img, tf.float32) / 255.0,
                                  tf.one_hot(label, NUM_CLASSES)),
              num_parallel_calls=tf.data.AUTOTUNE)
  ds = ds.cache()
  if training:
    ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
  ds = ds.batch(batchSize)

  if augment:
    augmenter = buildAugmenter(seed)
    ds = ds.map(lambda img, label: (tf.clip_by_value(augmenter(img, training=True), 0.0, 1.0), label),
                num_parallel_calls=tf.data.AUTOTUNE)

  if transfer:
    ds = ds.map(lambda img, label: (toTransfer(img), label), num_parallel_calls=tf.data.AUTOTUNE)
  else:
    ds = ds.map(lambda img, label: (standardize(img, mean, std), label),
                num_parallel_calls=tf.data.AUTOTUNE)
  return ds.prefetch(tf.data.AUTOTUNE)


def makeAllDatasets(data, augment=False, transfer=False, batchSize=64, seed=42):
  """Train/val/test pipelines that share the training-set mean and std."""
  mean, std = computeStats(data['xTrain'])
  trainDs = makeDataset(data['xTrain'], data['yTrain'], mean, std, training=True,
                        augment=augment, transfer=transfer, batchSize=batchSize, seed=seed)
  valDs = makeDataset(data['xVal'], data['yVal'], mean, std,
                      transfer=transfer, batchSize=batchSize, seed=seed)
  testDs = makeDataset(data['xTest'], data['yTest'], mean, std,
                       transfer=transfer, batchSize=batchSize, seed=seed)
  return trainDs, valDs, testDs
