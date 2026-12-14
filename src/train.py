"""Train any model or the full ablation suite; every run is appended to results/results.csv.

Examples:
  python -m src.train --model baseline
  python -m src.train --model all --data-dir /path/to/fer2013
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.data import set_seed, loadData, classCounts, makeAllDatasets, NUM_CLASSES, IMG_SIZE, TRANSFER_SIZE
from src.components import LabelSmoothingCrossEntropy, FocalLossMulticlass, MacroF1, TopKAccuracy
from src.models import buildCNN, buildTransfer, unfreezeTop

RESULTS_PATH = 'results/results.csv'

# Experiment configs: name -> (activation, loss, residualSE, augment, ablation groups)
CNN_RUNS = {
  'baseline_relu_ce':       ('relu', 'ce', False, False, ''),
  'augmented_relu_ce':      ('relu', 'ce', False, True, ''),
  'custom_swish_ce_resse':  ('swish', 'ce', True, True, 'activation|loss|layer'),
  'abl_relu_ce_resse':      ('relu', 'ce', True, True, 'activation'),
  'abl_hardswish_ce_resse': ('hardswish', 'ce', True, True, 'activation'),
  'abl_swish_ls_resse':     ('swish', 'ls', True, True, 'loss'),
  'abl_swish_focal_resse':  ('swish', 'focal', True, True, 'loss'),
  'abl_swish_ce_plain':     ('swish', 'ce', False, True, 'layer'),
}
GROUPS = {
  'baseline': ['baseline_relu_ce'],
  'augmented': ['augmented_relu_ce'],
  'custom': ['custom_swish_ce_resse'],
  'ablations': [n for n, cfg in CNN_RUNS.items() if cfg[4]],
}


# Training setup
def makeLoss(name):
  if name == 'ls':
    return LabelSmoothingCrossEntropy(eps=0.1)
  if name == 'focal':
    return FocalLossMulticlass(gamma=2.0)
  return keras.losses.CategoricalCrossentropy(from_logits=True)


def makeMetrics():
  return [MacroF1(NUM_CLASSES, name='macroF1'), TopKAccuracy(1, name='top1'), TopKAccuracy(5, name='top5')]


def makeOptimizer(lr, totalSteps):
  schedule = keras.optimizers.schedules.CosineDecay(lr, decay_steps=totalSteps)
  return keras.optimizers.AdamW(learning_rate=schedule, weight_decay=1e-4, clipnorm=1.0)


# Benchmarks
def measureLatency(model, inputShape, reps=50):
  """Single-image inference latency in ms (on-device style, batch of 1)."""
  x = tf.zeros((1,) + inputShape)
  predict = tf.function(lambda t: model(t, training=False))
  predict(x)
  start = time.time()
  for _ in range(reps):
    predict(x).numpy()
  return (time.time() - start) / reps * 1000


def alreadyDone(name):
  return os.path.exists(RESULTS_PATH) and name in pd.read_csv(RESULTS_PATH)['run'].values


def saveRow(row):
  df = pd.DataFrame([row])
  df.to_csv(RESULTS_PATH, mode='a', header=not os.path.exists(RESULTS_PATH), index=False)


# Training loop
def fitAndRecord(name, model, datasets, loss, epochs, lr, config, inputShape):
  trainDs, valDs, testDs = datasets
  steps = int(trainDs.cardinality()) * epochs
  model.compile(optimizer=makeOptimizer(lr, steps), loss=loss, metrics=makeMetrics())
  callbacks = [keras.callbacks.CSVLogger(f'logs/{name}.csv'),
               keras.callbacks.TensorBoard(log_dir=f'logs/tb/{name}'),
               keras.callbacks.EarlyStopping(monitor='val_macroF1', mode='max', patience=5,
                                             restore_best_weights=True)]
  start = time.time()
  hist = model.fit(trainDs, validation_data=valDs, epochs=epochs, callbacks=callbacks, verbose=2)
  trainTime = time.time() - start

  val = model.evaluate(valDs, return_dict=True, verbose=0)
  test = model.evaluate(testDs, return_dict=True, verbose=0)
  path = f'checkpoints/{name}.keras'
  model.save(path)
  np.save(f'checkpoints/preds_{name}.npy', model.predict(testDs, verbose=0))
  row = {'run': name, **config, 'params': model.count_params(),
         'val_macroF1': val['macroF1'], 'val_acc': val['top1'],
         'test_macroF1': test['macroF1'], 'test_acc': test['top1'], 'test_top5': test['top5'],
         'latency_ms': measureLatency(model, inputShape), 'size_mb': os.path.getsize(path) / 1e6,
         'epochs_run': len(hist.history['loss']), 'train_time_s': trainTime}
  saveRow(row)
  print(f"{name}: val macroF1={row['val_macroF1']:.4f}  test macroF1={row['test_macroF1']:.4f}  "
        f"test acc={row['test_acc']:.4f}  latency={row['latency_ms']:.2f} ms")
  return model


def runCNN(name, data, args):
  activation, lossName, residualSE, augment, groups = CNN_RUNS[name]
  set_seed(args.seed)
  datasets = makeAllDatasets(data, augment=augment, batchSize=args.batch_size, seed=args.seed)
  model = buildCNN(activation, residualSE, name=name)
  config = {'model': 'cnn', 'activation': activation, 'loss': lossName, 'residual_se': residualSE,
            'augment': augment, 'groups': groups}
  fitAndRecord(name, model, datasets, makeLoss(lossName), args.epochs, args.lr, config,
               (IMG_SIZE, IMG_SIZE, 1))


def runTransfer(data, args):
  set_seed(args.seed)
  datasets = makeAllDatasets(data, augment=True, transfer=True, batchSize=args.batch_size, seed=args.seed)
  weights = None if args.transfer_weights == 'none' else 'imagenet'
  model, backbone = buildTransfer(weights)
  shape = (TRANSFER_SIZE, TRANSFER_SIZE, 3)
  config = {'model': 'mobilenetv2', 'activation': 'relu6', 'loss': 'ce', 'residual_se': False,
            'augment': True, 'groups': ''}

  ## Frozen backbone
  model = fitAndRecord('transfer_frozen', model, datasets, makeLoss('ce'), args.transfer_epochs,
                       1e-3, config, shape)

  ## Fine-tuned (top 30 layers)
  unfreezeTop(backbone, 30)
  fitAndRecord('transfer_finetune', model, datasets, makeLoss('ce'), args.transfer_epochs,
               1e-4, config, shape)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--model', default='all',
                      choices=['baseline', 'augmented', 'custom', 'transfer', 'ablations', 'all'])
  parser.add_argument('--data-dir', default='data/fer2013')
  parser.add_argument('--epochs', type=int, default=30)
  parser.add_argument('--transfer-epochs', type=int, default=5)
  parser.add_argument('--batch-size', type=int, default=64)
  parser.add_argument('--lr', type=float, default=3e-3)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--subset', type=int, default=0, help='use only N training images (quick test)')
  parser.add_argument('--transfer-weights', default='imagenet', choices=['imagenet', 'none'])
  parser.add_argument('--force', action='store_true', help='re-run runs already in results.csv')
  args = parser.parse_args()

  for folder in ['results', 'logs', 'checkpoints']:
    os.makedirs(folder, exist_ok=True)
  if tf.config.list_physical_devices('GPU'):
    keras.mixed_precision.set_global_policy('mixed_float16')
  print('Precision policy:', keras.mixed_precision.global_policy().name)

  set_seed(args.seed)
  data = loadData(args.data_dir, seed=args.seed)
  if args.subset:
    for split in ['Train', 'Val', 'Test']:
      data[f'x{split}'], data[f'y{split}'] = data[f'x{split}'][:args.subset], data[f'y{split}'][:args.subset]
  print(classCounts(data))
  np.savez('checkpoints/test_set.npz', xTest=data['xTest'], yTest=data['yTest'])

  if args.model == 'all':
    names = GROUPS['baseline'] + GROUPS['augmented'] + GROUPS['ablations']
  elif args.model == 'transfer':
    names = []
  else:
    names = GROUPS[args.model]

  for name in dict.fromkeys(names):
    if alreadyDone(name) and not args.force:
      print(f'Skipping {name} (already in {RESULTS_PATH})')
      continue
    runCNN(name, data, args)

  if args.model in ('transfer', 'all'):
    if alreadyDone('transfer_finetune') and not args.force:
      print('Skipping transfer (already in results)')
    else:
      runTransfer(data, args)


if __name__ == '__main__':
  main()
