"""Evaluate all trained runs, build ablation tables and plots, and recommend the best model.

Runs without TensorFlow: it reads results/results.csv, logs/*.csv and the saved test-set
predictions (checkpoints/preds_*.npy), so it works on any machine with pandas/matplotlib.

  python -m src.evaluate
"""
import glob
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
RESULTS_PATH = 'results/results.csv'
COLUMNS = ['run', 'params', 'val_macroF1', 'test_macroF1', 'test_acc', 'test_top5', 'latency_ms', 'size_mb']
ABLATIONS = {
  'activation': ('activation', ['relu', 'swish', 'hardswish']),
  'loss': ('loss', ['ce', 'ls', 'focal']),
  'layer': ('residual_se', [False, True]),
}


# Helpers
def toMarkdown(df):
  """DataFrame -> markdown table (no extra dependencies)."""
  def fmt(v):
    if isinstance(v, float):
      return f'{v:.4f}' if abs(v) < 10 else f'{v:.1f}'
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
      return f'{v:,}'
    return str(v)
  lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
  lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
  return '\n'.join(lines)


def loadResults():
  df = pd.read_csv(RESULTS_PATH).drop_duplicates('run', keep='last')
  df['groups'] = df['groups'].fillna('')
  return df


# Ablation tables
def ablationTables(df):
  tables = {}
  for group, (column, order) in ABLATIONS.items():
    sub = df[df['groups'].str.contains(group)].copy()
    sub['_order'] = sub[column].map({v: i for i, v in enumerate(order)})
    tables[group] = sub.sort_values('_order')[[column] + COLUMNS]
  return tables


def plotAblations(tables):
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
  for ax, (group, table) in zip(axes, tables.items()):
    labels = table.iloc[:, 0].astype(str).replace({'True': 'with ResConv+SE', 'False': 'without'})
    x = np.arange(len(table))
    ax.bar(x - 0.2, table['val_macroF1'], 0.4, label='Val')
    ax.bar(x + 0.2, table['test_macroF1'], 0.4, label='Test')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    low = min(table['val_macroF1'].min(), table['test_macroF1'].min())
    ax.set_ylim(max(0, low - 0.05), None)
    ax.set_title(f'{group.capitalize()} ablation')
    ax.set_ylabel('Macro-F1')
    ax.grid(axis='y', alpha=0.3)
  axes[0].legend()
  plt.tight_layout()
  plt.savefig('results/ablations.png', dpi=120)
  plt.close()


# Accuracy / latency / size
def plotTradeoff(df):
  plt.figure(figsize=(8, 5))
  plt.scatter(df['latency_ms'], df['test_macroF1'], s=df['size_mb'] * 15, alpha=0.6)
  for _, r in df.iterrows():
    plt.annotate(r['run'], (r['latency_ms'], r['test_macroF1']), fontsize=7,
                 xytext=(4, 4), textcoords='offset points')
  plt.xlabel('Latency per image (ms, batch of 1)')
  plt.ylabel('Test macro-F1')
  plt.title('Accuracy vs latency (marker size = model size)')
  plt.grid(alpha=0.3)
  plt.tight_layout()
  plt.savefig('results/tradeoff.png', dpi=120)
  plt.close()


# Training curves
def plotCurves(df):
  fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
  for name in df['run']:
    path = f'logs/{name}.csv'
    if not os.path.exists(path):
      continue
    log = pd.read_csv(path)
    axes[0].plot(log['val_macroF1'], label=name)
    axes[1].plot(log['val_loss'], label=name)
  axes[0].set_title('Validation macro-F1')
  axes[1].set_title('Validation loss')
  for ax in axes:
    ax.set_xlabel('Epoch')
    ax.grid(alpha=0.3)
  axes[0].legend(fontsize=7)
  plt.tight_layout()
  plt.savefig('results/curves.png', dpi=120)
  plt.close()


# Error analysis
def errorAnalysis(bestName):
  test = np.load('checkpoints/test_set.npz')
  xTest, yTest = test['xTest'], test['yTest']
  logits = np.load(f'checkpoints/preds_{bestName}.npy').astype('float64')
  yPred = logits.argmax(1)
  probs = np.exp(logits - logits.max(1, keepdims=True))
  probs /= probs.sum(1, keepdims=True)

  labels = list(range(len(CLASS_NAMES)))
  cm = confusion_matrix(yTest, yPred, labels=labels)
  cmNorm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
  plt.figure(figsize=(8, 6.5))
  sns.heatmap(cmNorm, annot=True, fmt='.2f', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
  plt.title(f'{bestName}: test confusion matrix (row-normalized)')
  plt.xlabel('Predicted')
  plt.ylabel('True')
  plt.tight_layout()
  plt.savefig('results/confusion_matrix.png', dpi=120)
  plt.close()

  perClass = pd.DataFrame({
    'class': CLASS_NAMES,
    'precision': precision_score(yTest, yPred, labels=labels, average=None, zero_division=0),
    'recall': recall_score(yTest, yPred, labels=labels, average=None, zero_division=0),
    'f1': f1_score(yTest, yPred, labels=labels, average=None, zero_division=0),
    'support': cm.sum(1),
  })
  perClass.to_csv('results/per_class_f1.csv', index=False)

  offDiag = cm.copy()
  np.fill_diagonal(offDiag, 0)
  pairs = sorted(((offDiag[i, j], CLASS_NAMES[i], CLASS_NAMES[j])
                  for i in labels for j in labels if offDiag[i, j] > 0), reverse=True)[:5]
  confusions = pd.DataFrame(pairs, columns=['count', 'true', 'predicted'])

  wrong = np.where(yPred != yTest)[0]
  rng = np.random.default_rng(0)
  shown = rng.choice(wrong, size=min(18, len(wrong)), replace=False) if len(wrong) else []
  plt.figure(figsize=(12, 6.5))
  for k, idx in enumerate(shown):
    plt.subplot(3, 6, k + 1)
    plt.imshow(xTest[idx].squeeze(), cmap='gray')
    plt.title(f'T:{CLASS_NAMES[yTest[idx]]}\nP:{CLASS_NAMES[yPred[idx]]} ({probs[idx].max():.2f})', fontsize=8)
    plt.axis('off')
  plt.suptitle(f'{bestName}: misclassified test faces (true, predicted, confidence)')
  plt.tight_layout()
  plt.savefig('results/misclassified.png', dpi=120)
  plt.close()
  return perClass, confusions


# Recommendation
def recommend(df):
  """Best by validation macro-F1, plus the fastest model within 0.01 of it (on-device pick)."""
  best = df.loc[df['val_macroF1'].idxmax()]
  close = df[df['val_macroF1'] >= best['val_macroF1'] - 0.01]
  onDevice = close.loc[close['latency_ms'].idxmin()]
  return best, onDevice


def main():
  os.makedirs('results', exist_ok=True)
  df = loadResults()
  tables = ablationTables(df)
  plotAblations(tables)
  plotTradeoff(df)
  plotCurves(df)
  best, onDevice = recommend(df)
  perClass, confusions = errorAnalysis(best['run'])
  if os.path.exists(f'checkpoints/{best["run"]}.keras'):
    shutil.copy(f'checkpoints/{best["run"]}.keras', 'checkpoints/best_model.keras')

  mainTable = df[~df['run'].str.startswith('abl_')][COLUMNS]
  sections = ['# Results summary', '', '## All main models', '', toMarkdown(mainTable), '']
  for group, table in tables.items():
    sections += [f'## {group.capitalize()} ablation', '', toMarkdown(table), '']
  sections += ['## Per-class metrics (best model, test)', '', toMarkdown(perClass), '',
               '## Most frequent confusions (best model, test)', '', toMarkdown(confusions), '',
               '## Recommendation', '',
               f"- Best by validation macro-F1: **{best['run']}** (val {best['val_macroF1']:.4f}, "
               f"test {best['test_macroF1']:.4f}, {best['latency_ms']:.2f} ms, {best['size_mb']:.1f} MB)",
               f"- Fastest within 0.01 val macro-F1 of the best (on-device pick): **{onDevice['run']}** "
               f"(val {onDevice['val_macroF1']:.4f}, test {onDevice['test_macroF1']:.4f}, "
               f"{onDevice['latency_ms']:.2f} ms, {onDevice['size_mb']:.1f} MB)", '']
  summary = '\n'.join(sections)
  with open('results/summary.md', 'w') as f:
    f.write(summary)
  print(summary)


if __name__ == '__main__':
  main()
