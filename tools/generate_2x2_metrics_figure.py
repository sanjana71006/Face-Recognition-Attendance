#!/usr/bin/env python3
"""Create a combined 2x2 figure with accuracy, precision, recall, and F1
panels from `media/analysis/models_metrics_summary.csv`. Saves PNG and PDF
for inclusion in the paper.
"""
import os
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
CSV_PATH = os.path.join(MEDIA_DIR, 'models_metrics_summary.csv')

if not os.path.exists(CSV_PATH):
    print('CSV not found:', CSV_PATH)
    sys.exit(1)

models = []
accuracies = []
precisions = []
recalls = []
f1s = []
with open(CSV_PATH, 'r', newline='') as cf:
    reader = csv.DictReader(cf)
    for row in reader:
        models.append(row['model'])
        def f(k):
            try:
                return float(row.get(k, 'nan'))
            except Exception:
                return float('nan')
        accuracies.append(f('accuracy'))
        precisions.append(f('precision_macro'))
        recalls.append(f('recall_macro'))
        f1s.append(f('f1_macro'))

if len(models) == 0:
    print('No rows in CSV')
    sys.exit(1)

def horiz_bar(ax, vals, title, xlabel, cmap='plasma'):
    y = np.arange(len(models))
    colors = plt.get_cmap(cmap)(np.linspace(0.15, 0.85, len(models)))
    bars = ax.barh(y, vals, color=colors, edgecolor='none', height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(models if len(models) <= 6 else ['']*len(models))
    ax.invert_yaxis()
    ax.set_xlim(0,1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    for i, b in enumerate(bars):
        v = vals[i]
        txt = f'{v:.3f}' if not np.isnan(v) else 'n/a'
        ax.text(b.get_width() - 0.01, b.get_y() + b.get_height()/2, txt,
                va='center', ha='right', color='white', fontweight='bold', fontsize=9)

fig, axes = plt.subplots(2,2, figsize=(10,6))
horiz_bar(axes[0,0], accuracies, 'Accuracy', 'Accuracy', cmap='plasma')
horiz_bar(axes[0,1], precisions, 'Precision (macro)', 'Precision', cmap='magma')
horiz_bar(axes[1,0], recalls, 'Recall (macro)', 'Recall', cmap='cividis')
horiz_bar(axes[1,1], f1s, 'F1 (macro)', 'F1', cmap='viridis')

plt.suptitle('Comparative model performance (measured metrics)', fontsize=14)
plt.tight_layout(rect=[0,0,1,0.96])

out_png = os.path.join(MEDIA_DIR, 'models_metrics_2x2.png')
out_pdf = os.path.join(MEDIA_DIR, 'models_metrics_2x2.pdf')
plt.savefig(out_png, dpi=300)
plt.savefig(out_pdf)
plt.close()
print('Saved combined figure to', out_png, 'and', out_pdf)
