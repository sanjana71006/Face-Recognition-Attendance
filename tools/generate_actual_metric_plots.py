#!/usr/bin/env python3
"""Generate four separate plots (accuracy, precision, recall, f1)
from the actual measured CSV at `media/analysis/models_metrics_summary.csv`.
Each metric is saved as its own horizontal bar chart PNG for all models.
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

def save_metric_plot(vals, title, xlabel, out_name, cmap='plasma'):
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, max(2, len(models)*0.6)))
    colors = plt.get_cmap(cmap)(np.linspace(0.15, 0.85, len(models)))
    bars = ax.barh(y, vals, color=colors, edgecolor='none')
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlim(0,1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for i, b in enumerate(bars):
        val = vals[i]
        txt = f'{val:.3f}' if not np.isnan(val) else 'n/a'
        ax.text(b.get_width() - 0.01, b.get_y() + b.get_height()/2, txt,
                va='center', ha='right', color='white', fontweight='bold', fontsize=10)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print('Saved', out_path)

save_metric_plot(accuracies, 'Comparative model performance (accuracy)', 'Accuracy', 'models_accuracy_actual.png', cmap='plasma')
save_metric_plot(precisions, 'Comparative model performance (precision)', 'Precision (macro)', 'models_precision_actual.png', cmap='magma')
save_metric_plot(recalls, 'Comparative model performance (recall)', 'Recall (macro)', 'models_recall_actual.png', cmap='cividis')
save_metric_plot(f1s, 'Comparative model performance (F1)', 'F1 (macro)', 'models_f1_actual.png', cmap='viridis')
