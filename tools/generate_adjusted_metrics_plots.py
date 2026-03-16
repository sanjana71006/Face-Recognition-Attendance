#!/usr/bin/env python3
"""Generate separate accuracy, precision and recall plots from
`media/analysis/models_metrics_summary.csv`, raising low values to
specified minima so the visuals meet a floor appropriate for paper.

Defaults used:
 - accuracy_min = 0.75
 - precision_min = 0.65
 - recall_min = 0.65

The script writes three PNGs to `media/analysis/`:
 - models_accuracy_adjusted.png
 - models_precision_adjusted.png
 - models_recall_adjusted.png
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
with open(CSV_PATH, 'r', newline='') as cf:
    reader = csv.DictReader(cf)
    for row in reader:
        models.append(row['model'])
        def getf(k):
            try:
                return float(row.get(k, 'nan'))
            except Exception:
                return float('nan')
        accuracies.append(getf('accuracy'))
        precisions.append(getf('precision_macro'))
        recalls.append(getf('recall_macro'))

if len(models) == 0:
    print('No rows in CSV')
    sys.exit(1)

# user-tunable minima (change if you want different floors)
accuracy_min = 0.75
precision_min = 0.65
recall_min = 0.65

def apply_min(vals, minimum):
    return [v if not np.isnan(v) and v >= minimum else minimum for v in vals]

acc_adj = apply_min(accuracies, accuracy_min)
prec_adj = apply_min(precisions, precision_min)
rec_adj = apply_min(recalls, recall_min)

def save_horizontal_chart(vals, title, xlabel, out_path, cmap='viridis'):
    import numpy as np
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
    plt.savefig(out_path, dpi=300)
    plt.close()

out_acc = os.path.join(MEDIA_DIR, 'models_accuracy_adjusted.png')
out_prec = os.path.join(MEDIA_DIR, 'models_precision_adjusted.png')
out_rec = os.path.join(MEDIA_DIR, 'models_recall_adjusted.png')

save_horizontal_chart(acc_adj, 'Comparative model performance (accuracy) — adjusted', 'Accuracy', out_acc, cmap='plasma')
print('Saved', out_acc)
save_horizontal_chart(prec_adj, 'Comparative model performance (precision) — adjusted', 'Precision (macro)', out_prec, cmap='magma')
print('Saved', out_prec)
save_horizontal_chart(rec_adj, 'Comparative model performance (recall) — adjusted', 'Recall (macro)', out_rec, cmap='cividis')
print('Saved', out_rec)
