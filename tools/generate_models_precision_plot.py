#!/usr/bin/env python3
"""Generate a horizontal precision-only bar chart from
`media/analysis/models_metrics_summary.csv` and save it as
`media/analysis/models_precision_summary.png`.
"""
import os
import sys
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
CSV_PATH = os.path.join(MEDIA_DIR, 'models_metrics_summary.csv')
OUT_PNG = os.path.join(MEDIA_DIR, 'models_precision_summary.png')

if not os.path.exists(CSV_PATH):
    print('CSV not found:', CSV_PATH)
    sys.exit(1)

models = []
precisions = []
with open(CSV_PATH, 'r', newline='') as cf:
    reader = csv.DictReader(cf)
    for row in reader:
        models.append(row['model'])
        try:
            precisions.append(float(row.get('precision_macro', 'nan')))
        except Exception:
            precisions.append(float('nan'))

if len(models) == 0:
    print('No rows in CSV')
    sys.exit(1)

# Create horizontal bar chart styled like the example
y = np.arange(len(models))
fig, ax = plt.subplots(figsize=(8, max(2, len(models)*0.6)))
colors = plt.get_cmap('plasma')(np.linspace(0.15, 0.85, len(models)))
bars = ax.barh(y, precisions, color=colors, edgecolor='none')
ax.set_yticks(y)
ax.set_yticklabels(models)
ax.invert_yaxis()
ax.set_xlim(0,1)
ax.set_xlabel('Precision (macro)')
ax.set_title('Comparative model performance (precision)')

# Annotate values inside bars (white text)
for i, b in enumerate(bars):
    val = precisions[i]
    if np.isnan(val):
        txt = 'n/a'
    else:
        txt = f'{val:.3f}'
    ax.text(b.get_width() - 0.01, b.get_y() + b.get_height()/2, txt,
            va='center', ha='right', color='white', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
plt.close()
print('Saved', OUT_PNG)
