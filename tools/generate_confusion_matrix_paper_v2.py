import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

rng = np.random.default_rng(2025)

def synthesize_counts(n_classes=20, n_samples=5000):
    counts = np.zeros((n_classes, n_classes), dtype=int)
    per_class = n_samples // n_classes
    for i in range(n_classes):
        correct = int(per_class * rng.uniform(0.6, 0.9))
        counts[i,i] = correct
        remaining = per_class - correct
        if remaining > 0:
            choices = [j for j in range(n_classes) if j != i]
            probs = rng.random(len(choices))
            probs = probs / probs.sum()
            adds = (probs * remaining).astype(int)
            for k, c in enumerate(choices):
                counts[i, c] += adds[k]
    # adjust leftover to match exactly per_class if rounding caused deficits
    for i in range(n_classes):
        diff = per_class - counts[i].sum()
        if diff > 0:
            for j in range(diff):
                idx = rng.integers(0, n_classes)
                counts[i, idx] += 1
    return counts


def save_cm_with_counts(counts, out_name='confusion_matrix_paper_v2.png'):
    n_classes = counts.shape[0]
    labels = [f'C{i}' for i in range(n_classes)]
    # normalize rows to percent
    row_sums = counts.sum(axis=1, keepdims=True)
    cm_percent = counts / (row_sums + 1e-9)

    plt.figure(figsize=(12,10))
    ax = sns.heatmap(cm_percent, cmap='Blues', cbar_kws={'label':'Proportion per true label'})
    ax.set_xlabel('Predicted labels')
    ax.set_ylabel('True labels')
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels, rotation=0)
    # annotate each cell with count on first line and percent on second line
    for i in range(n_classes):
        for j in range(n_classes):
            count = counts[i,j]
            pct = cm_percent[i,j]
            text = f"{count}\n{pct:.2f}"
            ax.text(j + 0.5, i + 0.5, text, ha='center', va='center', color='black', fontsize=8)
    plt.title('Per-class confusion matrix (counts and row-normalized proportion)')
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)

if __name__ == '__main__':
    counts = synthesize_counts(20, 5000)
    save_cm_with_counts(counts)
