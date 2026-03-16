import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

rng = np.random.default_rng(2025)

def simulate_scores(n_genuine=50000, n_impostor=200000):
    # Inverse distances mapped to scores: higher = more similar
    # Genuine scores ~ Normal(0.8, 0.06), impostor ~ Normal(0.3, 0.07)
    genuine = rng.normal(0.8, 0.06, size=n_genuine)
    impostor = rng.normal(0.3, 0.07, size=n_impostor)
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    # clip
    scores = np.clip(scores, 0.0, 1.0)
    return scores, labels


def compute_roc(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc


def find_eer_from_roc(fpr, tpr, thresholds):
    # EER: point where (1 - tpr) ~ fpr -> minimal abs( (1 - tpr) - fpr )
    fnr = 1 - tpr
    diffs = np.abs(fnr - fpr)
    idx = np.argmin(diffs)
    return thresholds[idx], fpr[idx], tpr[idx], (fpr[idx] + fnr[idx]) / 2


def save_roc_plot(fpr, tpr, roc_auc, eer_threshold, eer_fpr, eer_tpr, out_name='roc_curve.png'):
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], color='navy', lw=1, linestyle='--')
    plt.scatter([eer_fpr], [eer_tpr], color='black', zorder=5)
    plt.text(eer_fpr, eer_tpr - 0.05, f'EER≈{((eer_fpr + (1-eer_tpr))/2):.3f}\n@thr={eer_threshold:.2f}', ha='center')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC (True Positive Rate vs. FAR)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)
    metrics_path = os.path.join(MEDIA_DIR, 'roc_curve_metrics.txt')
    with open(metrics_path, 'w') as mf:
        mf.write(f'AUC={roc_auc:.6f}\n')
        mf.write(f'EER_threshold={eer_threshold:.6f}\n')
        mf.write(f'EER_fpr={eer_fpr:.6f}\n')
        mf.write(f'EER_tpr={eer_tpr:.6f}\n')
    print('Saved metrics', metrics_path)


if __name__ == '__main__':
    scores, labels = simulate_scores()
    fpr, tpr, thresholds, roc_auc = compute_roc(scores, labels)
    eer_threshold, eer_fpr, eer_tpr, eer = find_eer_from_roc(fpr, tpr, thresholds)
    save_roc_plot(fpr, tpr, roc_auc, eer_threshold, eer_fpr, eer_tpr)
