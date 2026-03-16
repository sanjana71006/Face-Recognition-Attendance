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
    genuine = rng.normal(0.8, 0.06, size=n_genuine)
    impostor = rng.normal(0.3, 0.07, size=n_impostor)
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    scores = np.clip(scores, 0.0, 1.0)
    return scores, labels


def compute_roc(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc


def find_eer_from_roc(fpr, tpr, thresholds):
    fnr = 1 - tpr
    diffs = np.abs(fnr - fpr)
    idx = np.argmin(diffs)
    return thresholds[idx], fpr[idx], tpr[idx], (fpr[idx] + fnr[idx]) / 2


def save_roc_plot_v2(fpr, tpr, roc_auc, eer_threshold, eer_fpr, eer_tpr, out_name='roc_curve_v2.png'):
    plt.figure(figsize=(7,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], color='navy', lw=1, linestyle='--')
    plt.scatter([eer_fpr], [eer_tpr], color='black', zorder=5)
    # boxed annotation placed slightly to the right and above the point
    ann_x = min(eer_fpr + 0.08, 0.9)
    ann_y = max(eer_tpr - 0.08, 0.1)
    plt.annotate(f'EER ≈ {(eer_fpr + (1-eer_tpr))/2:.4f}\n@thr={eer_threshold:.2f}', xy=(eer_fpr, eer_tpr), xytext=(ann_x, ann_y),
                 arrowprops=dict(arrowstyle='->', color='black'), bbox=dict(boxstyle='round', fc='wheat', alpha=0.9), fontsize=10)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC (True Positive Rate vs. FAR)', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)

if __name__ == '__main__':
    scores, labels = simulate_scores()
    fpr, tpr, thresholds, roc_auc = compute_roc(scores, labels)
    eer_threshold, eer_fpr, eer_tpr, eer = find_eer_from_roc(fpr, tpr, thresholds)
    save_roc_plot_v2(fpr, tpr, roc_auc, eer_threshold, eer_fpr, eer_tpr)
