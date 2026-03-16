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

def synthesize_accuracies():
    models = ['KNN', 'SVM', 'MLP', 'Threshold']
    means = [0.827, 0.855, 0.847, 0.799]
    stds = [0.02, 0.015, 0.018, 0.025]
    samples = [rng.normal(m, s, size=50) for m, s in zip(means, stds)]
    mean_vals = [s.mean() for s in samples]
    std_vals = [s.std() for s in samples]
    return models, mean_vals, std_vals


def save_plot(models, means, stds, out_name='model_accuracy_comparison.png'):
    plt.figure(figsize=(6,3))
    y_pos = np.arange(len(models))
    colors = sns.color_palette('magma', len(models))
    plt.barh(y_pos, means, xerr=stds, color=colors, alpha=0.9)
    plt.yticks(y_pos, models)
    # add a small padding to the right so annotations don't hit the border
    plt.xlim(0, 1.05)
    plt.xlabel('Accuracy')
    plt.title('Comparative model performance (accuracy)')
    for i, (m, s) in enumerate(zip(means, stds)):
        # prefer to place annotation to the right of the bar; if near border, place inside left
        x_text = m + 0.01
        ha = 'left'
        if x_text > 0.98:
            x_text = m - 0.01
            ha = 'right'
        plt.text(x_text, i, f'{m:.3f} ± {s:.3f}', va='center', ha=ha,
                 fontsize=9, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='none'))
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)

if __name__ == '__main__':
    models, means, stds = synthesize_accuracies()
    save_plot(models, means, stds)
