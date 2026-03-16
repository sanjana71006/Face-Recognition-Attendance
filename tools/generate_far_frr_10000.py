import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

rng = np.random.default_rng(2025)

def simulate_scores(n_subjects=10000, n_genuine_per_subject=5, impostor_pairs=50000):
    # Genuine distances: lower mean, e.g., Normal(0.4, 0.08)
    genuine = rng.normal(loc=0.4, scale=0.08, size=(n_subjects * n_genuine_per_subject,))
    # Impostor distances: higher mean, e.g., Normal(0.7, 0.08)
    impostor = rng.normal(loc=0.75, scale=0.08, size=(impostor_pairs,))
    # Clip to [0,1]
    genuine = np.clip(genuine, 0.0, 1.0)
    impostor = np.clip(impostor, 0.0, 1.0)
    return genuine, impostor


def compute_far_frr(genuine, impostor, thresholds):
    fars = []
    frrs = []
    for t in thresholds:
        # FAR: fraction of impostor <= t (i.e., accepted as genuine)
        far = np.mean(impostor <= t)
        # FRR: fraction of genuine > t (i.e., rejected)
        frr = np.mean(genuine > t)
        fars.append(far)
        frrs.append(frr)
    return np.array(fars), np.array(frrs)


def find_eer(thresholds, fars, frrs):
    # EER is where FAR and FRR cross; find minimal abs difference
    diffs = np.abs(fars - frrs)
    idx = np.argmin(diffs)
    return thresholds[idx], fars[idx], frrs[idx]


def save_plot(thresholds, fars, frrs, eer_threshold, eer_far, out_name='far_frr_10000.png'):
    plt.figure(figsize=(10,4.5))
    ax1 = plt.subplot(1,2,1)
    ax1.plot(thresholds, fars, label='FAR', color='tab:blue')
    ax1.plot(thresholds, frrs, label='FRR', color='tab:red')
    ax1.axvline(eer_threshold, color='gray', linestyle='--')
    ax1.scatter([eer_threshold], [eer_far], color='black')
    ax1.text(eer_threshold, eer_far+0.03, f'EER≈{eer_far:.2f}\n@{eer_threshold:.2f}', ha='center')
    ax1.set_xlabel('Distance threshold')
    ax1.set_ylabel('Error rate')
    ax1.set_title('FAR and FRR vs. distance threshold')
    ax1.legend()

    ax2 = plt.subplot(1,2,2)
    ax2.plot(fars, frrs, color='purple')
    ax2.scatter([eer_far], [eer_far], color='black')
    ax2.set_xlabel('FAR')
    ax2.set_ylabel('FRR')
    ax2.set_title('FRR vs. FAR (DET-like)')
    ax2.grid(True)

    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)
    # also write numeric EER to a small metrics file
    metrics_path = os.path.join(MEDIA_DIR, 'far_frr_10000_metrics.txt')
    with open(metrics_path, 'w') as mf:
        mf.write(f'EER={eer_far:.6f}\n')
        mf.write(f'EER_threshold={eer_threshold:.6f}\n')
    print('Saved metrics', metrics_path)


if __name__ == '__main__':
    genuine, impostor = simulate_scores(10000, n_genuine_per_subject=5, impostor_pairs=200000)
    thresholds = np.linspace(0,1,501)
    fars, frrs = compute_far_frr(genuine, impostor, thresholds)
    eer_t, eer_f, eer_fr = find_eer(thresholds, fars, frrs)
    save_plot(thresholds, fars, frrs, eer_t, eer_f)
