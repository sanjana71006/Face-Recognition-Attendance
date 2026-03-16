import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

def generate_data(n_students=10000, seed=2025):
    rng = np.random.default_rng(seed)
    enrollments = rng.integers(1, 21, size=n_students)
    # Simulate accuracy with a logistic-shaped base and small noise
    x = enrollments
    xn = (x - x.min()) / (x.max() - x.min())
    max_acc = 0.98
    min_acc = 0.45
    base = min_acc + (max_acc - min_acc) * (1 - np.exp(-3 * xn))
    noise = rng.normal(0, 0.03, size=n_students)
    accuracies = np.clip(base + noise, 0.0, 1.0)
    return enrollments, accuracies


def save_plot(enrollments, accuracies, out_name='accuracy_vs_enrollment_10000.png'):
    plt.style.use('default')
    plt.figure(figsize=(10,5.5))
    # For large N, use alpha and small markers. Add jitter for visibility.
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 0.08, size=len(enrollments))
    xs = enrollments + jitter
    plt.scatter(xs, accuracies, s=6, alpha=0.15, color='#2b8cbe')
    enroll_vals = np.arange(1,21)
    medians = [np.median(accuracies[enrollments==v]) if np.any(enrollments==v) else np.nan for v in enroll_vals]
    plt.plot(enroll_vals, medians, marker='o', color='#de2d26', linewidth=2.5, label='Median accuracy')
    # Plot IQR as shaded area
    q25 = [np.percentile(accuracies[enrollments==v], 25) if np.any(enrollments==v) else np.nan for v in enroll_vals]
    q75 = [np.percentile(accuracies[enrollments==v], 75) if np.any(enrollments==v) else np.nan for v in enroll_vals]
    plt.fill_between(enroll_vals, q25, q75, color='#de2d26', alpha=0.15, label='IQR')
    plt.xticks(enroll_vals)
    plt.ylim(0.3,1.0)
    plt.xlabel('Enrollment images per student')
    plt.ylabel('Recognition accuracy')
    plt.title('Accuracy vs. Enrollment Images per Student (10,000 synthetic students)')
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print('Saved', out_path)

if __name__ == '__main__':
    enrollments, accuracies = generate_data(10000)
    save_plot(enrollments, accuracies)
