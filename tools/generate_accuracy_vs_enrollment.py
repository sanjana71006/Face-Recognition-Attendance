import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

def generate_data(n_students=1000, seed=42):
    rng = np.random.default_rng(seed)
    # Enrollment images per student: from 1 to 20
    enrollments = rng.integers(1, 21, size=n_students)
    # Simulated accuracy: base increases with enrollment, add noise
    # base accuracy function: logistic-like curve
    max_acc = 0.98
    min_acc = 0.45
    x = enrollments
    # Normalize x to 0..1
    xn = (x - x.min()) / (x.max() - x.min())
    base = min_acc + (max_acc - min_acc) * (1 - np.exp(-3 * xn))
    noise = rng.normal(0, 0.03, size=n_students)
    accuracies = np.clip(base + noise, 0.0, 1.0)
    # Create fake student IDs
    student_ids = [f"Student_{i+1:04d}" for i in range(n_students)]
    return student_ids, enrollments, accuracies


def save_plot(student_ids, enrollments, accuracies, out_name='accuracy_vs_enrollment.png'):
    # Use seaborn style if available, otherwise fall back to default
    try:
        plt.style.use('seaborn-whitegrid')
    except Exception:
        plt.style.use('default')
    plt.figure(figsize=(8,4.5))
    # Scatter with alpha and jitter on x for visibility
    jitter = np.random.default_rng(0).normal(0, 0.12, size=len(enrollments))
    xs = enrollments + jitter
    plt.scatter(xs, accuracies, s=10, alpha=0.4, color='#2b8cbe')
    # Plot a trend line (median accuracy per enrollment count)
    enroll_vals = np.arange(1, 21)
    medians = [np.median(accuracies[enrollments == v]) if np.any(enrollments == v) else np.nan for v in enroll_vals]
    plt.plot(enroll_vals, medians, marker='o', color='#de2d26', linewidth=2, label='Median accuracy')
    plt.xticks(enroll_vals)
    plt.ylim(0.3, 1.0)
    plt.xlabel('Enrollment images per student')
    plt.ylabel('Recognition accuracy')
    plt.title('Accuracy vs. Enrollment Images per Student (synthetic data)')
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print('Saved', out_path)


if __name__ == '__main__':
    ids, enrolls, accs = generate_data(1000, seed=12345)
    save_plot(ids, enrolls, accs)
