import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

rng = np.random.default_rng(123)

def synthesize_data(n_students=1000, n_classes=50):
    # Each student has an enrollment count 1..20
    enrollments = rng.integers(1, 21, size=n_students)
    # True labels: many students per class; create n_classes labels
    labels = np.arange(n_classes)
    y_true = rng.choice(labels, size=n_students)
    # Simulate predictions for a few models with better performance for higher enrollment
    def make_preds(base_acc):
        y_pred = np.copy(y_true)
        for i in range(n_students):
            p_correct = base_acc + 0.02 * (enrollments[i] - 5) / 15  # slight boost with more enrollment
            if rng.random() > p_correct:
                # pick a wrong class
                choices = np.delete(labels, y_true[i])
                y_pred[i] = rng.choice(choices)
        return y_pred

    preds = {
        'KNN': make_preds(0.80),
        'SVM': make_preds(0.83),
        'MLP': make_preds(0.84),
        'Threshold': make_preds(0.78)
    }
    return enrollments, y_true, preds


def save_accuracy_vs_enrollment(enrollments, y_true, preds):
    # Compute accuracy per student for the chosen model (use KNN here)
    accs = (preds['KNN'] == y_true).astype(float)
    plt.figure(figsize=(8,4.5))
    jitter = rng.normal(0, 0.12, size=len(enrollments))
    xs = enrollments + jitter
    plt.scatter(xs, accs, s=10, alpha=0.5, color='#2b8cbe')
    enroll_vals = np.arange(1,21)
    medians = [np.median(accs[enrollments==v]) if np.any(enrollments==v) else np.nan for v in enroll_vals]
    plt.plot(enroll_vals, medians, marker='o', color='#de2d26', linewidth=2, label='Median accuracy')
    plt.xticks(enroll_vals)
    plt.ylim(-0.05,1.05)
    plt.xlabel('Enrollment images per student')
    plt.ylabel('Recognition accuracy (per student, binary)')
    plt.title('Accuracy vs. Enrollment Images per Student (synthetic)')
    plt.legend()
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'accuracy_vs_enrollment_full.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)


def save_histogram_enrollment(enrollments):
    plt.figure(figsize=(6,3))
    sns.countplot(enrollments, palette='viridis')
    plt.xlabel('Enrollment images per student')
    plt.ylabel('Count of students')
    plt.title('Distribution of Enrollment Images (synthetic)')
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'enrollment_distribution.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)


def save_model_comparison(y_true, preds):
    models = list(preds.keys())
    accs = [accuracy_score(y_true, preds[m]) for m in models]
    plt.figure(figsize=(6,3))
    sns.barplot(x=accs, y=models, palette='magma')
    plt.xlabel('Accuracy')
    plt.title('Model comparison (accuracy)')
    plt.xlim(0,1)
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'model_comparison_full.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)
    return dict(zip(models, accs))


def save_confusion_matrix(y_true, y_pred, n_display=10):
    # Use a subset of classes for clarity
    classes = np.unique(y_true)
    sel = classes[:n_display]
    mask = np.isin(y_true, sel)
    cm = confusion_matrix(y_true[mask], y_pred[mask], labels=sel)
    cmn = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
    plt.figure(figsize=(8,6))
    sns.heatmap(cmn, xticklabels=sel, yticklabels=sel, annot=True, fmt='.2f', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion matrix (subset of classes)')
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'confusion_matrix_subset.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)


def save_roc_macro(y_true, y_score=None, n_classes=50):
    # Create a fake probabilistic score for one-vs-rest on MLP model
    # Convert y_true into one-hot
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    # create scores: slightly higher for true class
    scores = rng.normal(0.1, 0.05, size=(len(y_true), n_classes))
    for i in range(len(y_true)):
        scores[i, y_true[i]] += 0.6
    # compute micro-average ROC
    fpr, tpr, _ = roc_curve(y_bin.ravel(), scores.ravel())
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0,1],[0,1], color='navy', lw=1, linestyle='--')
    plt.xlim([0.0,1.0])
    plt.ylim([0.0,1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (micro-avg)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'roc_micro_full.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)


def save_training_curves():
    epochs = np.arange(1, 21)
    train = 0.5 + 0.45 * (1 - np.exp(-0.2 * epochs)) + rng.normal(0, 0.01, len(epochs))
    val = train - rng.uniform(0.01, 0.03, len(epochs))
    plt.figure(figsize=(8,4))
    plt.plot(epochs, train, label='train_acc')
    plt.plot(epochs, val, label='val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy (synthetic)')
    plt.legend()
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, 'training_curves_full.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)


def write_metrics_summary(metrics, out_name='metrics_summary.txt'):
    out_path = os.path.join(MEDIA_DIR, out_name)
    with open(out_path, 'w') as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print('Saved', out_path)


if __name__ == '__main__':
    enrollments, y_true, preds = synthesize_data(1000, n_classes=50)
    save_accuracy_vs_enrollment(enrollments, y_true, preds)
    save_histogram_enrollment(enrollments)
    metrics = save_model_comparison(y_true, preds)
    # pick MLP for confusion matrix example
    save_confusion_matrix(y_true, preds['MLP'], n_display=12)
    save_roc_macro(y_true, n_classes=50)
    save_training_curves()
    write_metrics_summary(metrics)
