import os
import sys
import pickle
from collections import Counter

try:
    import face_recognition
except Exception as e:
    print('MISSING: face_recognition library is not available. Please install it with:')
    print('    pip install face_recognition')
    sys.exit(1)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
DETECTED_DIR = os.path.join(BASE_DIR, 'media', 'detected')
MODEL_PATH = os.path.join(BASE_DIR, 'app', 'facerec', 'models', 'trained_model.clf')
os.makedirs(MEDIA_DIR, exist_ok=True)

# Parameters
DIST_THRESHOLD = 0.5

if not os.path.exists(MODEL_PATH):
    print('Model file not found at', MODEL_PATH)
    sys.exit(1)

with open(MODEL_PATH, 'rb') as f:
    knn_clf = pickle.load(f)

# Collect images
imgs = [f for f in os.listdir(DETECTED_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
imgs.sort()

true_labels = []
pred_labels = []
distances = []
skipped = 0

for fn in imgs:
    path = os.path.join(DETECTED_DIR, fn)
    # parse true label from filename prefix before first underscore
    true_label = fn.split('_')[0]
    try:
        img = face_recognition.load_image_file(path)
        boxes = face_recognition.face_locations(img)
        if len(boxes) == 0:
            skipped += 1
            continue
        # take first face encoding
        encs = face_recognition.face_encodings(img, known_face_locations=boxes)
        if len(encs) == 0:
            skipped += 1
            continue
        enc = encs[0]
        # get nearest neighbor
        distances_nn = knn_clf.kneighbors([enc], n_neighbors=1)
        dist = float(distances_nn[0][0][0])
        pred = knn_clf.predict([enc])[0]
        if dist > DIST_THRESHOLD:
            pred_final = 'unknown'
        else:
            pred_final = pred
        true_labels.append(true_label)
        pred_labels.append(pred_final)
        distances.append(dist)
    except Exception as e:
        print('Error processing', path, e)
        skipped += 1

# If no evaluated images
if len(true_labels) == 0:
    print('No images were evaluated (all skipped)')
    sys.exit(1)

# Prepare labels for confusion matrix: union of true labels and predicted labels (including 'unknown')
labels = sorted(list(set(true_labels) | set(pred_labels)))
cm = confusion_matrix(true_labels, pred_labels, labels=labels)
cm_norm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-9)

# Save confusion matrix plot
plt.figure(figsize=(10,8))
import seaborn as sns
sns.heatmap(cm_norm, xticklabels=labels, yticklabels=labels, annot=False, cmap='Blues')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Measured confusion matrix (row-normalized)')
plt.tight_layout()
out_cm = os.path.join(MEDIA_DIR, 'confusion_matrix_measured.png')
plt.savefig(out_cm, dpi=300)
plt.close()
print('Saved', out_cm)

# Compute accuracy (count exact matches excluding unknown? We'll compute both)
correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)
accuracy_exact = correct / len(true_labels)
# accuracy excluding unknown predictions (i.e., only where model predicted a known label)
non_unknown_idx = [i for i, p in enumerate(pred_labels) if p != 'unknown']
if len(non_unknown_idx) > 0:
    correct_non_unknown = sum(1 for i in non_unknown_idx if true_labels[i] == pred_labels[i])
    accuracy_non_unknown = correct_non_unknown / len(non_unknown_idx)
else:
    accuracy_non_unknown = float('nan')

metrics_path = os.path.join(MEDIA_DIR, 'measured_metrics.txt')
with open(metrics_path, 'w') as mf:
    mf.write(f'total_images_found={len(imgs)}\n')
    mf.write(f'total_evaluated={len(true_labels)}\n')
    mf.write(f'total_skipped={skipped}\n')
    mf.write(f'accuracy_exact={accuracy_exact:.6f}\n')
    mf.write(f'accuracy_non_unknown={accuracy_non_unknown:.6f}\n')
    mf.write(f'distance_threshold={DIST_THRESHOLD}\n')
print('Saved metrics to', metrics_path)

# Save a simple accuracy bar plot
models = ['KNN_measured']
means = [accuracy_exact]
stds = [0]
plt.figure(figsize=(4,2))
plt.bar(models, means, color=['#2b8cbe'])
plt.ylim(0,1)
plt.ylabel('Accuracy')
for i, m in enumerate(means):
    plt.text(i, m + 0.02, f'{m:.3f}', ha='center')
plt.tight_layout()
out_acc = os.path.join(MEDIA_DIR, 'model_accuracy_measured.png')
plt.savefig(out_acc, dpi=300)
plt.close()
print('Saved', out_acc)

# FAR/FRR vs threshold using distances
thresholds = np.linspace(0, 1, 201)
fars = []
frrs = []
for t in thresholds:
    # FAR: fraction of impostor images (true_label != predicted label) that were accepted (dist <= t and pred != 'unknown')
    impostor_mask = [i for i, (tlabel, plabel) in enumerate(zip(true_labels, pred_labels)) if tlabel != plabel]
    if len(impostor_mask) > 0:
        far = sum(1 for i in impostor_mask if distances[i] <= t) / len(impostor_mask)
    else:
        far = 0.0
    # FRR: fraction of genuine images (true_label == predicted label) that were rejected (dist > t or pred=='unknown')
    genuine_mask = [i for i, (tlabel, plabel) in enumerate(zip(true_labels, pred_labels)) if tlabel == plabel]
    if len(genuine_mask) > 0:
        frr = sum(1 for i in genuine_mask if distances[i] > t or pred_labels[i] == 'unknown') / len(genuine_mask)
    else:
        frr = 0.0
    fars.append(far)
    frrs.append(frr)

# find EER
diffs = np.abs(np.array(fars) - np.array(frrs))
eer_idx = int(np.argmin(diffs))
eer_t = thresholds[eer_idx]
eer = (fars[eer_idx] + frrs[eer_idx]) / 2

# Save FAR/FRR plot
plt.figure(figsize=(8,4))
plt.plot(thresholds, fars, label='FAR')
plt.plot(thresholds, frrs, label='FRR')
plt.axvline(eer_t, color='gray', linestyle='--')
plt.scatter([eer_t], [fars[eer_idx]], color='black')
plt.text(eer_t, fars[eer_idx] + 0.02, f'EER≈{eer:.3f}\n@{eer_t:.2f}', ha='center')
plt.xlabel('Distance threshold')
plt.ylabel('Error rate')
plt.legend()
plt.tight_layout()
out_far = os.path.join(MEDIA_DIR, 'far_frr_measured.png')
plt.savefig(out_far, dpi=300)
plt.close()
print('Saved', out_far)

print('\nSummary:')
print('Total images found:', len(imgs))
print('Evaluated images:', len(true_labels))
print('Skipped images:', skipped)
print('Exact accuracy:', accuracy_exact)
print('Accuracy (non-unknown):', accuracy_non_unknown)
print('EER approx:', eer, 'at threshold', eer_t)
