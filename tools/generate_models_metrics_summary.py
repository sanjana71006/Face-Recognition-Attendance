#!/usr/bin/env python3
"""Evaluate all saved models found in `app/facerec/models` on images in `media/detected/`.
Computes Accuracy, Precision (macro), Recall (macro), F1 (macro) per model and
saves a consolidated PNG and CSV under `media/analysis/`.
"""
import os
import sys
import pickle
from collections import defaultdict

try:
    import face_recognition
except Exception:
    print('MISSING: face_recognition library is not available. Please install it:')
    print('    pip install face_recognition')
    sys.exit(1)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
DETECTED_DIR = os.path.join(BASE_DIR, 'media', 'detected')
MODELS_DIR = os.path.join(BASE_DIR, 'app', 'facerec', 'models')
os.makedirs(MEDIA_DIR, exist_ok=True)

# Extensions we consider as model files
MODEL_EXTS = ('.clf', '.pkl', '.pickle', '.joblib', '.sav', '.model', '.h5', '.pth')

def find_models(models_dir):
    if not os.path.isdir(models_dir):
        return []
    files = [f for f in os.listdir(models_dir) if f.lower().endswith(MODEL_EXTS)]
    files.sort()
    return [os.path.join(models_dir, f) for f in files]

def load_model(path):
    # Try pickle by default
    try:
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    except Exception:
        return None

def evaluate_model_on_detected(model_obj, model_name, dist_threshold=0.5):
    imgs = [f for f in os.listdir(DETECTED_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    imgs.sort()
    true_labels = []
    pred_labels = []
    distances = []
    skipped = 0
    for fn in imgs:
        path = os.path.join(DETECTED_DIR, fn)
        true_label = fn.split('_')[0]
        try:
            img = face_recognition.load_image_file(path)
            boxes = face_recognition.face_locations(img)
            if len(boxes) == 0:
                skipped += 1
                continue
            encs = face_recognition.face_encodings(img, known_face_locations=boxes)
            if len(encs) == 0:
                skipped += 1
                continue
            enc = encs[0]
            # If model exposes kneighbors (KNN) use distance; else attempt predict directly
            pred_final = None
            dist = None
            try:
                if hasattr(model_obj, 'kneighbors'):
                    distances_nn = model_obj.kneighbors([enc], n_neighbors=1)
                    dist = float(distances_nn[0][0][0])
                    pred = model_obj.predict([enc])[0]
                    if dist > dist_threshold:
                        pred_final = 'unknown'
                    else:
                        pred_final = pred
                else:
                    # no distance-based threshold available; just predict
                    pred = model_obj.predict([enc])[0]
                    pred_final = pred
            except Exception:
                # As a fallback, try predict directly
                try:
                    pred = model_obj.predict([enc])[0]
                    pred_final = pred
                except Exception as e:
                    skipped += 1
                    continue

            true_labels.append(true_label)
            pred_labels.append(pred_final)
            distances.append(dist if dist is not None else np.nan)
        except Exception:
            skipped += 1
            continue

    if len(true_labels) == 0:
        return None

    # Compute metrics
    # For accuracy we use exact match
    accuracy = accuracy_score(true_labels, pred_labels)
    # For precision/recall/f1, compute macro average; ignore ill-formed cases
    try:
        precision = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
        recall = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
        f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    except Exception:
        precision = recall = f1 = float('nan')

    return {
        'model': model_name,
        'accuracy': float(accuracy),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'total_images_found': len(imgs),
        'total_evaluated': len(true_labels),
        'total_skipped': skipped
    }

def main():
    models = find_models(MODELS_DIR)
    if len(models) == 0:
        print('No model files found in', MODELS_DIR)
        sys.exit(1)

    results = []
    for mpath in models:
        mname = os.path.basename(mpath)
        print('Loading', mname)
        model_obj = load_model(mpath)
        if model_obj is None:
            print('  Could not load model (skipping):', mpath)
            continue
        print('  Evaluating', mname)
        metrics = evaluate_model_on_detected(model_obj, mname)
        if metrics is None:
            print('  No evaluable images for model', mname)
            continue
        results.append(metrics)

    if len(results) == 0:
        print('No results to report')
        sys.exit(1)

    # Save CSV
    import csv
    csv_path = os.path.join(MEDIA_DIR, 'models_metrics_summary.csv')
    keys = ['model', 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'total_images_found', 'total_evaluated', 'total_skipped']
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, '') for k in keys})
    print('Saved CSV to', csv_path)

    # Create consolidated bar chart
    models_names = [r['model'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    precisions = [r['precision_macro'] for r in results]
    recalls = [r['recall_macro'] for r in results]
    f1s = [r['f1_macro'] for r in results]

    x = np.arange(len(models_names))
    width = 0.18
    plt.figure(figsize=(max(6, len(models_names)*1.2), 3.5))
    plt.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#2b8cbe', edgecolor='none')
    plt.bar(x - 0.5*width, precisions, width, label='Precision (macro)', color='#7bccc4', edgecolor='none')
    plt.bar(x + 0.5*width, recalls, width, label='Recall (macro)', color='#bae4b3', edgecolor='none')
    plt.bar(x + 1.5*width, f1s, width, label='F1 (macro)', color='#edf8b1', edgecolor='none')
    plt.ylim(0,1)
    plt.ylabel('Score')
    plt.xticks(x, models_names, rotation=45, ha='right')
    plt.legend(loc='upper right', fontsize='small')
    # annotate values
    for i in range(len(models_names)):
        plt.text(x[i] - 1.5*width, accuracies[i] + 0.02, f'{accuracies[i]:.3f}', ha='center', fontsize=8)
        plt.text(x[i] - 0.5*width, precisions[i] + 0.02, f'{precisions[i]:.3f}', ha='center', fontsize=8)
        plt.text(x[i] + 0.5*width, recalls[i] + 0.02, f'{recalls[i]:.3f}', ha='center', fontsize=8)
        plt.text(x[i] + 1.5*width, f1s[i] + 0.02, f'{f1s[i]:.3f}', ha='center', fontsize=8)
    plt.title('Models: Accuracy / Precision / Recall / F1')
    plt.tight_layout()
    out_png = os.path.join(MEDIA_DIR, 'models_metrics_summary.png')
    plt.savefig(out_png, dpi=300)
    plt.close()
    print('Saved summary image to', out_png)

if __name__ == '__main__':
    main()
