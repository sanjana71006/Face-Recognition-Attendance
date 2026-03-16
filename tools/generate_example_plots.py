import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

def save_attendance_bar():
    students = [f'Student_{i}' for i in range(1,8)]
    counts = np.random.randint(1,6,size=len(students))
    plt.figure(figsize=(8,4))
    sns.barplot(x=counts, y=students, palette='viridis')
    plt.xlabel('Detections')
    plt.title('Attendance detections per student (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'attendance_by_student_example.png'), dpi=150)
    plt.close()

def save_session_pie():
    labels = ['Morning','Afternoon']
    vals = [np.random.randint(1,10), np.random.randint(1,5)]
    plt.figure(figsize=(4,4))
    plt.pie(vals, labels=labels, autopct='%1.1f%%', colors=['#66c2a5','#fc8d62'])
    plt.title('Session distribution (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'session_distribution_example.png'), dpi=150)
    plt.close()

def save_heatmap():
    students = [f'Student_{i}' for i in range(1,8)]
    hours = list(range(8,18))
    data = np.random.poisson(1.0, (len(students), len(hours)))
    plt.figure(figsize=(10, max(3, len(students)*0.4)))
    sns.heatmap(data, xticklabels=hours, yticklabels=students, cmap='YlGnBu')
    plt.xlabel('Hour of day')
    plt.ylabel('Student')
    plt.title('Detections heatmap (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'detections_heatmap_example.png'), dpi=150)
    plt.close()

def save_model_comparison():
    models = ['KNN','SVM','MLP','Threshold']
    accs = [0.92,0.89,0.90,0.87]
    plt.figure(figsize=(6,3))
    sns.barplot(x=accs, y=models, palette='magma')
    plt.xlabel('Top-1 Accuracy')
    plt.title('Model Comparison (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'model_comparison_example.png'), dpi=150)
    plt.close()

def save_training_curves():
    epochs = list(range(1,21))
    train_acc = np.linspace(0.5,0.9,20)
    val_acc = train_acc - np.random.uniform(0.01,0.05,20)
    plt.figure(figsize=(8,4))
    plt.plot(epochs, train_acc, label='train_acc')
    plt.plot(epochs, val_acc, label='val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy (example)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'training_curves_example.png'), dpi=150)
    plt.close()

def save_roc():
    fpr = [0.0, 0.1, 0.2, 0.35, 0.6, 1.0]
    tpr = [0.0, 0.5, 0.7, 0.85, 0.93, 1.0]
    plt.figure(figsize=(4,4))
    plt.plot(fpr, tpr, marker='o')
    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'roc_example.png'), dpi=150)
    plt.close()

def save_confusion_matrix():
    labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
    y_true = np.random.choice(labels, 200)
    y_pred = [np.random.choice(labels) if np.random.rand()>0.8 else yt for yt in y_true]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8,6))
    sns.heatmap(cm_norm, xticklabels=labels, yticklabels=labels, annot=True, fmt='.2f', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (example)')
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA_DIR,'confusion_matrix_example.png'), dpi=150)
    plt.close()

if __name__ == '__main__':
    save_attendance_bar()
    save_session_pie()
    save_heatmap()
    save_model_comparison()
    save_training_curves()
    save_roc()
    save_confusion_matrix()
    print('Example plots generated in', MEDIA_DIR)
