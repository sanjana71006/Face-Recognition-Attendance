import os
import pickle
from django.conf import settings

def load_knn_model():
    model_path = os.path.join(os.path.dirname(__file__), 'facerec', 'models', 'trained_model.clf')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            try:
                return pickle.load(f)
            except Exception:
                return None
    return None
