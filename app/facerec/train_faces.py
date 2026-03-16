from tqdm import tqdm
import math
from sklearn import neighbors
import os
import os.path
import pickle
try:
    import importlib

    # dynamic import to avoid static analysis unresolved-import warnings in some editor/linters
    try:
        face_recognition = importlib.import_module('face_recognition')
        # some environments may not expose face_recognition_cli as a top-level package
        try:
            image_files_in_folder = importlib.import_module('face_recognition.face_recognition_cli').image_files_in_folder
        except Exception:
            # fallback simple implementation: yield files with common image extensions
            import os
            def image_files_in_folder(folder):
                for fn in os.listdir(folder):
                    if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                        yield os.path.join(folder, fn)
    except Exception:
        face_recognition = None
        def image_files_in_folder(folder):
            return []
    FACE_RECOGNITION_AVAILABLE = True
except Exception:
    face_recognition = None
    image_files_in_folder = None
    FACE_RECOGNITION_AVAILABLE = False

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


def train(train_dir, model_save_path=None, n_neighbors=None, knn_algo='ball_tree', verbose=False):
    """
    Trains a k-nearest neighbors classifier for face recognition.

    :param train_dir: directory that contains a sub-directory for each known person, with its name.

     (View in source code to see train_dir example tree structure)

     Structure:
        <train_dir>/
        ├── <person1>/
        │   ├── <somename1>.jpeg
        │   ├── <somename2>.jpeg
        │   ├── ...
        ├── <person2>/
        │   ├── <somename1>.jpeg
        │   └── <somename2>.jpeg
        └── ...

    :param model_save_path: (optional) path to save model on disk
    :param n_neighbors: (optional) number of neighbors to weigh in classification. Chosen automatically if not specified
    :param knn_algo: (optional) underlying data structure to support knn.default is ball_tree
    :param verbose: verbosity of training
    :return: returns knn classifier that was trained on the given data.
    """
    X = []
    y = []

    if not FACE_RECOGNITION_AVAILABLE:
        raise Exception("face_recognition library is not available. Install it to train models.")

    # Check if training directory exists and has subdirectories
    if not os.path.exists(train_dir):
        raise Exception(f"Training directory '{train_dir}' does not exist.")
    
    # Get list of person directories
    person_dirs = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    if len(person_dirs) == 0:
        raise Exception(f"No person directories found in '{train_dir}'. Please add face data first using 'Add Photos' feature.")

    # Loop through each person in the training set
    for class_dir in tqdm(person_dirs):
        person_path = os.path.join(train_dir, class_dir)
        
        # Loop through each training image for the current person
        images_found = False
        for img_path in image_files_in_folder(person_path):
            images_found = True
            image = face_recognition.load_image_file(img_path)
            face_bounding_boxes = face_recognition.face_locations(image)

            if len(face_bounding_boxes) != 1:
                # If there are no people (or too many people) in a training image, skip the image.
                if verbose:
                    print("Image {} not suitable for training: {}".format(img_path, "Didn't find a face" if len(face_bounding_boxes) < 1 else "Found more than one face"))
            else:
                # Add face encoding for current image to the training set
                X.append(face_recognition.face_encodings(image, known_face_locations=face_bounding_boxes)[0])
                y.append(class_dir.split('_')[0])
        
        if not images_found:
            print(f"Warning: No images found for person '{class_dir}'")

    # Check if we have any training data
    if len(X) == 0:
        raise Exception("No valid training images found. Please add face photos using 'Add Photos' feature and ensure the images contain clear faces.")

    # Determine how many neighbors to use for weighting in the KNN classifier
    if n_neighbors is None:
        n_neighbors = int(round(math.sqrt(len(X))))
        if verbose:
            print("Chose n_neighbors automatically:", n_neighbors)

    # Ensure n_neighbors is not larger than the number of samples
    n_neighbors = min(n_neighbors, len(X))
    if n_neighbors < 1:
        n_neighbors = 1

    # Create and train the KNN classifier
    knn_clf = neighbors.KNeighborsClassifier(n_neighbors=n_neighbors, algorithm=knn_algo, weights='distance')
    knn_clf.fit(X, y)

    # Save the trained KNN classifier
    if model_save_path is not None:
        with open(model_save_path, 'wb') as f:
            pickle.dump(knn_clf, f)

    return knn_clf



# if __name__ == "__main__":
def trainer():
    # STEP 1: Train the KNN classifier and save it to disk
    # Once the model is trained and saved, you can skip this step next time.
    try:
        print("Training KNN classifier...")
        classifier = train("app/facerec/dataset", model_save_path="app/facerec/models/trained_model.clf", n_neighbors=3)
        print("Training complete!")
        return True, "Training completed successfully!"
    except Exception as e:
        error_msg = str(e)
        print(f"Training failed: {error_msg}")
        return False, error_msg

