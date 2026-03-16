import os
import datetime
import pickle
import importlib
from cachetools import TTLCache
import cv2

from django.conf import settings
from django.utils import timezone as dj_timezone

from ..models import Employee, Detected

# dynamic import for face_recognition (may be unavailable in some dev environments)
try:
    face_recognition = importlib.import_module('face_recognition')
except Exception:
    face_recognition = None

FACE_RECOGNITION_AVAILABLE = face_recognition is not None

# small in-memory cache to avoid repeated rapid inserts for the same label
cache = TTLCache(maxsize=64, ttl=10)


def _ensure_media_detected_dir():
    media_root = getattr(settings, 'MEDIA_ROOT', None)
    if not media_root:
        # fallback relative to project
        media_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'media'))
    abs_dir = os.path.join(media_root, 'detected')
    os.makedirs(abs_dir, exist_ok=True)
    return abs_dir


def _save_frame_to_media(frame, name, timestamp):
    safe_ts = timestamp.strftime('%Y%m%d_%H%M%S_%f')
    filename = f"{name}_{safe_ts}.jpg"
    relative_path = os.path.join('detected', filename)

    abs_dir = _ensure_media_detected_dir()
    abs_path = os.path.join(abs_dir, filename)

    try:
        # cv2 expects BGR frames; the caller provides the frame used for display
        cv2.imwrite(abs_path, frame)
    except Exception as e:
        raise IOError(f"Failed to write detected image to {abs_path}: {e}")

    return relative_path


def identify1(frame, name, buf, buf_length, known_conf):
    """
    Called when a label `name` is repeatedly observed in the rolling buffer `buf`.
    Enforces the two-record-per-day rule (Morning then Afternoon). If the label
    doesn't match any Employee, creates a Detected row with emp_id=None and stores
    the predicted label in `label` so UI shows the name.
    """

    # throttle quick repeats
    if name in cache:
        return

    # count occurrences in the rolling buffer
    count = 0
    for ele in buf:
        count += ele.count(name)

    if count < known_conf:
        return

    # timezone-aware timestamp (local timezone)
    try:
        timestamp = dj_timezone.now()
    except Exception:
        # fallback to UTC-aware datetime
        timestamp = datetime.datetime.now(tz=datetime.timezone.utc)

    cache[name] = 'detected'

    # save image
    try:
        relative_path = _save_frame_to_media(frame, name, timestamp)
    except Exception as e:
        # if we couldn't save the image, don't create DB rows
        print(e)
        return

    # Try to find a matching Employee (by exact name, id, or contains)
    try:
        emp = Employee.objects.filter(name__iexact=name).first()
        if not emp:
            emp = Employee.objects.filter(id__iexact=name).first()
        if not emp:
            emp = Employee.objects.filter(name__icontains=name).first()

        if emp:
            # Use localdate for day grouping
            local_ts = dj_timezone.localtime(timestamp)
            day = local_ts.date()

            morning = emp.detected_set.filter(time_stamp__date=day, session='Morning').first()
            afternoon = emp.detected_set.filter(time_stamp__date=day, session='Afternoon').first()

            if not morning and not afternoon:
                emp.detected_set.create(time_stamp=timestamp, photo=relative_path, session='Morning', label=name)
            else:
                if afternoon:
                    # subsequent detections update afternoon
                    afternoon.time_stamp = timestamp
                    afternoon.photo = relative_path
                    afternoon.label = name
                    afternoon.save()
                else:
                    emp.detected_set.create(time_stamp=timestamp, photo=relative_path, session='Afternoon', label=name)
        else:
            # No matching employee: create a Detected row with emp_id=None
            Detected.objects.create(emp_id=None, time_stamp=timestamp, photo=relative_path, session='Morning', label=name)
            print(f"No Employee found for '{name}'; created Detected record with photo {relative_path}")

    except Exception as e:
        # log and continue — don't crash the video stream
        print(f"Failed to create or update Detected record for '{name}': {e}")


def predict(rgb_frame, knn_clf=None, model_path=None, distance_threshold=0.5):
    """
    Predict labels for faces in `rgb_frame` using a KNN classifier stored in
    `model_path` (or provided as `knn_clf`). Returns a list of (label, (top,right,bottom,left)).
    """
    if knn_clf is None and model_path is None:
        raise ValueError("Must supply knn_clf or model_path")

    if knn_clf is None:
        # load model file
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}")
            return []
        with open(model_path, 'rb') as f:
            knn_clf = pickle.load(f)

    if not FACE_RECOGNITION_AVAILABLE:
        print("face_recognition not available, cannot run prediction")
        return []

    # find face locations in the frame
    X_face_locations = face_recognition.face_locations(rgb_frame, number_of_times_to_upsample=2)
    if len(X_face_locations) == 0:
        return []

    faces_encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=X_face_locations)

    closest_distances = knn_clf.kneighbors(faces_encodings, n_neighbors=1)
    are_matches = [closest_distances[0][i][0] <= distance_threshold for i in range(len(X_face_locations))]

    preds = []
    for pred, loc, rec in zip(knn_clf.predict(faces_encodings), X_face_locations, are_matches):
        if rec:
            preds.append((pred, loc))
        else:
            preds.append(("unknown", loc))
    return preds


def identify_faces(video_capture, model_path="app/facerec/models/trained_model.clf"):
    """
    Main loop that reads frames from `video_capture`, runs predictions, draws boxes
    and calls `identify1` for confirmed detections.
    """
    buf_length = 10
    known_conf = 6
    buf = [[] for _ in range(buf_length)]
    i = 0

    process_this_frame = True

    while True:
        ret, frame = video_capture.read()
        if not ret or frame is None:
            break

        # Resize frame to 1/4 for speed and convert to RGB
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = small_frame[:, :, ::-1]

        if process_this_frame:
            predictions = predict(rgb_frame, model_path=model_path)
        else:
            predictions = []

        process_this_frame = not process_this_frame

        face_names = []
        for name, (top, right, bottom, left) in predictions:
            # scale back up
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # draw box and label on the original frame
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX

            # Prefer to show the Employee's ID when available (e.g., D07)
            display_name = name
            try:
                emp = Employee.objects.filter(name__iexact=name).first()
                if not emp:
                    emp = Employee.objects.filter(id__iexact=name).first()
                if not emp:
                    emp = Employee.objects.filter(name__icontains=name).first()
                if emp and getattr(emp, 'id', None):
                    display_name = str(emp.id)
            except Exception:
                # ignore DB lookup errors and fall back to raw prediction
                pass

            # Draw text (use display_name)
            cv2.putText(frame, display_name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

            identify1(frame, name, buf, buf_length, known_conf)
            face_names.append(name)

        buf[i] = face_names
        i = (i + 1) % buf_length

        cv2.imshow('Video', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()