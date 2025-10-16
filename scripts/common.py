import os
import random
import json
import numpy as np
import tensorflow as tf

# Labels for FER2013 (7 classes)
LABELS = [
    "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}

# Paths
RESULTS_DIR = os.path.join("results", "model")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
PREP_DIR = os.path.join("results", "preprocessing_test")
MODEL_PATH = os.path.join(RESULTS_DIR, "final_emotion_model.keras")
MODEL_ARCH_TXT = os.path.join(RESULTS_DIR, "final_emotion_model_arch.txt")
LEARNING_CURVES_PNG = os.path.join(RESULTS_DIR, "learning_curves.png")
HISTORY_JSON = os.path.join(RESULTS_DIR, "history.json")

INPUT_SHAPE = (48, 48, 1)
N_CLASSES = 7

def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(PREP_DIR, exist_ok=True)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def parse_fer_csv(csv_path):
    """Reads FER2013-like CSV (emotion,pixels[,Usage]). Returns X (H,W,1), y (int).
    Pixels expected as space-separated ints for a 48x48 grayscale image.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "emotion" not in df.columns or "pixels" not in df.columns:
        raise ValueError("CSV must contain 'emotion' and 'pixels' columns")

    pixels = df["pixels"].str.split().apply(lambda p: np.array(p, dtype=np.uint8))
    X = np.stack(pixels.apply(lambda a: a.reshape(48, 48)), axis=0)
    X = X[..., np.newaxis].astype("float32") / 255.0  # normalize to [0,1]

    y = df["emotion"].astype(int).values
    return X, y

def to_onehot(y, num_classes=N_CLASSES):
    return tf.keras.utils.to_categorical(y, num_classes)

def save_history(history, path=HISTORY_JSON):
    import numpy as np
    hist = history.history if hasattr(history, "history") else history

    def to_py(o):
        if isinstance(o, dict):
            return {k: to_py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [to_py(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return o

    clean = to_py(hist)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f)

def load_history(path=HISTORY_JSON):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



# import os
# import random
# import json
# import numpy as np
# import tensorflow as tf

# # Labels for FER2013 (7 classes)
# LABELS = [
# "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
# ]
# LABEL2ID = {name: i for i, name in enumerate(LABELS)}
# ID2LABEL = {i: name for i, name in enumerate(LABELS)}

# # Paths
# RESULTS_DIR = os.path.join("results", "model")
# LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
# PREP_DIR = os.path.join("results", "preprocessing_test")
# MODEL_PATH = os.path.join(RESULTS_DIR, "final_emotion_model.keras")
# MODEL_ARCH_TXT = os.path.join(RESULTS_DIR, "final_emotion_model_arch.txt")
# LEARNING_CURVES_PNG = os.path.join(RESULTS_DIR, "learning_curves.png")
# HISTORY_JSON = os.path.join(RESULTS_DIR, "history.json")

# INPUT_SHAPE = (48, 48, 1)
# N_CLASSES = 7

# def ensure_dirs():
#     os.makedirs(RESULTS_DIR, exist_ok=True)
#     os.makedirs(LOGS_DIR, exist_ok=True)
#     os.makedirs(PREP_DIR, exist_ok=True)

# def set_seed(seed: int = 42):
#     random.seed(seed)
#     np.random.seed(seed)
#     tf.random.set_seed(seed)

# def parse_fer_csv(csv_path):
#     """Reads FER2013-like CSV (emotion,pixels[,Usage]). Returns X (H,W,1), y (int).
#     Pixels expected as space-separated ints for a 48x48 grayscale image.
#     """
#     import pandas as pd
#     df = pd.read_csv(csv_path)
#     if "emotion" not in df.columns or "pixels" not in df.columns:
#         raise ValueError("CSV must contain 'emotion' and 'pixels' columns")

#     pixels = df["pixels"].str.split().apply(lambda p: np.array(p, dtype=np.uint8))
#     X = np.stack(pixels.apply(lambda a: a.reshape(48, 48)), axis=0)
#     X = X[..., np.newaxis].astype("float32") / 255.0 # normalize to [0,1]

#     y = df["emotion"].astype(int).values
#     return X, y

# def to_onehot(y, num_classes=N_CLASSES):
#     return tf.keras.utils.to_categorical(y, num_classes)

# def save_history(history, path=HISTORY_JSON):
#     import numpy as np
#     hist = history.history if hasattr(history, "history") else history

#     def to_py(o):
#         # рекурсивно приводим numpy-типы к питоновским
#         if isinstance(o, dict):
#             return {k: to_py(v) for k, v in o.items()}
#         if isinstance(o, (list, tuple)):
#             return [to_py(x) for x in o]
#         if isinstance(o, (np.floating, np.integer)):
#             return float(o)
#         return o

#     clean = to_py(hist)
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(clean, f)

# def load_history(path=HISTORY_JSON):
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)