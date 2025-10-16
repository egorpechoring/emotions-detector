# scripts/predict_mc.py
import os, numpy as np, cv2
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import load_model
from common import parse_fer_csv, MODEL_PATH

def load_test_data():
    for fn in ["test_with_emotions.csv", "test.csv"]:
        p = os.path.join("data", fn)
        if os.path.exists(p):
            try:
                return parse_fer_csv(p)
            except Exception:
                pass
    raise RuntimeError("Нужен data/test_with_emotions.csv или data/test.csv с колонками emotion,pixels")

def shift_batch(x, dx, dy):
    n = x.shape[0]
    out = np.empty_like(x)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    for i in range(n):
        out[i, ..., 0] = cv2.warpAffine(
            x[i, ..., 0], M, (48,48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
    return out

def mc_predict(model, x, passes=20):
    # включаем dropout на инференсе: model(x, training=True)
    probs_sum = 0.0
    bs = 1024  # крупными батчами
    for _ in range(passes):
        # 3 вида входа: оригинал, флип, маленький сдвиг
        views = [
            x,
            np.flip(x, axis=2),
            shift_batch(x, +2, 0),
        ]
        for v in views:
            # разбиваем на батчи и вызываем с training=True
            out_list = []
            for i in range(0, v.shape[0], bs):
                out_list.append(model(v[i:i+bs], training=True).numpy())
            probs_sum += np.vstack(out_list)
    return probs_sum / (passes * len(views))

def main():
    X_test, y_test = load_test_data()
    model = load_model(MODEL_PATH)

    probs = mc_predict(model, X_test, passes=20)
    y_pred = probs.argmax(axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {int(round(acc*100))}%")

if __name__ == "__main__":
    main()
