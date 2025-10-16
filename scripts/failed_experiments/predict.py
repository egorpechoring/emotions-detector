# scripts/predict.py
import os
import argparse
import numpy as np
import cv2
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import load_model
import tensorflow as tf

from common import parse_fer_csv, MODEL_PATH

def load_test_data():
    candidates = [
        os.path.join("data", "test_with_emotions.csv"),
        os.path.join("data", "test.csv"),
    ]
    last_err = None
    for path in candidates:
        if os.path.exists(path):
            try:
                return parse_fer_csv(path)  # -> (X: float32 [0..1], (N,48,48,1)), y
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(
        "Не удалось загрузить тестовый CSV (нужны 'emotion,pixels'). "
        f"Последняя ошибка: {last_err}"
    )

def shift_batch(x, dx, dy):
    n = x.shape[0]
    out = np.empty_like(x)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    for i in range(n):
        out[i, ..., 0] = cv2.warpAffine(
            x[i, ..., 0], M, (48, 48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
    return out

def build_views(x, tta_level: str):
    views = [x]
    if tta_level in ("light", "strong"):
        views.append(np.flip(x, axis=2))           # h-flip
        views.append(shift_batch(x, +2, 0))
        views.append(shift_batch(x, -2, 0))
    if tta_level == "strong":
        views.append(shift_batch(x, 0, +2))
        views.append(shift_batch(x, 0, -2))
    return views

def mc_predict(model, batch, mc: int):
    """MC-dropout: несколько проходов с training=True, усредняем."""
    # Важно: dropout работает только при training=True
    preds = []
    for _ in range(mc):
        logits = model(batch, training=True)  # включает Dropout в голове
        preds.append(tf.nn.softmax(logits).numpy() if logits.shape[-1] > 1 else logits.numpy())
    return np.mean(preds, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=MODEL_PATH, help="Путь к .keras модели")
    ap.add_argument("--tta", type=str, default="light", choices=["none", "light", "strong"], help="Уровень TTA")
    ap.add_argument("--mc", type=int, default=0, help="MC-dropout проходов (0 = выключено)")
    args = ap.parse_args()

    # 1) Модель и данные
    model = load_model(args.model)
    X_test, y_test = load_test_data()
    #X_test, y_test = X_test[:500], y_test[:500]

    # 2) TTA представления
    views = build_views(X_test, args.tta)

    # 3) Предсказания
    probs_list = []
    for v in views:
        if args.mc and args.mc > 0:
            probs = mc_predict(model, v, mc=args.mc)
        else:
            probs = model.predict(v, verbose=0)
        probs_list.append(probs)

    probs = np.mean(probs_list, axis=0)
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {int(round(acc * 100))}%")

if __name__ == "__main__":
    main()
