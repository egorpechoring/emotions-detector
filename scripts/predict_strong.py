# scripts/predict_strong.py
import os
import argparse
import numpy as np
import cv2
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import load_model
from common import parse_fer_csv, MODEL_PATH

def load_test_data():
    for fn in ["test_with_emotions.csv", "test.csv"]:
        p = os.path.join("data", fn)
        if os.path.exists(p):
            return parse_fer_csv(p)
    raise RuntimeError("Нужен data/test_with_emotions.csv или data/test.csv с колонками 'emotion,pixels'.")

def shift_batch(x, dx, dy):
    # x: (N,48,48,1) -> сдвиг на dx,dy с отражением на границе
    n = x.shape[0]
    out = np.empty_like(x)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    for i in range(n):
        out[i, ..., 0] = cv2.warpAffine(
            x[i, ..., 0], M, (48, 48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
    return out

def rotate_batch(x, angle_deg):
    # маленький поворот вокруг центра
    n = x.shape[0]
    out = np.empty_like(x)
    center = (24, 24)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    for i in range(n):
        out[i, ..., 0] = cv2.warpAffine(
            x[i, ..., 0], M, (48, 48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
    return out

def build_views(x, tta):
    views = [x]  # всегда есть оригинал
    if tta == "none":
        return views
    # базовый набор
    views.append(np.flip(x, axis=2))             # горизонтальный флип
    views.append(shift_batch(x, +2, 0))
    views.append(shift_batch(x, -2, 0))
    views.append(shift_batch(x, 0, +2))
    views.append(shift_batch(x, 0, -2))
    if tta == "strong":
        # ещё чуть-чуть разнообразия
        views.append(shift_batch(x, +2, +2))
        views.append(shift_batch(x, -2, -2))
        views.append(rotate_batch(x, +8))
        views.append(rotate_batch(x, -8))
    return views

def predict_averaged(model, views, mc_passes=0, bs=512):
    total = None
    mult = 0

    if mc_passes > 0:
        for pass_idx in range(mc_passes):
            print(f"[MC] pass {pass_idx+1}/{mc_passes}")  # 👈 добавили прогресс
            for vi, v in enumerate(views):
                print(f"  view {vi+1}/{len(views)}")
                probs_chunks = []
                for i in range(0, v.shape[0], bs):
                    probs_chunks.append(model(v[i:i+bs], training=True).numpy())
                probs = np.vstack(probs_chunks)
                total = probs if total is None else (total + probs)
                mult += 1
    else:
        for vi, v in enumerate(views):
            print(f"view {vi+1}/{len(views)}")
            probs = model.predict(v, batch_size=bs, verbose=0)
            total = probs if total is None else (total + probs)
            mult += 1

    return total / mult

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=MODEL_PATH, help="Путь к .keras модели")
    ap.add_argument("--tta", type=str, default="strong", choices=["none", "light", "strong"],
                    help="Сила TTA: none|light|strong")
    ap.add_argument("--mc", type=int, default=30, help="MC-проходы (0 = выключено)")
    ap.add_argument("--bs", type=int, default=512, help="Batch size на инференсе")
    args = ap.parse_args()

    # Загружаем тест
    X_test, y_test = load_test_data()
    #X_test, y_test = X_test[:200], y_test[:200]

    # Загружаем модель (компиляция не нужна)
    model = load_model(args.model, compile=False)

    # Строим виды
    tta_mode = "none" if args.tta == "none" else ("strong" if args.tta == "strong" else "light")
    if args.tta == "light":
        # light == базовые 5 видов (flip + сдвиги), без поворотов/диагональных
        views = build_views(X_test, tta="light")
    else:
        views = build_views(X_test, tta=tta_mode)

    # Предсказание с усреднением
    probs = predict_averaged(model, views, mc_passes=args.mc, bs=args.bs)
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {acc*100:.2f}%")

if __name__ == "__main__":
    main()
