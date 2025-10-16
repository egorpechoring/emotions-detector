import os, time, argparse, numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers, losses, metrics

from common import (
    ensure_dirs, set_seed, parse_fer_csv, to_onehot,
    RESULTS_DIR, LOGS_DIR, MODEL_PATH, MODEL_ARCH_TXT,
    LEARNING_CURVES_PNG, HISTORY_JSON, N_CLASSES, save_history
)
from model_zoo import build_baseline_cnn

def build_callbacks():
    ts = time.strftime("%Y%m%d-%H%M%S")
    tb_dir = os.path.join(LOGS_DIR, f"run-{ts}")
    os.makedirs(tb_dir, exist_ok=True)
    return [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=8, mode="max",
                                restore_best_weights=True),
        callbacks.ModelCheckpoint(filepath=MODEL_PATH, monitor="val_accuracy",
                                  mode="max", save_best_only=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                    min_lr=1e-5),
        callbacks.TensorBoard(log_dir=tb_dir)
    ]

def plot_learning_curves(history, out_path=LEARNING_CURVES_PNG):
    import matplotlib.pyplot as plt
    h = history.history if hasattr(history, "history") else history

    plt.figure()
    plt.plot(h["loss"], label="train_loss")
    plt.plot(h["val_loss"], label="val_loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    plt.savefig(out_path.replace(".png", "_loss.png"))

    plt.figure()
    plt.plot(h["accuracy"], label="train_acc")
    plt.plot(h["val_accuracy"], label="val_acc")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(out_path)

def predict_tta(model, X):
    X_flip = X[:, :, ::-1, :]
    p1 = model.predict(X, verbose=0)
    p2 = model.predict(X_flip, verbose=0)
    return (p1 + p2) / 2.0

def main(args):
    set_seed(42); ensure_dirs()

    X, y = parse_fer_csv(os.path.join("data", "train.csv"))
    y_cat = to_onehot(y, N_CLASSES)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y_cat, test_size=0.1, random_state=42, stratify=y
    )

    model = build_baseline_cnn()
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),   # ↑ быстрее выйти из “ступора”
        loss=losses.CategoricalCrossentropy(label_smoothing=0.01),
        metrics=[metrics.CategoricalAccuracy(name="accuracy")]
    )

    cbs = build_callbacks()
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=64,
        callbacks=cbs,
        verbose=1
        # ВАЖНО: class_weight ОТКЛЮЧЕН — вернём позже, если понадобится
    )

    with open(MODEL_ARCH_TXT, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s: f.write(s + "\n"))

    save_history(history, HISTORY_JSON)
    plot_learning_curves(history)

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"[Eval] val_acc (no TTA): {val_acc:.4f}")
    probs_val_tta = predict_tta(model, X_val)
    acc_tta = (probs_val_tta.argmax(1) == y_val.argmax(1)).mean()
    print(f"[Eval] val_acc (TTA flip): {acc_tta:.4f}")

    print(f"\n[OK] Best model: {MODEL_PATH}")
    print(f"[OK] Curves saved to: {LEARNING_CURVES_PNG} (+ _loss.png)")
    print("[Info] TensorBoard logs: results/model/logs/")
    print("Run: tensorboard --logdir results/model/logs/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    _ = parser.parse_args()
    main(_)


# import os, time, argparse, numpy as np
# from sklearn.model_selection import train_test_split
# from tensorflow.keras import callbacks, optimizers, losses, metrics

# from common import (
#     ensure_dirs, set_seed, parse_fer_csv, to_onehot,
#     RESULTS_DIR, LOGS_DIR, MODEL_PATH, MODEL_ARCH_TXT,
#     LEARNING_CURVES_PNG, HISTORY_JSON, N_CLASSES, save_history
# )
# from model_zoo import build_baseline_cnn

# def build_callbacks():
#     ts = time.strftime("%Y%m%d-%H%M%S")
#     tb_dir = os.path.join(LOGS_DIR, f"run-{ts}")
#     os.makedirs(tb_dir, exist_ok=True)
#     return [
#         callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
#         callbacks.ModelCheckpoint(filepath=MODEL_PATH, monitor="val_loss", save_best_only=True),
#         callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
#         callbacks.TensorBoard(log_dir=tb_dir)
#     ]

# def plot_learning_curves(history, out_path=LEARNING_CURVES_PNG):
#     import matplotlib.pyplot as plt
#     h = history.history if hasattr(history,"history") else history

#     plt.figure()
#     plt.plot(h["loss"], label="train_loss")
#     plt.plot(h["val_loss"], label="val_loss")
#     plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
#     plt.savefig(out_path.replace(".png","_loss.png"))

#     plt.figure()
#     plt.plot(h["accuracy"], label="train_acc")
#     plt.plot(h["val_accuracy"], label="val_acc")
#     plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout()
#     plt.savefig(out_path)

# def main(args):
#     set_seed(42); ensure_dirs()

#     X, y = parse_fer_csv(os.path.join("data","train.csv"))

#     # SMOKE TEST: возьми первые 5000 образцов (можно убрать позже)
#     # X, y = X[:5000], y[:5000]

#     y_cat = to_onehot(y, N_CLASSES)

#     X_tr, X_val, y_tr, y_val = train_test_split(
#         X, y_cat, test_size=0.1, random_state=42, stratify=y
#     )

#     model = build_baseline_cnn()
#     model.compile(
#         optimizer=optimizers.Adam(learning_rate=3e-4),  # было 5e-4
#         loss=losses.CategoricalCrossentropy(label_smoothing=0.05),  # добавили label smoothing
#         metrics=[metrics.CategoricalAccuracy(name="accuracy")]
#     )
#     # model.compile(
#     #     # V1
#     #     # optimizer=optimizers.Adam(learning_rate=1e-3),
#     #     # V2
#     #     optimizer=optimizers.Adam(learning_rate=5e-4),
#     #     loss=losses.CategoricalCrossentropy(),
#     #     metrics=[metrics.CategoricalAccuracy(name="accuracy")]
#     # )

#     # Class weights для дисбаланса
#     class_counts = np.bincount(y)
#     class_weights = {i: float(class_counts.max()/c) for i,c in enumerate(class_counts)}

#     cbs = build_callbacks()
#     history = model.fit(
#         X_tr, y_tr,
#         validation_data=(X_val, y_val),
#         # 5 for test
#         # epochs=5,
#         epochs=60,
#         batch_size=64,
#         callbacks=cbs,
#         # V1 - uncommented, V2 - commented
#         class_weight=class_weights,
#         verbose=1
#     )

#     # Архитектура
#     with open(MODEL_ARCH_TXT, "w", encoding="utf-8") as f:
#         model.summary(print_fn=lambda s: f.write(s+"\n"))

#     # История + графики
#     save_history(history, HISTORY_JSON)
#     plot_learning_curves(history)

#     print(f"\n[OK] Best model: {MODEL_PATH}")
#     print(f"[OK] Curves: {LEARNING_CURVES_PNG}")
#     print("[Info] TensorBoard logs: results/model/logs/")
#     print("Run: tensorboard --logdir results/model/logs/")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     _ = parser.parse_args()
#     main(_)
