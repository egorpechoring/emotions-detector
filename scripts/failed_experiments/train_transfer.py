import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras import optimizers, losses, metrics, callbacks
from model_transfer import build_transfer_model
from common import parse_fer_csv, to_onehot, N_CLASSES

def main():
    X, y = parse_fer_csv(os.path.join("data", "train.csv"))   # (N,48,48,1) float32 [0..1]
    y_cat = to_onehot(y, N_CLASSES)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y_cat, test_size=0.1, random_state=42, stratify=y
    )

    # дисбаланс классов
    class_counts = np.bincount(y)
    class_weights = {i: float(class_counts.max()/c) for i, c in enumerate(class_counts)}

    model = build_transfer_model(n_classes=N_CLASSES, input_shape=X_tr.shape[1:])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=3e-4),
        loss=losses.CategoricalCrossentropy(label_smoothing=0.02),
        metrics=[metrics.CategoricalAccuracy(name="accuracy")],
    )

    cbs = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ModelCheckpoint(filepath="results/model/transfer_model.keras",
                                  monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=15,                    # короткий прогон
        batch_size=64,
        callbacks=cbs,
        class_weight=class_weights,   # важно для FER
        verbose=1,
    )

    print("[OK] Saved: results/model/transfer_model.keras")

if __name__ == "__main__":
    main()
