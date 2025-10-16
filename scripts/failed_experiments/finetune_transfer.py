# scripts/finetune_transfer.py
import os, numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import optimizers, losses, metrics, callbacks
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import BatchNormalization
from common import parse_fer_csv, to_onehot, N_CLASSES

def freeze_bn(layer):
    if isinstance(layer, BatchNormalization):
        layer.trainable = False

def main():
    # данные
    X, y = parse_fer_csv(os.path.join("data","train.csv"))
    y_cat = to_onehot(y, N_CLASSES)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y_cat, test_size=0.1, random_state=42, stratify=y
    )

    # модель
    model = load_model("results/model/transfer_model.keras")

    # 1) заморозить всё
    for lyr in model.layers:
        lyr.trainable = False

    # 2) разморозить только верх MobileNetV2: block_16* и Conv_1*
    #    BN остаются замороженными
    # найти подмодель базы (она будет вложенной Model в нашей модели)
    base_models = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if not base_models:
        raise RuntimeError("Не смог найти base model внутри transfer_model.")
    base = base_models[0]

    for lyr in base.layers:
        name = getattr(lyr, "name", "")
        if name.startswith("block_16") or name.startswith("Conv_1"):
            if isinstance(lyr, BatchNormalization):
                lyr.trainable = False
            else:
                lyr.trainable = True
        else:
            lyr.trainable = False  # всё остальное жёстко frozen

    # голову оставить trainable (обычно она уже trainable=True,
    # но на всякий случай принудительно)
    for name in ["fc1", "drop_fc1", "logits"]:
        try:
            model.get_layer(name).trainable = True
        except ValueError:
            pass

    # 3) компиляция: очень маленький lr, без label smoothing
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),
        loss=losses.CategoricalCrossentropy(label_smoothing=0.0),
        metrics=[metrics.CategoricalAccuracy(name="accuracy")],
    )

    # 4) колбэки
    cbs = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=5e-7),
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint("results/model/transfer_model.keras", monitor="val_loss", save_best_only=True),
    ]

    # 5) ВАЖНО: БЕЗ class_weight на финтюне
    model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=12,
        batch_size=64,
        callbacks=cbs,
        verbose=1,
    )

    print("[OK] Finetuned & saved: results/model/transfer_model.keras")

if __name__ == "__main__":
    main()


# # scripts/finetune_transfer.py
# import os, numpy as np
# from sklearn.model_selection import train_test_split
# from tensorflow.keras import optimizers, losses, metrics, callbacks
# from tensorflow.keras.models import load_model
# from common import parse_fer_csv, to_onehot, N_CLASSES

# def main():
#     X, y = parse_fer_csv(os.path.join("data","train.csv"))
#     y_cat = to_onehot(y, N_CLASSES)
#     X_tr, X_val, y_tr, y_val = train_test_split(
#         X, y_cat, test_size=0.1, random_state=42, stratify=y
#     )

#     model = load_model("results/model/transfer_model.keras")

#     # По умолчанию всё заморожено. Включим обучение у верхних блоков базы
#     # и у нашей "головы".
#     for lyr in model.layers:
#         lyr.trainable = False

#     # Голова — учим
#     for name in ["fc1", "drop_fc1", "logits"]:
#         try:
#             model.get_layer(name).trainable = True
#         except ValueError:
#             pass

#     # Верхние блоки MobilenetV2 — учим (очень аккуратно)
#     # Блоки называются примерно: 'block_15...', 'block_16...', 'Conv_1...'
#     for lyr in model.layers:
#         if any(k in lyr.name for k in ["block_15", "block_16", "Conv_1"]):
#             lyr.trainable = True

#     # Класс-вейты (FER дисбаланс)
#     class_counts = np.bincount(y)
#     class_weights = {i: float(class_counts.max()/c) for i, c in enumerate(class_counts)}

#     model.compile(
#         optimizer=optimizers.Adam(learning_rate=1e-5),
#         loss=losses.CategoricalCrossentropy(label_smoothing=0.02),
#         metrics=[metrics.CategoricalAccuracy(name="accuracy")],
#     )

#     cbs = [
#         callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
#         callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
#         callbacks.ModelCheckpoint(filepath="results/model/transfer_model.keras",
#                                   monitor="val_loss", save_best_only=True),
#     ]

#     model.fit(
#         X_tr, y_tr,
#         validation_data=(X_val, y_val),
#         epochs=12,
#         batch_size=64,
#         callbacks=cbs,
#         class_weight=class_weights,
#         verbose=1,
#     )

#     print("[OK] Finetuned & saved: results/model/transfer_model.keras")

# if __name__ == "__main__":
#     main()
