from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, regularizers

def build_transfer_model(n_classes=7, input_shape=(48, 48, 1)):
    inp = layers.Input(shape=input_shape, name="input_48x48_gray")

    # 1 -> 3 канала (просто tile, это работало стабильнее)
    x = layers.Concatenate(axis=-1, name="tile3")([inp, inp, inp])  # (48,48,3)

    # лёгкие аугментации
    x = layers.RandomFlip("horizontal", name="aug_flip")(x)
    x = layers.RandomRotation(0.05, name="aug_rot")(x)
    x = layers.RandomZoom(0.1, name="aug_zoom")(x)

    # resize и нормализация в [-1, 1] под MobileNetV2
    x = layers.Resizing(96, 96, name="resize96")(x)
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="to_minus1_1")(x)

    base = MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights="imagenet", pooling="avg")
    base.trainable = False

    x = base(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc1")(x)
    x = layers.Dropout(0.5, name="drop_fc1")(x)
    out = layers.Dense(n_classes, activation="softmax", name="logits")(x)

    return models.Model(inp, out, name="mobilenetv2_transfer")


# # scripts/model_transfer.py
# from tensorflow.keras.applications import MobileNetV2
# from tensorflow.keras import layers, models, regularizers

# def build_transfer_model(n_classes=7, input_shape=(48, 48, 1)):
#     inp = layers.Input(shape=input_shape, name="input_48x48_gray")

#     # 1 -> 3 канала, чтобы мобильная сеть приняла RGB
#     x = layers.Concatenate(axis=-1, name="tile3")([inp, inp, inp])  # (48,48,3)

#     # Лёгкие аугментации ДО препроцесса
#     x = layers.RandomFlip("horizontal", name="aug_flip")(x)
#     x = layers.RandomRotation(0.05, name="aug_rot")(x)
#     x = layers.RandomZoom(0.1, name="aug_zoom")(x)

#     # Resize под MobileNetV2 и нормализация [-1, 1]
#     x = layers.Resizing(96, 96, name="resize96")(x)
#     x = layers.Rescaling(scale=2.0, offset=-1.0, name="to_minus1_1")(x)

#     # База: предобученная MobileNetV2
#     base = MobileNetV2(
#         input_shape=(96, 96, 3),
#         include_top=False,
#         weights="imagenet",
#         pooling="avg",
#     )
#     base.trainable = False  # сначала заморожена

#     x = base(x)
#     x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc1")(x)
#     x = layers.Dropout(0.5, name="drop_fc1")(x)
#     out = layers.Dense(n_classes, activation="softmax", name="logits")(x)

#     return models.Model(inp, out, name="mobilenetv2_transfer")
