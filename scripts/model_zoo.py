import tensorflow as tf
from tensorflow.keras import layers, models
from common import INPUT_SHAPE, N_CLASSES

def build_baseline_cnn(input_shape=INPUT_SHAPE, n_classes=N_CLASSES):
    """
    v2.2 (rescue):
      - УБРАЛ per-image standardization и L2 (BN хватает)
      - Аугментации упрощены: только Flip + лёгкая Rotation(0.02) + Contrast(0.05)
      - Снижен Dropout (0.10/0.15/0.20/0.25, FC=0.40)
      - GAP + небольшая голова
    """
    inputs = layers.Input(shape=input_shape, name="input_48x48_gray")

    # Лёгкие аугментации (только при тренинге)
    x = layers.RandomFlip("horizontal", name="aug_flip")(inputs)
    x = layers.RandomRotation(0.02, fill_mode="nearest", name="aug_rot")(x)
    x = layers.RandomContrast(0.05, name="aug_contrast")(x)

    # Conv block 1
    x = layers.Conv2D(32, 3, padding="same", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x); x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D(name="pool1")(x)
    x = layers.Dropout(0.10, name="drop1")(x)

    # Conv block 2
    x = layers.Conv2D(64, 3, padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x); x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D(name="pool2")(x)
    x = layers.Dropout(0.15, name="drop2")(x)

    # Conv block 3
    x = layers.Conv2D(128, 3, padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x); x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D(name="pool3")(x)
    x = layers.Dropout(0.20, name="drop3")(x)

    # Conv block 4
    x = layers.Conv2D(256, 3, padding="same", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x); x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D(name="pool4")(x)
    x = layers.Dropout(0.25, name="drop4")(x)

    # GAP
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # Head
    x = layers.Dense(256, name="fc1")(x)
    x = layers.ReLU(name="relu_fc1")(x)
    x = layers.Dropout(0.40, name="drop_fc1")(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="logits")(x)
    return models.Model(inputs, outputs, name="baseline_cnn_v2_2_rescue")


# from tensorflow.keras import layers, models, regularizers
# from common import INPUT_SHAPE, N_CLASSES

# def build_baseline_cnn(input_shape=INPUT_SHAPE, n_classes=N_CLASSES):
#     """
#     CNN v2:
#       - Аугментации: Flip, Rotation(0.05), Zoom(0.1), Translation(0.05), Contrast(0.1)
#       - 4 conv-блока: 32/64/128/256
#       - GlobalAveragePooling2D вместо Flatten (меньше переобучение)
#       - Умеренный Dropout
#       - L2 на полносвязном слое
#     """
#     inputs = layers.Input(shape=input_shape, name="input_48x48_gray")

#     def _per_image_standardize(x):
#         mean = tf.reduce_mean(x, axis=[1,2,3], keepdims=True)
#         var  = tf.math.reduce_variance(x, axis=[1,2,3], keepdims=True)
#         x = (x - mean) / tf.sqrt(var + 1e-6)
#         return x

#     inputs = layers.Input(shape=input_shape, name="input_48x48_gray")
#     x = layers.Lambda(_per_image_standardize, name="per_img_std")(inputs)

#     # Data augmentation (работает только при тренинге)
#     x = layers.RandomFlip("horizontal", name="aug_flip")(inputs)
#     x = layers.RandomRotation(0.05, fill_mode="nearest", name="aug_rot")(x)
#     x = layers.RandomZoom(0.1, fill_mode="nearest", name="aug_zoom")(x)
#     x = layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", name="aug_trans")(x)
#     x = layers.RandomContrast(0.1, name="aug_contrast")(x)

#     # Conv block 1
#     x = layers.Conv2D(32, 3, padding="same", name="conv1")(x)
#     x = layers.BatchNormalization(name="bn1")(x); x = layers.ReLU(name="relu1")(x)
#     x = layers.MaxPooling2D(name="pool1")(x)
#     x = layers.Dropout(0.20, name="drop1")(x)

#     # Conv block 2
#     x = layers.Conv2D(64, 3, padding="same", name="conv2")(x)
#     x = layers.BatchNormalization(name="bn2")(x); x = layers.ReLU(name="relu2")(x)
#     x = layers.MaxPooling2D(name="pool2")(x)
#     x = layers.Dropout(0.25, name="drop2")(x)

#     # Conv block 3
#     x = layers.Conv2D(128, 3, padding="same", name="conv3")(x)
#     x = layers.BatchNormalization(name="bn3")(x); x = layers.ReLU(name="relu3")(x)
#     x = layers.MaxPooling2D(name="pool3")(x)
#     x = layers.Dropout(0.30, name="drop3")(x)

#     # Conv block 4 (новый)
#     x = layers.Conv2D(256, 3, padding="same", name="conv4")(x)
#     x = layers.BatchNormalization(name="bn4")(x); x = layers.ReLU(name="relu4")(x)
#     x = layers.MaxPooling2D(name="pool4")(x)
#     x = layers.Dropout(0.30, name="drop4")(x)

#     # GAP вместо Flatten
#     x = layers.GlobalAveragePooling2D(name="gap")(x)

#     # Dense
#     x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4), name="fc1")(x)
#     x = layers.ReLU(name="relu_fc1")(x)
#     x = layers.Dropout(0.50, name="drop_fc1")(x)

#     outputs = layers.Dense(n_classes, activation="softmax", name="logits")(x)
#     return models.Model(inputs, outputs, name="baseline_cnn_v2")

# # # V2
# # from tensorflow.keras import layers, models, regularizers
# # from common import INPUT_SHAPE, N_CLASSES

# # def build_baseline_cnn(input_shape=INPUT_SHAPE, n_classes=N_CLASSES):
# #     """
# #     Базовая CNN + лёгкие аугментации (только в train):
# #       - RandomFlip("horizontal")
# #       - RandomRotation(0.05)
# #       - RandomZoom(0.1)
# #     Вход: 48x48x1 (grayscale), выход: 7 классов (softmax).
# #     """
# #     inputs = layers.Input(shape=input_shape, name="input_48x48_gray")

# #     # --- Data augmentation (активно только при обучении) ---
# #     x = layers.RandomFlip("horizontal", name="aug_flip")(inputs)
# #     x = layers.RandomRotation(0.05, fill_mode="nearest", name="aug_rot")(x)
# #     x = layers.RandomZoom(0.1, fill_mode="nearest", name="aug_zoom")(x)

# #     # --- Conv blocks ---
# #     x = layers.Conv2D(32, 3, padding="same", name="conv1")(x)
# #     x = layers.BatchNormalization(name="bn1")(x)
# #     x = layers.ReLU(name="relu1")(x)
# #     x = layers.MaxPooling2D(name="pool1")(x)
# #     x = layers.Dropout(0.25, name="drop1")(x)

# #     x = layers.Conv2D(64, 3, padding="same", name="conv2")(x)
# #     x = layers.BatchNormalization(name="bn2")(x)
# #     x = layers.ReLU(name="relu2")(x)
# #     x = layers.MaxPooling2D(name="pool2")(x)
# #     x = layers.Dropout(0.25, name="drop2")(x)

# #     x = layers.Conv2D(128, 3, padding="same", name="conv3")(x)
# #     x = layers.BatchNormalization(name="bn3")(x)
# #     x = layers.ReLU(name="relu3")(x)
# #     x = layers.MaxPooling2D(name="pool3")(x)
# #     x = layers.Dropout(0.30, name="drop3")(x)

# #     x = layers.Flatten(name="flatten")(x)
# #     x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4), name="fc1")(x)
# #     x = layers.ReLU(name="relu_fc1")(x)
# #     x = layers.Dropout(0.50, name="drop_fc1")(x)

# #     outputs = layers.Dense(n_classes, activation="softmax", name="logits")(x)
# #     model = models.Model(inputs, outputs, name="baseline_cnn_aug")
# #     return model


# # # V1
# # # from tensorflow.keras import layers, models, regularizers
# # # from common import INPUT_SHAPE, N_CLASSES

# # # def build_baseline_cnn(input_shape=INPUT_SHAPE, n_classes=N_CLASSES):
# # #     """Компактная CNN, нормально обучается на FER2013 и проходит 60%+ при адекватном train."""
# # #     inputs = layers.Input(shape=input_shape)

# # #     x = layers.Conv2D(32, 3, padding="same")(inputs)
# # #     x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
# # #     x = layers.MaxPooling2D()(x); x = layers.Dropout(0.25)(x)

# # #     x = layers.Conv2D(64, 3, padding="same")(x)
# # #     x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
# # #     x = layers.MaxPooling2D()(x); x = layers.Dropout(0.25)(x)

# # #     x = layers.Conv2D(128, 3, padding="same")(x)
# # #     x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
# # #     x = layers.MaxPooling2D()(x); x = layers.Dropout(0.30)(x)

# # #     x = layers.Flatten()(x)
# # #     x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
# # #     x = layers.ReLU()(x); x = layers.Dropout(0.50)(x)

# # #     outputs = layers.Dense(n_classes, activation="softmax")(x)
# # #     return models.Model(inputs, outputs, name="baseline_cnn")
