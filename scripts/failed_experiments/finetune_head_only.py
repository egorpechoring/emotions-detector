# scripts/finetune_head_only.py
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras import optimizers, losses, metrics, callbacks
from common import parse_fer_csv, to_onehot, N_CLASSES, MODEL_PATH

X, y = parse_fer_csv(os.path.join("data","train.csv"))
y_cat = to_onehot(y, N_CLASSES)
X_tr, X_val, y_tr, y_val = train_test_split(X, y_cat, test_size=0.1, random_state=42, stratify=y)

m = load_model(MODEL_PATH)

# freeze всё
for l in m.layers:
    l.trainable = False
# обучаем только последний слой
try:
    m.get_layer("logits").trainable = True
except ValueError:
    pass

m.compile(
    optimizer=optimizers.Adam(learning_rate=5e-6),
    loss=losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[metrics.CategoricalAccuracy(name="accuracy")]
)

out_path = "results/model/final_emotion_model_ft.keras"
cbs = [
    callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    callbacks.ModelCheckpoint(out_path, monitor="val_loss", save_best_only=True),
]
m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=3, batch_size=64, callbacks=cbs, verbose=1)
print("[OK] Head-only finetune saved:", out_path)
