import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

NUM_CLASSES = 38
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

def build_architecture(arch="mobilenetv2"):
    if arch == "mobilenetv2":
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    else:
        base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(NUM_CLASSES, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def ensure_models_exist():
    m_path = os.path.join(MODEL_DIR, "mobilenetv2_plant.h5")
    e_path = os.path.join(MODEL_DIR, "efficientnetb0_plant.h5")

    if not os.path.exists(m_path):
        print("Initializing MobileNetV2 architecture weights (mobilenetv2_plant.h5)...")
        m_model = build_architecture("mobilenetv2")
        m_model.save(m_path)
        print("Saved:", m_path)

    if not os.path.exists(e_path):
        print("Initializing EfficientNetB0 architecture weights (efficientnetb0_plant.h5)...")
        e_model = build_architecture("efficientnetb0")
        e_model.save(e_path)
        print("Saved:", e_path)

if __name__ == "__main__":
    ensure_models_exist()
    print("Both MobileNetV2 and EfficientNetB0 model files are ready in backend/model/!")
