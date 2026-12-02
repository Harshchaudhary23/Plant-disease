import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 38
DATASET_DIR = "dataset"  # Place PlantVillage dataset folder here

def train_and_evaluate(model_name="mobilenetv2"):
    print(f"\n================ Training {model_name.upper()} ================")
    preprocess_fn = mobilenet_preprocess if model_name == "mobilenetv2" else efficientnet_preprocess

    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_gen = datagen.flow_from_directory(
        DATASET_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="training"
    )
    val_gen = datagen.flow_from_directory(
        DATASET_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="validation", shuffle=False
    )

    num_detected_classes = len(train_gen.class_indices)

    if model_name == "mobilenetv2":
        base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    else:
        base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_detected_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen)

    os.makedirs("model", exist_ok=True)
    save_path = f"model/{model_name}_plant.h5"
    model.save(save_path)
    print(f"Saved trained model to {save_path}")

    # Save class index mapping
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    with open("model/class_indices.json", "w") as jf:
        json.dump(idx_to_class, jf, indent=2)

    # Evaluate Metrics
    val_preds = model.predict(val_gen)
    y_pred = np.argmax(val_preds, axis=1)
    y_true = val_gen.classes

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    metrics_summary = {
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(prec) * 100, 2),
        "recall": round(float(rec) * 100, 2),
        "f1_score": round(float(f1) * 100, 2)
    }
    print(f"{model_name.upper()} Metrics:", metrics_summary)
    return metrics_summary

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print(f"ERROR: '{DATASET_DIR}' folder not found.")
        print("Download PlantVillage dataset and extract class folders inside 'backend/dataset/'.")
    else:
        m_metrics = train_and_evaluate("mobilenetv2")
        e_metrics = train_and_evaluate("efficientnetb0")
        with open("model/comparison_metrics.json", "w") as mf:
            json.dump({"mobilenetv2": m_metrics, "efficientnetb0": e_metrics}, mf, indent=2)
        print("Saved comparison metrics to model/comparison_metrics.json")
