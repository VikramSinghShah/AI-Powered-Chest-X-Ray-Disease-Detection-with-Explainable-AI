import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from tensorflow.keras.losses import CategoricalFocalCrossentropy

from config import *

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# -------------------------------------
# DATA AUGMENTATION
# -------------------------------------

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=12,
    zoom_range=0.15,
    brightness_range=(0.85,1.15),
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True,
    fill_mode="nearest"
)

valid_datagen = ImageDataGenerator(
    rescale=1./255
)

# -------------------------------------
# GENERATORS
# -------------------------------------

train_generator = train_datagen.flow_from_directory(
    "dataset_split/train",
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

valid_generator = valid_datagen.flow_from_directory(
    "dataset_split/valid",
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print(train_generator.class_indices)

# -------------------------------------
# CLASS WEIGHTS
# -------------------------------------

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)

class_weights = dict(
    enumerate(class_weights)
)

lung_idx = train_generator.class_indices[
    "Lung_Opacity"
]

class_weights[lung_idx] *= 1.60

print("\nAdjusted Class We*ghts")


print(class_weights)

# -------------------------------------
# DENSENET121
# -------------------------------------

base_model = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(
        IMG_HEIGHT,
        IMG_WIDTH,
        3
    )
)

base_model.trainable = False

# -------------------------------------
# CLASSIFIER HEAD
# -------------------------------------

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(
    1024,
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = Dropout(0.5)(x)

x = Dense(
    768,
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = Dropout(0.4)(x)

x = Dense(
    512,
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = Dropout(0.3)(x)

outputs = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    base_model.input,
    outputs
)

# -------------------------------------
# COMPILE STAGE-1
# -------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss=CategoricalFocalCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1
    ),

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# -------------------------------------
# PHASE-1 TRAINING
# -------------------------------------

history1 = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=INITIAL_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# -------------------------------------
# PHASE-2 FINETUNING
# -------------------------------------

base_model.trainable = True

for layer in base_model.layers[:-100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_TUNE_LR
    ),
    loss=CategoricalFocalCrossentropy(),
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

history2 = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# -------------------------------------
# SAVE MODEL
# -------------------------------------

model.save(
    "models/final_model.keras"
)

print("Training Complete")

# -------------------------------------
# PLOTS
# -------------------------------------

plt.figure(figsize=(10,5))

plt.plot(history2.history["accuracy"])
plt.plot(history2.history["val_accuracy"])

plt.title("Accuracy")
plt.legend(
    ["Train","Validation"]
)

plt.savefig(
    "reports/accuracy_curve.png"
)

plt.close()

plt.figure(figsize=(10,5))

plt.plot(history2.history["loss"])
plt.plot(history2.history["val_loss"])

plt.title("Loss")
plt.legend(
    ["Train","Validation"]
)

plt.savefig(
    "reports/loss_curve.png"
)

plt.close()