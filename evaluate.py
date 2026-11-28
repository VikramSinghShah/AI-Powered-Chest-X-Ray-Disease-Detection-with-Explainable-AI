# evaluate.py

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import *

# ------------------------------------
# Load Model
# ------------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

# ------------------------------------
# Test Generator
# ------------------------------------

test_datagen = ImageDataGenerator(
    rescale=1./255
)

test_generator = test_datagen.flow_from_directory(
    "dataset_split/test",
    target_size=IMAGE_SIZE,
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# ------------------------------------
# Predictions
# ------------------------------------

predictions = model.predict(test_generator)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = test_generator.classes

# ------------------------------------
# Metrics
# ------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted"
)

print("\nModel Evaluation")
print("-"*50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# ------------------------------------
# Classification Report
# ------------------------------------

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES
)

print("\nClassification Report\n")
print(report)

# Save Report

with open(
    "reports/classification_report.txt",
    "w"
) as file:

    file.write(report)

# ------------------------------------
# Confusion Matrix
# ------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.savefig(
    "reports/confusion_matrix.png"
)

plt.show()

print(
    "\nEvaluation Complete"
)