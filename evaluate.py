import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import *

# LOAD MODEL

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# TEST DATA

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

# PREDICTIONS

pred_probs = model.predict(
    test_generator
)

y_pred = np.argmax(
    pred_probs,
    axis=1
)

y_true = test_generator.classes


# OVERALL METRICS

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

auc = roc_auc_score(
    tf.keras.utils.to_categorical(y_true),
    pred_probs,
    multi_class="ovr"
)

print("\nModel Evaluation")
print("-"*50)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"AUC       : {auc:.4f}")


# CLASSIFICATION REPORT

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)

with open(
    "reports/classification_report.txt",
    "w"
) as file:
    file.write(report)


# REPORT DICTIONARY

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)


# LUNG OPACITY PERFORMANCE

print("\nLUNG OPACITY PERFORMANCE")
print("=" * 60)

print(
    f"Precision : {report_dict['Lung_Opacity']['precision']:.4f}"
)

print(
    f"Recall    : {report_dict['Lung_Opacity']['recall']:.4f}"
)

print(
    f"F1 Score  : {report_dict['Lung_Opacity']['f1-score']:.4f}"
)

print(
    f"Support   : {report_dict['Lung_Opacity']['support']}"
)



# CONFUSION MATRIX

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix")
print(cm)


# Confussion  Martix Visualization Saved.

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=200)
plt.close()