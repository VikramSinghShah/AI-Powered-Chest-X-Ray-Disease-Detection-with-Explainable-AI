import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator
)

from config import *

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

test_generator = test_datagen.flow_from_directory(
    "dataset_split/test",
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

preds = model.predict(
    test_generator,
    verbose=1
)

pred_classes = np.argmax(
    preds,
    axis=1
)

print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        test_generator.classes,
        pred_classes,
        target_names=list(
            test_generator.class_indices.keys()
        )
    )
)

print("\nCONFUSION MATRIX\n")

print(
    confusion_matrix(
        test_generator.classes,
        pred_classes
    )
)