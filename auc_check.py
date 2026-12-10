import tensorflow as tf
import numpy as np

from sklearn.metrics import roc_auc_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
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

y_pred = model.predict(
    test_generator,
    verbose=1
)

y_true = test_generator.labels

y_true = tf.keras.utils.to_categorical(
    y_true,
    num_classes=NUM_CLASSES
)

auc = roc_auc_score(
    y_true,
    y_pred,
    multi_class="ovr"
)

print(f"\nAUC Score: {auc:.4f}")