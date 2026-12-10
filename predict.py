import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image

from config import *

# =====================================
# LOAD MODEL
# =====================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# =====================================
# IMAGE LOADER
# =====================================

def prepare_image(img_path):

    img = image.load_img(
        img_path,
        target_size=IMAGE_SIZE
    )

    img_array = image.img_to_array(
        img
    )

    img_array = img_array / 255.0

    return img_array


# =====================================
# TTA PREDICTION
# =====================================

def predict_xray(image_path):

    img = prepare_image(
        image_path
    )

    # Original

    original = img

    # Horizontal Flip

    flipped = np.fliplr(
        img
    )

    # Slight Brightness Increase

    brighter = np.clip(
        img * 1.10,
        0,
        1
    )

    # Slight Brightness Decrease

    darker = np.clip(
        img * 0.90,
        0,
        1
    )

    tta_images = [

        original,

        flipped,

        brighter,

        darker
    ]

    predictions = []

    for item in tta_images:

        item = np.expand_dims(
            item,
            axis=0
        )

        pred = model.predict(
            item,
            verbose=0
        )[0]

        predictions.append(pred)

    # =================================
    # AVERAGE ALL PREDICTIONS
    # =================================

    predictions = np.mean(
        predictions,
        axis=0
    )

    # =================================
    # TOP CLASS
    # =================================

    top_class_index = np.argmax(
        predictions
    )

    predicted_class = CLASS_NAMES[
        top_class_index
    ]

    confidence = float(
        predictions[top_class_index]
    )

    sorted_probs = np.sort(
        predictions
    )

    difference = float(
        sorted_probs[-1] - sorted_probs[-2]
    )

    # =================================
    # CONFIDENCE LOGIC
    # =================================

    if confidence >= 0.90 and difference >= 0.20:

        confidence_level = "High"

        final_prediction = predicted_class

    elif confidence >= 0.80 and difference >= 0.15:

        confidence_level = "Medium"

        final_prediction = predicted_class

    else:

        confidence_level = "Low"

        final_prediction = "Uncertain"

    # =================================
    # TOP 3 PREDICTIONS
    # =================================

    top3_predictions = sorted(
        zip(
            CLASS_NAMES,
            predictions
        ),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    return (

        final_prediction,

        confidence,

        confidence_level,

        predicted_class,

        top3_predictions,

        difference
    )