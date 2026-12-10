import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image

from config import *

# -------------------------
# Load Model
# -------------------------

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# DenseNet121 final convolution layer

last_conv_layer_name = "conv5_block16_concat"

print(
    "Using Layer:",
    last_conv_layer_name
)

# -------------------------
# Prepare Image
# -------------------------

def load_image(img_path):

    img = image.load_img(
        img_path,
        target_size=IMAGE_SIZE
    )

    img_array = image.img_to_array(img)

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    return img_array

# -------------------------
# Generate Heatmap
# -------------------------

def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name
):

    grad_model = tf.keras.Model(
    inputs=model.input,
    outputs=[
        model.get_layer(
            last_conv_layer_name
        ).output,
        model.output
    ]
)

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array
        )

        pred_index = tf.argmax(
            predictions[0]
        )

        class_channel = predictions[
            :, pred_index
        ]

    grads = tape.gradient(
        class_channel,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0,1,2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(
        heatmap,
        0
    ) / tf.math.reduce_max(
        heatmap
    )

    return heatmap.numpy()

# -------------------------
# Overlay Heatmap
# -------------------------

def save_gradcam(
    img_path,
    output_path="gradcam_result.jpg"
):

    img_array = load_image(
        img_path
    )

    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer_name
    )

    original = cv2.imread(
        img_path
    )

    original = cv2.resize(
        original,
        IMAGE_SIZE
    )

    heatmap = cv2.resize(
        heatmap,
        (
            original.shape[1],
            original.shape[0]
        )
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    superimposed_img = cv2.addWeighted(
    original,
    0.75,
    heatmap,
    0.25,
    0
)

    cv2.imwrite(
        output_path,
        superimposed_img
    )

    print(
        f"Saved: {output_path}"
    )

    return output_path