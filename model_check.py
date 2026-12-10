import tensorflow as tf

model = tf.keras.models.load_model(
    "models/best_model.keras",
    compile=False
)

print(model.input_shape)