# config.py

IMG_HEIGHT = 224
IMG_WIDTH = 224

IMAGE_SIZE = (IMG_HEIGHT, IMG_WIDTH)

BATCH_SIZE = 32

EPOCHS = 15

LEARNING_RATE = 0.001

NUM_CLASSES = 4

MODEL_PATH = "models/best_model.keras"

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral_Pneumonia"
]