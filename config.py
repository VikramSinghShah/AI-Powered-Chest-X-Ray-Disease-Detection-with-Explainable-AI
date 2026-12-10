IMG_HEIGHT = 384
IMG_WIDTH = 384

IMAGE_SIZE = (IMG_HEIGHT, IMG_WIDTH)

BATCH_SIZE = 16

INITIAL_EPOCHS = 10

FINE_TUNE_EPOCHS = 25

LEARNING_RATE = 1e-4

FINE_TUNE_LR = 1e-5

NUM_CLASSES = 4

MODEL_PATH = "models/best_model.keras"

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral_Pneumonia"
]