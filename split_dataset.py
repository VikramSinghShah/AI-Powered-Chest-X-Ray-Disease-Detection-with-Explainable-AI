import os
import random
import shutil

random.seed(42)

SOURCE_DATASET = "dataset"

CLASSES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

for cls in CLASSES:

    image_folder = os.path.join(
        SOURCE_DATASET,
        cls,
        "images"
    )

    images = [
        img
        for img in os.listdir(image_folder)
        if img.endswith(
            (".png", ".jpg", ".jpeg")
        )
    ]

    random.shuffle(images)

    train_end = int(len(images) * 0.7)
    val_end = int(len(images) * 0.85)

    train_images = images[:train_end]
    valid_images = images[train_end:val_end]
    test_images = images[val_end:]

    data_splits = {
        "train": train_images,
        "valid": valid_images,
        "test": test_images
    }

    for split_name, split_images in data_splits.items():

        destination = os.path.join(
            "dataset_split",
            split_name,
            cls.replace(" ", "_")
        )

        os.makedirs(
            destination,
            exist_ok=True
        )

        for image_file in split_images:

            source_file = os.path.join(
                image_folder,
                image_file
            )

            destination_file = os.path.join(
                destination,
                image_file
            )

            shutil.copy2(
                source_file,
                destination_file
            )

print("Dataset Successfully Split!")