import os

base = "dataset_split/train"

print("\nTRAIN DATASET")

for cls in os.listdir(base):

    count = len(
        os.listdir(
            os.path.join(base, cls)
        )
    )

    print(
        f"{cls}: {count}"
    )