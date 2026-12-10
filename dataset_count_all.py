import os

for split in [
    "train",
    "valid",
    "test"
]:

    print(f"\n{split.upper()}")

    path = f"dataset_split/{split}"

    for cls in sorted(
        os.listdir(path)
    ):

        count = len(
            os.listdir(
                os.path.join(path, cls)
            )
        )

        print(
            f"{cls}: {count}"
        )