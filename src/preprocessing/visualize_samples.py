
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "raw" / "archive (3)"
IMAGE_DIR = DATA_DIR / "colored_images"
CSV_PATH = DATA_DIR / "train.csv"


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

print("========== DATASET INFORMATION ==========")
print("Total records:", len(df))


# --------------------------------------------------
# MATCH IMAGE FILENAMES
# --------------------------------------------------

image_paths = {
    image.stem: image
    for image in IMAGE_DIR.rglob("*.png")
}

df["image_path"] = df["id_code"].map(image_paths)

print("Available images:", df["image_path"].notna().sum())
print("Missing images:", df["image_path"].isna().sum())


# --------------------------------------------------
# SEVERITY LABELS
# --------------------------------------------------

class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}


# --------------------------------------------------
# VISUALIZE SAMPLE IMAGES
# --------------------------------------------------

fig, axes = plt.subplots(
    5,
    3,
    figsize=(12, 18)
)

for class_id in range(5):

    # Select images belonging to the current class
    samples = df[
        (df["diagnosis"] == class_id) &
        (df["image_path"].notna())
    ]

    # Select up to three reproducible samples
    samples = samples.sample(
        n=min(3, len(samples)),
        random_state=42
    )

    for col, (_, row) in enumerate(samples.iterrows()):

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        axes[class_id, col].imshow(image)

        axes[class_id, col].set_title(
            f"{class_names[class_id]} (Grade {class_id})"
        )

        axes[class_id, col].axis("off")

    # Hide unused subplot positions
    for col in range(len(samples), 3):
        axes[class_id, col].axis("off")


# --------------------------------------------------
# FIGURE FORMATTING
# --------------------------------------------------

plt.suptitle(
    "Diabetic Retinopathy - Sample Images by Severity",
    fontsize=16
)

plt.tight_layout()


# --------------------------------------------------
# SAVE VISUALIZATION
# --------------------------------------------------

output_dir = ROOT / "artifacts" / "graphs"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = output_dir / "retinal_samples.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# COMPLETION MESSAGE
# --------------------------------------------------

print("\n========== VISUALIZATION RESULTS ==========")
print("Visualization saved successfully!")
print("File:", output_path)

print("\nRetinal image visualization completed!")
