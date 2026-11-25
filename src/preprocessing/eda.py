
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "archive (3)"
IMAGE_DIR = DATA_DIR / "colored_images"
CSV_PATH = DATA_DIR / "train.csv"

# Load dataset
df = pd.read_csv(CSV_PATH)

print("========== DATASET INFORMATION ==========")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Match CSV IDs with actual image filenames
image_paths = {
    image.stem: image
    for image in IMAGE_DIR.rglob("*.png")
}

df["image_path"] = df["id_code"].map(image_paths)
df["image_exists"] = df["image_path"].notna()

print("\n========== IMAGE VALIDATION ==========")
print("Total images:", len(df))
print("Available images:", df["image_exists"].sum())
print("Missing images:", (~df["image_exists"]).sum())

# Class distribution
class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

print("\n========== CLASS DISTRIBUTION ==========")
print(df["diagnosis"].value_counts().sort_index())

# Plot class distribution
counts = df["diagnosis"].value_counts().sort_index()

plt.figure(figsize=(9, 5))
plt.bar(
    [class_names[i] for i in counts.index],
    counts.values
)

plt.title("Diabetic Retinopathy Class Distribution")
plt.xlabel("Severity")
plt.ylabel("Number of Images")
plt.xticks(rotation=20)
plt.tight_layout()

# Save graph
output_dir = ROOT / "artifacts" / "graphs"
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(output_dir / "class_distribution.png")
plt.show()

# Inspect image dimensions
print("\n========== IMAGE DIMENSIONS ==========")

for _, row in df[df["image_exists"]].head(5).iterrows():
    with Image.open(row["image_path"]) as img:
        print(row["id_code"], img.size, img.mode)

print("\nEDA completed successfully!")
