
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "archive (3)"
IMAGE_DIR = DATA_DIR / "colored_images"
CSV_PATH = DATA_DIR / "train.csv"

# Load dataset
df = pd.read_csv(CSV_PATH)

# Match image paths
image_paths = {
    image.stem: image
    for image in IMAGE_DIR.rglob("*.png")
}

df["image_path"] = df["id_code"].map(image_paths)

# Remove missing images, if any
df = df.dropna(subset=["image_path"]).copy()

print("Total available images:", len(df))

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["diagnosis"]
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["diagnosis"]
)

# Save split CSV files
output_dir = ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)


# Prevent accidental overwriting of existing dataset splits
split_files = [
    output_dir / "train.csv",
    output_dir / "validation.csv",
    output_dir / "test.csv"
]

if any(path.exists() for path in split_files):
    raise FileExistsError(
        "Dataset splits already exist. "
        "Delete them manually only if you intentionally want to regenerate."
    )

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

# Display results
print("\n========== DATASET SPLIT RESULTS ==========")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("Total:", len(train_df) + len(val_df) + len(test_df))

print("\n========== CLASS DISTRIBUTION ==========")

for name, split in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name}:")
    print(split["diagnosis"].value_counts().sort_index())

print("\nDataset splitting completed successfully!")
