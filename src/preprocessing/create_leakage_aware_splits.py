
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "raw" / "archive (3)"
IMAGE_DIR = DATA_DIR / "colored_images"
SOURCE_CSV = DATA_DIR / "train.csv"

OUTPUT_DIR = ROOT / "data" / "processed_leakage_aware"
STAGING_DIR = ROOT / "data" / ".processed_leakage_aware_staging"

SEED = 42
SEARCH_SEEDS = range(SEED, SEED + 20)
NUM_CLASSES = 5
N_FOLDS = 10
TOP_TEMP_CANDIDATES = 5

TARGETS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

EXPECTED_OUTPUTS = {
    "train.csv",
    "validation.csv",
    "test.csv",
    "excluded_conflicting_groups.csv",
    "duplicate_group_audit.csv",
    "split_summary.json",
}


# ============================================================
# 2. HASH FUNCTION
# ============================================================

def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 3. SPLIT SCORING
# ============================================================

def score_splits(splits, targets, total_class_counts, total_records):
    """
    Lower score is better.

    Evaluates:
    - Overall image-count proportions.
    - Per-class image-count proportions.
    - Presence of all five classes in every split.
    """

    size_errors = []
    class_errors = []

    for name, split in splits.items():

        if split.empty:
            return float("inf")

        target = targets[name]

        actual_size = len(split) / total_records

        size_errors.append(
            ((actual_size - target) / target) ** 2
        )

        counts = split["diagnosis"].value_counts()

        for label in range(NUM_CLASSES):

            actual = int(counts.get(label, 0))

            if actual == 0:
                return float("inf")

            expected = total_class_counts[label] * target

            if expected <= 0:
                return float("inf")

            class_errors.append(
                ((actual - expected) / expected) ** 2
            )

    size_error = float(np.mean(size_errors))
    class_error = float(np.mean(class_errors))

    return size_error + class_error


# ============================================================
# 4. VALIDATE CONFIGURATION AND OUTPUT SAFETY
# ============================================================

if not SOURCE_CSV.is_file():
    raise FileNotFoundError(f"Source CSV not found: {SOURCE_CSV}")

if not IMAGE_DIR.is_dir():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

if not OUTPUT_DIR.is_dir():
    raise FileNotFoundError(
        f"Expected previously created output directory: {OUTPUT_DIR}"
    )

if any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty. Nothing will be overwritten: {OUTPUT_DIR}"
    )

if STAGING_DIR.exists():
    raise FileExistsError(
        f"Staging directory already exists. Inspect it before proceeding: "
        f"{STAGING_DIR}"
    )


# ============================================================
# 5. LOAD AND VALIDATE SOURCE DATA
# ============================================================

df = pd.read_csv(SOURCE_CSV)

required_columns = {"id_code", "diagnosis"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Source CSV must contain: {sorted(required_columns)}"
    )

df = df[["id_code", "diagnosis"]].copy()

if df.isna().any().any():
    raise ValueError("Source CSV contains missing IDs or labels.")

df["id_code"] = df["id_code"].astype(str).str.strip()

if (df["id_code"] == "").any():
    raise ValueError("Empty image IDs found.")

if df["id_code"].duplicated().any():
    raise ValueError("Duplicate IDs found in source CSV.")

numeric_labels = pd.to_numeric(df["diagnosis"], errors="raise")

if not np.all(numeric_labels == numeric_labels.astype(int)):
    raise ValueError("Diagnosis labels must be integers.")

df["diagnosis"] = numeric_labels.astype(int)

if set(df["diagnosis"].unique()) != set(range(NUM_CLASSES)):
    raise ValueError(
        "Expected exactly the five diagnosis labels: 0, 1, 2, 3, 4."
    )


# ============================================================
# 6. MATCH SOURCE RECORDS TO IMAGE FILES
# ============================================================

image_paths = {}

for path in IMAGE_DIR.rglob("*.png"):

    if path.stem in image_paths:
        raise ValueError(
            f"More than one image has ID {path.stem}"
        )

    image_paths[path.stem] = path.resolve()

source_ids = set(df["id_code"])
image_ids = set(image_paths)

missing_ids = source_ids - image_ids
unexpected_ids = image_ids - source_ids

if missing_ids:
    raise ValueError(
        f"Missing images for {len(missing_ids)} source IDs."
    )

if unexpected_ids:
    raise ValueError(
        f"{len(unexpected_ids)} image IDs are absent from source CSV."
    )

df["image_path"] = df["id_code"].map(
    lambda image_id: str(image_paths[image_id])
)


# ============================================================
# 7. COMPUTE EXACT IMAGE HASHES
# ============================================================

print("Calculating SHA256 hashes for all source images...")

hashes = []

for index, path in enumerate(df["image_path"], start=1):

    hashes.append(calculate_sha256(path))

    if index % 500 == 0:
        print(f"Hashed {index}/{len(df)} images")

df["sha256"] = hashes

print("SHA256 calculation completed.")


# ============================================================
# 8. BUILD DUPLICATE GROUPS
# ============================================================

groups = defaultdict(list)

for row in df.itertuples(index=False):
    groups[row.sha256].append(row)

usable_records = []
excluded_records = []
duplicate_audit = []

for digest, records in groups.items():

    labels = sorted(set(record.diagnosis for record in records))

    conflicting = len(labels) > 1

    if conflicting:

        for record in records:
            excluded_records.append({
                "id_code": record.id_code,
                "diagnosis": record.diagnosis,
                "image_path": record.image_path,
                "sha256": digest,
                "group_size": len(records),
                "reason": "Exact duplicate group has conflicting labels",
            })

        assigned_split = "excluded"

    else:

        assigned_split = None

        for record in records:
            usable_records.append({
                "id_code": record.id_code,
                "diagnosis": labels[0],
                "image_path": record.image_path,
                "sha256": digest,
            })

    duplicate_audit.append({
        "sha256": digest,
        "group_size": len(records),
        "image_ids": "|".join(
            sorted(record.id_code for record in records)
        ),
        "labels": "|".join(map(str, labels)),
        "is_duplicate": len(records) > 1,
        "conflicting_labels": conflicting,
        "assigned_split": assigned_split,
    })


usable_df = pd.DataFrame(
    usable_records,
    columns=["id_code", "diagnosis", "image_path", "sha256"],
)

excluded_df = pd.DataFrame(
    excluded_records,
    columns=[
        "id_code",
        "diagnosis",
        "image_path",
        "sha256",
        "group_size",
        "reason",
    ],
)

if usable_df.empty:
    raise ValueError("No usable images remain after conflict exclusion.")

if len(usable_df) + len(excluded_df) != len(df):
    raise AssertionError("Source-record accounting failed.")

if usable_df["id_code"].duplicated().any():
    raise AssertionError("Duplicate IDs found after grouping.")

print("\n========== DUPLICATE AUDIT ==========")
print("Source records:", len(df))
print("Unique image contents:", len(groups))
print("Duplicate groups:", sum(len(v) > 1 for v in groups.values()))
print(
    "Conflicting groups:",
    sum(
        len(set(record.diagnosis for record in v)) > 1
        for v in groups.values()
    ),
)
print("Excluded records:", len(excluded_df))
print("Usable records:", len(usable_df))


# ============================================================
# 9. CHECK GROUP COUNTS FOR STRATIFICATION
# ============================================================

group_df = (
    usable_df.groupby("sha256")
    .agg(
        diagnosis=("diagnosis", "first"),
        group_size=("id_code", "count"),
    )
    .reset_index()
)

group_counts = (
    group_df.groupby("diagnosis")["sha256"]
    .nunique()
    .reindex(range(NUM_CLASSES), fill_value=0)
)

print("\nUnique groups per class:")
print(group_counts)

if (group_counts < N_FOLDS).any():
    raise ValueError(
        "At least one class has fewer than 10 independent image groups. "
        "The configured 10-fold candidate search is not suitable. "
        "No splits have been written."
    )

total_class_counts = (
    usable_df["diagnosis"]
    .value_counts()
    .reindex(range(NUM_CLASSES), fill_value=0)
    .to_dict()
)

total_records = len(usable_df)


# ============================================================
# 10. SEARCH FOR GOOD GROUP-AWARE SPLITS
# ============================================================

print("\nSearching for group-aware stratified splits...")

best_score = float("inf")
best_splits = None
best_seed = None

for seed in SEARCH_SEEDS:

    first_splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    folds = list(
        first_splitter.split(
            usable_df,
            usable_df["diagnosis"],
            groups=usable_df["sha256"],
        )
    )

    # Each of the 10 folds is approximately 10%.
    # Try every combination of 3 folds as the 30% temporary set.
    temp_candidates = []

    for fold_indices in combinations(range(N_FOLDS), 3):

        temp_indices = np.concatenate([
            folds[i][1] for i in fold_indices
        ])

        train_indices = np.setdiff1d(
            np.arange(len(usable_df)),
            temp_indices,
        )

        candidate_train = usable_df.iloc[train_indices]
        candidate_temp = usable_df.iloc[temp_indices]

        candidate_score = score_splits(
            {
                "train": candidate_train,
                "validation": candidate_temp,
            },
            {
                "train": TARGETS["train"],
                "validation": 0.30,
            },
            total_class_counts,
            total_records,
        )

        if np.isfinite(candidate_score):
            temp_candidates.append((
                candidate_score,
                candidate_temp["sha256"].unique().tolist(),
            ))

    if not temp_candidates:
        continue

    temp_candidates.sort(key=lambda item: item[0])

    # Test only the best temporary-set candidates with a second
    # stratified group split. This limits unnecessary computation.
    for candidate_number, (_, candidate_hashes) in enumerate(
        temp_candidates[:TOP_TEMP_CANDIDATES]
    ):

        candidate_hashes = set(candidate_hashes)

        candidate_train = usable_df[
            ~usable_df["sha256"].isin(candidate_hashes)
        ].copy()

        candidate_temp = usable_df[
            usable_df["sha256"].isin(candidate_hashes)
        ].copy()

        second_splitter = StratifiedGroupKFold(
            n_splits=2,
            shuffle=True,
            random_state=seed + 1000 + candidate_number,
        )

        try:
            second_folds = list(
                second_splitter.split(
                    candidate_temp,
                    candidate_temp["diagnosis"],
                    groups=candidate_temp["sha256"],
                )
            )
        except ValueError:
            continue

        for val_indices, test_indices in second_folds:

            candidate_val = candidate_temp.iloc[val_indices].copy()
            candidate_test = candidate_temp.iloc[test_indices].copy()

            candidate_splits = {
                "train": candidate_train,
                "validation": candidate_val,
                "test": candidate_test,
            }

            candidate_score = score_splits(
                candidate_splits,
                TARGETS,
                total_class_counts,
                total_records,
            )

            if candidate_score < best_score:

                best_score = candidate_score
                best_seed = seed

                best_splits = {
                    name: split.copy()
                    for name, split in candidate_splits.items()
                }

    print(f"Completed candidate search seed {seed}.")


if best_splits is None:
    raise RuntimeError(
        "No valid three-way split containing all five classes was found. "
        "No output files have been written."
    )


# ============================================================
# 11. FINAL INDEPENDENT VALIDATION
# ============================================================

for name, split in best_splits.items():

    if split.empty:
        raise AssertionError(f"{name} split is empty.")

    if split["id_code"].duplicated().any():
        raise AssertionError(f"Duplicate IDs in {name} split.")

    if set(split["diagnosis"].unique()) != set(range(NUM_CLASSES)):
        raise AssertionError(f"Missing classes in {name} split.")


hash_sets = {
    name: set(split["sha256"])
    for name, split in best_splits.items()
}

overlaps = {
    "train_validation": len(
        hash_sets["train"] & hash_sets["validation"]
    ),
    "train_test": len(
        hash_sets["train"] & hash_sets["test"]
    ),
    "validation_test": len(
        hash_sets["validation"] & hash_sets["test"]
    ),
}

if any(value != 0 for value in overlaps.values()):
    raise AssertionError(
        f"Duplicate image leakage detected: {overlaps}"
    )

assigned_ids = set()

for split in best_splits.values():
    assigned_ids.update(split["id_code"])

excluded_ids = set(excluded_df["id_code"])

if assigned_ids & excluded_ids:
    raise AssertionError("An excluded record entered a split.")

if assigned_ids | excluded_ids != source_ids:
    raise AssertionError(
        "Not all original source records are accounted for."
    )

if sum(len(split) for split in best_splits.values()) != len(usable_df):
    raise AssertionError("Split record counts do not add up.")


# ============================================================
# 12. BUILD AUDIT AND SUMMARY REPORTS
# ============================================================

hash_to_split = {}

for name, split in best_splits.items():
    for digest in split["sha256"].unique():
        hash_to_split[digest] = name

for record in duplicate_audit:
    digest = record["sha256"]

    if record["conflicting_labels"]:
        record["assigned_split"] = "excluded"
    else:
        record["assigned_split"] = hash_to_split[digest]

duplicate_audit_df = pd.DataFrame(duplicate_audit)

summary = {
    "method": "SHA256 grouped StratifiedGroupKFold candidate search",
    "seed_start": SEED,
    "seed_end": SEED + len(SEARCH_SEEDS) - 1,
    "selected_seed": int(best_seed),
    "best_split_score": float(best_score),
    "target_proportions": TARGETS,
    "source_records": int(len(df)),
    "unique_image_contents": int(len(groups)),
    "duplicate_groups": int(
        sum(len(records) > 1 for records in groups.values())
    ),
    "conflicting_groups_excluded": int(
        sum(
            len(set(record.diagnosis for record in records)) > 1
            for records in groups.values()
        )
    ),
    "excluded_records": int(len(excluded_df)),
    "usable_records": int(len(usable_df)),
    "hash_overlap": overlaps,
    "splits": {},
}

for name, split in best_splits.items():

    summary["splits"][name] = {
        "images": int(len(split)),
        "proportion": float(len(split) / total_records),
        "unique_hash_groups": int(split["sha256"].nunique()),
        "class_distribution": {
            str(label): int(count)
            for label, count in (
                split["diagnosis"]
                .value_counts()
                .sort_index()
                .items()
            )
        },
    }



# ============================================================
# 13. STAGE AND PUBLISH OUTPUTS SAFELY
# ============================================================

STAGING_DIR.mkdir(parents=False, exist_ok=False)

published_files = []

try:
    # Write all outputs into a separate staging directory first.
    for name, split in best_splits.items():
        output = split.drop(columns=["sha256"])

        output.to_csv(
            STAGING_DIR / f"{name}.csv",
            index=False,
        )

    excluded_df.to_csv(
        STAGING_DIR / "excluded_conflicting_groups.csv",
        index=False,
    )

    duplicate_audit_df.to_csv(
        STAGING_DIR / "duplicate_group_audit.csv",
        index=False,
    )

    with open(
        STAGING_DIR / "split_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # Verify that all expected files were staged.
    staged_files = {
        path.name for path in STAGING_DIR.iterdir()
        if path.is_file()
    }

    if staged_files != EXPECTED_OUTPUTS:
        raise AssertionError(
            f"Unexpected staged output files: {staged_files}"
        )

    # Verify that every staged file is non-empty.
    for path in STAGING_DIR.iterdir():
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(
                f"Missing or empty staged output: {path}"
            )

    # Refuse to publish if the destination changed.
    if not OUTPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Output directory disappeared: {OUTPUT_DIR}"
        )

    if any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is no longer empty. "
            "Refusing to overwrite anything."
        )

    # Move files individually into the existing output directory.
    # If a move fails, remove only files published by this run.
    for filename in sorted(EXPECTED_OUTPUTS):
        source = STAGING_DIR / filename
        destination = OUTPUT_DIR / filename

        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing file: {destination}"
            )

        os.replace(source, destination)
        published_files.append(destination)

    # Verify the final destination contents.
    final_files = {
        path.name for path in OUTPUT_DIR.iterdir()
        if path.is_file()
    }

    if final_files != EXPECTED_OUTPUTS:
        raise AssertionError(
            f"Final output verification failed: {final_files}"
        )

    for path in OUTPUT_DIR.iterdir():
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(
                f"Missing or empty published output: {path}"
            )

    # Remove the now-empty staging directory.
    STAGING_DIR.rmdir()

except Exception:
    # Roll back only files created by this execution.
    for path in published_files:
        if path.exists():
            path.unlink()

    # Clean up this run's staging directory.
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)

    raise


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n========== LEAKAGE-AWARE SPLIT RESULTS ==========")

for name, split in best_splits.items():

    print(f"\n{name.upper()}")
    print("Images:", len(split))
    print("Proportion:", f"{len(split) / total_records:.2%}")
    print("Unique hash groups:", split["sha256"].nunique())
    print("Class distribution:")
    print(split["diagnosis"].value_counts().sort_index())

print("\n========== FINAL VERIFICATION ==========")
print("SHA256 overlap:", overlaps)
print("Source records accounted for:", len(assigned_ids) + len(excluded_ids))
print("Conflicting-label records excluded:", len(excluded_df))
print("Selected seed:", best_seed)
print("Split score:", best_score)
print("All five classes present in all splits: PASSED")
print("No duplicate hashes across splits: PASSED")
print("No source records lost: PASSED")
print("Output directory:", OUTPUT_DIR)
print("\nLeakage-aware splitting completed successfully.")
