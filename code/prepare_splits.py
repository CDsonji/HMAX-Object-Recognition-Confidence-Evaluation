import os
import numpy as np
import pandas as pd

METADATA_PATH = "data/metadata.csv"
MANIFEST_PATH = "data/experiment_manifest.csv"
SEED = 42

TRIALS_PER_BLOCK = 120
GROUPS_ORDER = ["closebody", "farbody", "heads", "mediumbody"]
CLASSES_ORDER = ["Animal", "Non-Animal"]

GROUP_TO_CATEGORY = {
    "heads": "Head",
    "head": "Head",
    "closebody": "Near-Body",
    "close-body": "Near-Body",
    "nearbody": "Near-Body",
    "mediumbody": "Middle-Body",
    "medium-body": "Middle-Body",
    "middlebody": "Middle-Body",
    "farbody": "Far-Body",
    "far-body": "Far-Body",
}


def sample_stratified_block(pool_df, block_num, condition, rng, n_trials=TRIALS_PER_BLOCK):
    """Builds a 120-trial block stratified equally across the 4 groups and 2 categories, then shuffled."""
    n_groups = len(GROUPS_ORDER)
    n_classes = len(CLASSES_ORDER)
    assert n_trials % n_groups == 0, "TRIALS_PER_BLOCK must be divisible by the number of groups."
    per_group = n_trials // n_groups  # 30 per group
    assert per_group % n_classes == 0, "Trials per group must be divisible by the number of classes."
    per_group_class = per_group // n_classes  # 15 per group per class (60 Animal + 60 Non-Animal)

    parts = []
    for grp in GROUPS_ORDER:
        grp_df = pool_df[pool_df["group_norm"] == grp]
        assert len(grp_df) > 0, f"No rows found for group '{grp}' in split '{condition}' pool."

        for cls_label in CLASSES_ORDER:
            sub = grp_df[grp_df["true_label"] == cls_label]
            assert len(sub) > 0, f"No rows found for group '{grp}', class '{cls_label}'."
            replace = len(sub) < per_group_class
            chosen_idx = rng.choice(sub.index.values, size=per_group_class, replace=replace)
            parts.append(pool_df.loc[chosen_idx])

    block_df = pd.concat(parts, ignore_index=True)
    # Random permutation of labels and categories within the block
    perm = rng.permutation(len(block_df))
    block_df = block_df.iloc[perm].reset_index(drop=True)

    block_df["block"] = block_num
    block_df["condition"] = condition

    if condition == "noise":
        block_df["rotation_deg"] = 0.0
        block_df["noise_seed"] = rng.integers(1000, 999999, size=len(block_df))
    elif condition == "rotation":
        block_df["rotation_deg"] = rng.uniform(-180.0, 180.0, size=len(block_df)).round(2)
        block_df["noise_seed"] = -1
    else:
        block_df["rotation_deg"] = 0.0
        block_df["noise_seed"] = -1

    return block_df


def main():
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            f"Metadata file not found at '{METADATA_PATH}'. Run the dataset download/split script first."
        )

    df = pd.read_csv(METADATA_PATH)
    expected_cols = {"image_id", "split", "group", "class_name", "label", "filepath"}
    missing = expected_cols - set(df.columns)
    assert not missing, f"Missing expected columns in {METADATA_PATH}: {missing}"

    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df["model_split"] = df["split"]
    df["group_norm"] = df["group"].astype(str).str.strip().str.lower()
    df["true_label_int"] = df["label"].astype(int)
    df["true_label"] = np.where(df["true_label_int"] == 1, "Animal", "Non-Animal")
    df["category"] = df["group_norm"].map(GROUP_TO_CATEGORY).fillna(df["group"].astype(str))
    df["stimulus_id"] = df["image_id"]

    rng = np.random.default_rng(SEED)

    # Keep all 600 train items intact across blocks 1-5 (120 per block) without random subsampling
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()
    assert len(train_df) == 600, f"Expected 600 train rows, got {len(train_df)}"
    assert len(test_df) == 600, f"Expected 600 test rows, got {len(test_df)}"

    # Partition train_df (600 rows) into 5 disjoint stratified 120-trial blocks
    train_block_chunks = []
    for grp in GROUPS_ORDER:
        for cls_label in CLASSES_ORDER:
            sub = train_df[(train_df["group_norm"] == grp) & (train_df["true_label"] == cls_label)]
            shuffled_idx = rng.permutation(sub.index.values)
            # 75 per group-class across 5 blocks -> 15 per block
            chunks = np.array_split(shuffled_idx, 5)
            for b_idx, c_idx in enumerate(chunks):
                train_block_chunks.append((b_idx + 1, train_df.loc[c_idx]))

    block_dfs = []
    for b in range(1, 6):
        b_part = pd.concat([chunk for blk, chunk in train_block_chunks if blk == b], ignore_index=True)
        b_part = b_part.iloc[rng.permutation(len(b_part))].reset_index(drop=True)
        b_part["block"] = b
        b_part["condition"] = "original"
        b_part["rotation_deg"] = 0.0
        b_part["noise_seed"] = -1
        block_dfs.append(b_part)

    # Blocks 6-8: Held-out Test (Original, 3 blocks x 120 trials)
    for b in range(6, 9):
        block_dfs.append(sample_stratified_block(test_df, b, "original", rng))

    # Blocks 9-10: Bonus Task 1 — Gaussian Noise (2 blocks x 120 trials)
    for b in range(9, 11):
        block_dfs.append(sample_stratified_block(test_df, b, "noise", rng))

    # Blocks 11-12: Bonus Task 2 — Random Rotation (2 blocks x 120 trials)
    for b in range(11, 13):
        block_dfs.append(sample_stratified_block(test_df, b, "rotation", rng))

    manifest = pd.concat(block_dfs, ignore_index=True)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)

    print(f"Saved {len(manifest)} trials across 12 blocks to {MANIFEST_PATH}")
    print("\nCounts per block, group, and true_label:")
    print(manifest.groupby(["block", "group_norm", "true_label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()