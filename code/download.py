import os
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_NAME = "Serrelab/SerreOlivaPoggio-PNAS07"
BASE_DIR = "data"
TRAIN_SIZE = 600
RANDOM_SEED = 42

# 4 equal groups (25% each = 300 images per group -> 150 Animal + 150 Non-Animal)
GROUPS = ["closebody", "farbody", "heads", "mediumbody"]


def normalize_group(raw_val, fallback_idx):
    s = str(raw_val).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    mapping = {
        "closebody": "closebody",
        "nearbody": "closebody",
        "farbody": "farbody",
        "head": "heads",
        "heads": "heads",
        "mediumbody": "mediumbody",
        "middlebody": "mediumbody",
        "midbody": "mediumbody",
    }
    if s in mapping:
        return mapping[s]
    # Fallback if group is encoded as index 0..3 or ordered in 300-image blocks
    if s.isdigit() and int(s) in range(len(GROUPS)):
        return GROUPS[int(s)]
    return GROUPS[(fallback_idx % 1200) // 300]


def normalize_binary_class(raw_val, label_feature, fallback_idx, pos_within_group):
    if hasattr(label_feature, "int2str") and isinstance(raw_val, int):
        label_str = label_feature.int2str(raw_val).strip().lower()
    else:
        label_str = str(raw_val).strip().lower()

    if "non" in label_str or label_str in ("0", "distractor", "negative", "neg"):
        return "non-animal", 0
    if "animal" in label_str or label_str in ("1", "positive", "pos"):
        return "animal", 1

    # Fallback if class isn't explicitly named: half of each 150-image group is non-animal / animal
    if pos_within_group is not None:
        is_animal = 1 if pos_within_group >= 75 else 0
    else:
        is_animal = 1 if fallback_idx >= 600 else 0
    return ("animal" if is_animal == 1 else "non-animal"), is_animal


def main():
    ds = load_dataset(DATASET_NAME)
    print("Available splits in HF dataset:", list(ds.keys()))

    # Flatten all records (typically all under 'train')
    raw_items = []
    for hf_split_name, split_ds in ds.items():
        label_feature = split_ds.features.get("label")
        if len(split_ds) > 0:
            print("Sample features:", split_ds.features)
            print("Sample row keys:", list(split_ds[0].keys()))

        for idx, row in enumerate(split_ds):
            raw_group = (
                row.get("category")
                or row.get("subcategory")
                or row.get("distance")
                or row.get("group")
                or row.get("label")
            )
            group_name = normalize_group(raw_group, idx)

            raw_cls = (
                row.get("class")
                or row.get("is_animal")
                or row.get("target")
                or row.get("label")
            )
            class_name, class_int = normalize_binary_class(
                raw_cls, label_feature, idx, pos_within_group=None
            )

            raw_items.append({
                "hf_split": hf_split_name,
                "hf_idx": idx,
                "image": row["image"],
                "group": group_name,
                "class_name": class_name,
                "class_int": class_int,
            })

    df_meta = pd.DataFrame(raw_items)

    # If class_name wasn't explicitly found in metadata, enforce 50/50 split within each group
    if df_meta["class_name"].nunique() == 1:
        for grp, idxs in df_meta.groupby("group").groups.items():
            ordered = sorted(list(idxs))
            half = len(ordered) // 2
            for pos, r_idx in enumerate(ordered):
                is_ani = 1 if pos >= half else 0
                df_meta.loc[r_idx, "class_int"] = is_ani
                df_meta.loc[r_idx, "class_name"] = "animal" if is_ani == 1 else "non-animal"

    # Stratified split into 600 train and 600 test across (group, class_name)
    strata = df_meta["group"] + "_" + df_meta["class_name"]
    train_idx, test_idx = train_test_split(
        df_meta.index.values,
        train_size=TRAIN_SIZE,
        test_size=len(df_meta) - TRAIN_SIZE,
        stratify=strata,
        random_state=RANDOM_SEED,
    )

    df_meta["split"] = ""
    df_meta.loc[train_idx, "split"] = "train"
    df_meta.loc[test_idx, "split"] = "test"

    records = []
    # Counter per (split, group, class_name) for clean sequential filenames
    counters = {}

    for row_idx, item in df_meta.iterrows():
        split_name = item["split"]
        group_name = item["group"]
        class_name = item["class_name"]

        key = (split_name, group_name, class_name)
        seq_num = counters.get(key, 0)
        counters[key] = seq_num + 1

        # Example path: data/train/heads/animal/train_heads_animal_0000.png
        sub_dir = os.path.join(BASE_DIR, split_name, group_name, class_name)
        os.makedirs(sub_dir, exist_ok=True)

        image_id = f"{split_name}_{group_name}_{class_name}_{seq_num:04d}"
        filename = f"{image_id}.png"
        filepath = os.path.join(sub_dir, filename)

        img_gray = item["image"].convert("L").resize((256, 256))
        img_gray.save(filepath)

        records.append({
            "image_id": image_id,
            "split": split_name,
            "group": group_name,
            "class_name": class_name,
            "label": item["class_int"],
            "hf_idx": item["hf_idx"],
            "filepath": os.path.normpath(filepath),
        })

    out_df = pd.DataFrame(records)
    csv_path = os.path.join(BASE_DIR, "metadata.csv")
    out_df.to_csv(csv_path, index=False)

    print(f"\nSaved {len(out_df)} images to '{BASE_DIR}/' and metadata to '{csv_path}'")
    print("\nStratified counts by split, group, and class:")
    print(out_df.groupby(["split", "group", "class_name"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()