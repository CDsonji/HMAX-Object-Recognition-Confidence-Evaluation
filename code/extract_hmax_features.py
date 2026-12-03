import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
import pytorch_hmax.hmax as hmax

MANIFEST_PATH = "data/experiment_manifest.csv"  # falls back to "experiment.manifest.csv" if needed
PATCH_SET_PATH = "pytorch_hmax/universal_patch_set.mat"
OUT_DIR = "results/hmax_features"

NATIVE_SIZE = 256
BATCH_SIZE = 32
SEED = 42

GROUP_TO_CATEGORY = {
    "heads": "Head",
    "head": "Head",
    "closebody": "Near-Body",
    "close-body": "Near-Body",
    "nearbody": "Near-Body",
    "near-body": "Near-Body",
    "mediumbody": "Middle-Body",
    "medium-body": "Middle-Body",
    "middlebody": "Middle-Body",
    "middle-body": "Middle-Body",
    "farbody": "Far-Body",
    "far-body": "Far-Body",
}


def resolve_manifest_path(default_path: str) -> str:
    if os.path.exists(default_path):
        return default_path
    alt_path = "experiment.manifest.csv"
    if os.path.exists(alt_path):
        return alt_path
    raise FileNotFoundError(
        f"Neither '{default_path}' nor '{alt_path}' was found in the working directory."
    )


def standardize_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns while preserving manifest-defined block, condition, rotation_deg, and noise_seed."""
    df = df.copy()
    col_map = {}

    for candidate in ["filepath", "image_path", "file_path", "path", "img_path"]:
        if candidate in df.columns:
            col_map[candidate] = "filepath"
            break

    for candidate in ["image_id", "id", "filename", "file_name"]:
        if candidate in df.columns:
            col_map[candidate] = "image_id"
            break

    if "group" not in df.columns and "category" in df.columns:
        df["group"] = df["category"]

    if "class_name" not in df.columns:
        for candidate in ["class", "target_name", "condition_name"]:
            if candidate in df.columns:
                col_map[candidate] = "class_name"
                break

    if "label" not in df.columns:
        for candidate in ["y", "target", "class_id"]:
            if candidate in df.columns:
                col_map[candidate] = "label"
                break

    df = df.rename(columns=col_map)

    if "image_id" not in df.columns:
        df["image_id"] = [
            os.path.splitext(os.path.basename(str(p)))[0] for p in df["filepath"]
        ]

    if "stimulus_id" not in df.columns:
        df["stimulus_id"] = df["image_id"]

    df["split"] = df["split"].astype(str).str.strip().str.lower()
    if "model_split" in df.columns:
        df["model_split"] = df["model_split"].astype(str).str.strip().str.lower()
    else:
        df["model_split"] = df["split"]

    group_src = df["group_norm"] if "group_norm" in df.columns else df["group"]
    df["group_norm"] = group_src.astype(str).str.strip().str.lower()
    df["group"] = df["group"].astype(str).str.strip().str.lower()
    df["category"] = df["group_norm"].map(GROUP_TO_CATEGORY).fillna(df["group"])

    if "true_label_int" in df.columns:
        df["label"] = pd.to_numeric(df["true_label_int"], errors="coerce").fillna(df["label"]).astype(int)
    else:
        df["label"] = pd.to_numeric(df["label"], errors="coerce").astype(int)
    df["true_label_int"] = df["label"]

    if "true_label" not in df.columns:
        df["true_label"] = np.where(df["label"] == 1, "Animal", "Non-Animal")

    if "class_name" not in df.columns:
        df["class_name"] = df["true_label"].str.lower()

    if "condition" not in df.columns:
        df["condition"] = "original"
    df["condition"] = df["condition"].astype(str).str.strip().str.lower()

    if "rotation_deg" not in df.columns:
        df["rotation_deg"] = 0.0
    df["rotation_deg"] = pd.to_numeric(df["rotation_deg"], errors="coerce").fillna(0.0).astype(float)

    if "noise_seed" not in df.columns:
        df["noise_seed"] = -1
    df["noise_seed"] = pd.to_numeric(df["noise_seed"], errors="coerce").fillna(-1).astype(int)

    if "block" in df.columns:
        df["block"] = pd.to_numeric(df["block"], errors="coerce").astype("Int64")

    return df


def transform_image(img_pil, condition="original", rotation_deg=0.0, noise_seed=-1):
    img = img_pil.convert("L").resize((NATIVE_SIZE, NATIVE_SIZE))
    arr = np.asarray(img, dtype=np.float32)

    cond = str(condition).strip().lower()
    if cond == "noise":
        seed_val = int(noise_seed) if int(noise_seed) >= 0 else SEED
        rng = np.random.default_rng(seed_val)
        arr = np.clip(arr + rng.normal(0.0, 45.0, size=arr.shape), 0.0, 255.0).astype(np.float32)
    elif cond == "rotation":
        pil_rot = Image.fromarray(arr.astype(np.uint8)).rotate(
            float(rotation_deg), resample=Image.BILINEAR, expand=False, fillcolor=128
        )
        arr = np.asarray(pil_rot, dtype=np.float32)

    # Match pytorch_hmax example.py input scaling ([0, 255] float tensor)
    return torch.from_numpy(arr).unsqueeze(0)


def extract_c2_for_dataframe(model, df_rows, device, split_name="train", condition_override=None):
    all_c2 = []
    meta_records = []
    total_rows = len(df_rows)
    total_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE if total_rows > 0 else 0

    cond_label = condition_override if condition_override is not None else "manifest"
    print(
        f"\n--- Extracting C2 features | split='{split_name}' | "
        f"condition='{cond_label}' | total_images={total_rows} ---"
    )

    for batch_idx, start in enumerate(range(0, total_rows, BATCH_SIZE), start=1):
        batch_df = df_rows.iloc[start : start + BATCH_SIZE]
        tensors = []
        batch_start_pos = len(meta_records)

        for _, row in batch_df.iterrows():
            cond = str(condition_override if condition_override is not None else row["condition"]).strip().lower()
            rot_deg = float(row["rotation_deg"]) if cond == "rotation" else 0.0
            noise_seed = int(row["noise_seed"]) if cond == "noise" else -1

            with Image.open(row["filepath"]) as pil_img:
                t_img = transform_image(
                    pil_img, condition=cond, rotation_deg=rot_deg, noise_seed=noise_seed
                )
            tensors.append(t_img)

            meta_records.append({
                "image_id": row["image_id"],
                "stimulus_id": row["stimulus_id"],
                "block": int(row["block"]) if "block" in row and pd.notna(row["block"]) else -1,
                "split": split_name,
                "model_split": split_name,
                "group": row["group"],
                "group_norm": row["group_norm"],
                "category": row["category"],
                "class_name": row["class_name"],
                "true_label": row["true_label"],
                "label": int(row["label"]),
                "condition": cond,
                "rotation_deg": rot_deg,
                "noise_seed": noise_seed,
                "filepath": row["filepath"],
            })

        batch_tensor = torch.stack(tensors, dim=0).to(device)
        with torch.no_grad():
            _, _, _, c2 = model.get_all_layers(batch_tensor)

        # c2 is a list of 8 arrays of shape (batch_size, n_filters) -> (batch_size, 8 * n_filters)
        c2_np = np.concatenate([np.asarray(scale_arr, dtype=np.float32) for scale_arr in c2], axis=1)
        all_c2.append(c2_np)

        print(
            f"[Batch {batch_idx}/{total_batches}] "
            f"images {start + 1}..{start + len(batch_df)}/{total_rows} | "
            f"c2_shape={c2_np.shape} | mean={c2_np.mean():.4f}, std={c2_np.std():.4f}, "
            f"min={c2_np.min():.4f}, max={c2_np.max():.4f}"
        )

        for local_i, rec in enumerate(meta_records[batch_start_pos:]):
            feat_vec = c2_np[local_i]
            extra = ""
            if rec["condition"] == "noise":
                extra = f", noise_seed={rec['noise_seed']}"
            elif rec["condition"] == "rotation":
                extra = f", rotation_deg={rec['rotation_deg']}"
            print(
                f"   [{start + local_i + 1:03d}/{total_rows:03d}] "
                f"blk={rec['block']} | id={rec['image_id']} | split={rec['split']} | "
                f"group={rec['group_norm']} | class={rec['true_label']} (y={rec['label']}) | "
                f"cond={rec['condition']}{extra} -> "
                f"c2_len={feat_vec.shape[0]}, c2_mean={feat_vec.mean():.4f}, c2_max={feat_vec.max():.4f}"
            )

    features = np.vstack(all_c2) if all_c2 else np.empty((0, 0), dtype=np.float32)
    print(
        f"--- Finished split='{split_name}' | condition='{cond_label}' | "
        f"final_features_shape={features.shape} ---\n"
    )
    return features, pd.DataFrame(meta_records)


def main():
    manifest_file = resolve_manifest_path(MANIFEST_PATH)
    if not os.path.exists(PATCH_SET_PATH):
        raise FileNotFoundError(
            f"Patch set not found at '{PATCH_SET_PATH}'. Place universal_patch_set.mat there."
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    raw_df = pd.read_csv(manifest_file)
    df = standardize_manifest(raw_df)
    print(f"Loaded manifest '{manifest_file}' with {len(df)} rows.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Initializing wmvanvliet/pytorch_hmax on device: {device}")
    model = hmax.HMAX(PATCH_SET_PATH).to(device)
    model.eval()

    # All manifest 'train' records are kept together as 'train' (CV handles validation during training)
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    train_df["split"] = "train"
    train_df["model_split"] = "train"
    print(f"Using all manifest 'train' records as split='train': n={len(train_df)}")

    # Test sets match the exact manifest trials and conditions used in the behavioral experiment:
    # - Original test: test split with condition == 'original' (blocks 6-8)
    # - Noise test: last two pre-rotation blocks (condition == 'noise', blocks 9-10) with manifest noise_seed
    # - Rotation test: final two blocks (condition == 'rotation', blocks 11-12) with manifest rotation_deg
    test_orig_df = df[(df["split"] == "test") & (df["condition"] == "original")].reset_index(drop=True)
    test_noise_df = df[df["condition"] == "noise"].reset_index(drop=True)
    test_rot_df = df[df["condition"] == "rotation"].reset_index(drop=True)

    # 1. Train (Original)
    X_train, meta_train = extract_c2_for_dataframe(
        model, train_df, device, split_name="train", condition_override="original"
    )
    np.save(os.path.join(OUT_DIR, "X_train_original.npy"), X_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), meta_train["label"].to_numpy())
    meta_train.to_csv(os.path.join(OUT_DIR, "meta_train_original.csv"), index=False)
    print(f"Saved train (original) C2 features: {X_train.shape}")

    # 2. Test (Original)
    X_test_orig, meta_test_orig = extract_c2_for_dataframe(
        model, test_orig_df, device, split_name="test", condition_override="original"
    )
    np.save(os.path.join(OUT_DIR, "X_test_original.npy"), X_test_orig)
    np.save(os.path.join(OUT_DIR, "y_test_original.npy"), meta_test_orig["label"].to_numpy())
    meta_test_orig.to_csv(os.path.join(OUT_DIR, "meta_test_original.csv"), index=False)
    print(f"Saved test (original) C2 features: {X_test_orig.shape}")

    # 3. Test (Gaussian Noise — exact manifest trials & noise_seed)
    X_test_noise, meta_test_noise = extract_c2_for_dataframe(
        model, test_noise_df, device, split_name="test", condition_override="noise"
    )
    np.save(os.path.join(OUT_DIR, "X_test_noise.npy"), X_test_noise)
    np.save(os.path.join(OUT_DIR, "y_test_noise.npy"), meta_test_noise["label"].to_numpy())
    meta_test_noise.to_csv(os.path.join(OUT_DIR, "meta_test_noise.csv"), index=False)
    print(f"Saved test (noise) C2 features: {X_test_noise.shape}")

    # 4. Test (Random Rotation — exact manifest trials & rotation_deg)
    X_test_rot, meta_test_rot = extract_c2_for_dataframe(
        model, test_rot_df, device, split_name="test", condition_override="rotation"
    )
    np.save(os.path.join(OUT_DIR, "X_test_rotation.npy"), X_test_rot)
    np.save(os.path.join(OUT_DIR, "y_test_rotation.npy"), meta_test_rot["label"].to_numpy())
    meta_test_rot.to_csv(os.path.join(OUT_DIR, "meta_test_rotation.csv"), index=False)
    print(f"Saved test (rotation) C2 features: {X_test_rot.shape}")


if __name__ == "__main__":
    main()