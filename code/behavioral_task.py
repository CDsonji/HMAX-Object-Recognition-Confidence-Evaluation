import os
import sys
import time
import numpy as np
import pandas as pd
import pygame
from PIL import Image

DATA_ROOT = "data"
MANIFEST_PATH = "data/experiment_manifest.csv"
BEHAVIORAL_DIR = "results/behavioral"
OUTPUT_CSV = os.path.join(BEHAVIORAL_DIR, "behavioral_data.csv")
DATA_DICT_PATH = os.path.join(BEHAVIORAL_DIR, "data_dictionary.txt")

# Display dimensions (native 256x256 image scaled cleanly 2x to 512x512 on screen)
NATIVE_SIZE = 256
DISPLAY_SIZE = 512

# Block structure: 120 trials per block = 30 trials per group across 4 groups
TRIALS_PER_BLOCK = 120
TRIALS_PER_GROUP = 30
GROUPS_FOLDERS = ["closebody", "farbody", "heads", "mediumbody"]
CLASSES_FOLDERS = ["animal", "non-animal"]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

GROUP_TO_CATEGORY = {
    "heads": "Head",
    "closebody": "Near-Body",
    "mediumbody": "Middle-Body",
    "farbody": "Far-Body",
}

# Timing constants in milliseconds (Section 4.1)
FIXATION_MS = 500
STIMULUS_MS = 20
ISI_MS = 30
MASK_MS = 80
CHOICE_TIMEOUT_MS = 3000
CONF_TIMEOUT_MS = 5000

BG_GRAY = (128, 128, 128)
WHITE = (245, 245, 245)
ACCENT = (50, 160, 220)
WARN_COLOR = (255, 220, 110)

CATEGORIES_ORDER = ["Head", "Near-Body", "Middle-Body", "Far-Body", "Non-Animal"]
CONDITIONS_ORDER = ["original", "rotation", "noise"]

CONDITION_BANNERS = {
    "original": (
        "Condition: ORIGINAL IMAGES",
        "Standard grayscale natural images.",
    ),
    "noise": (
        "Condition: GAUSSIAN NOISE (Bonus Task 1)",
        "Images have added visual noise. Focus carefully at the center.",
    ),
    "rotation": (
        "Condition: RANDOM ROTATION (Bonus Task 2)",
        "Images are rotated at random angles. Focus carefully at the center.",
    ),
}


def get_screen_covering_size():
    """Returns desktop dimensions so a standard window covers the screen and can be minimized."""
    try:
        sizes = pygame.display.get_desktop_sizes()
        if sizes and len(sizes[0]) == 2:
            return int(sizes[0][0]), int(sizes[0][1])
    except Exception:
        pass

    info = pygame.display.Info()
    if info.current_w > 0 and info.current_h > 0:
        return int(info.current_w), int(info.current_h)
    return 1280, 800


def focus_pygame_window():
    """Brings the Pygame window into foreground focus so no initial click is required."""
    pygame.event.pump()
    if sys.platform == "win32":
        try:
            import ctypes

            wm_info = pygame.display.get_wm_info()
            hwnd = wm_info.get("window")
            if hwnd:
                user32 = ctypes.windll.user32
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE if needed
                user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def write_data_dictionary():
    os.makedirs(BEHAVIORAL_DIR, exist_ok=True)
    text = """DATA DICTIONARY — BEHAVIORAL EXPERIMENT (Section 4.2 & Section 6.2.1)
==========================================================================
File: behavioral_data.csv (Anonymized trial-level data; one row per trial)

Columns:
- subject_id        : Anonymous participant identifier (e.g., S01, S02).
- block             : Block number (1-5: Train Original; 6-8: Test Original; 9-10: Test Noise; 11-12: Test Rotation).
- trial             : Trial index within the block (1 to 120; 30 per group randomized across animal/non-animal).
- stimulus_id       : Unique identifier for the presented image.
- filepath          : Path to the source image under data/{train,test}/{group}/{class}.
- model_split       : Dataset split assignment ('train' or 'test').
- true_label        : Ground-truth class ('Animal' or 'Non-Animal').
- category          : Object scale category ('Head', 'Near-Body', 'Middle-Body', or 'Far-Body').
- group             : Dataset folder group ('closebody', 'farbody', 'heads', or 'mediumbody').
- condition         : Visual presentation condition ('original', 'noise', or 'rotation').
- rotation_deg      : Applied rotation angle in degrees (0.0 for non-rotated conditions).
- noise_seed        : Deterministic RNG seed for additive Gaussian noise (-1 for non-noisy conditions).
- choice            : Participant's classification choice ('Animal' or 'Non-Animal'; NaN if timed out).
- correctness       : Binary accuracy indicator (1 = correct, 0 = incorrect; NaN if timed out).
- confidence_0_100  : Subjective confidence rating from 0 (not confident at all) to 100 (completely confident); NaN if timed out.
- confidence_norm   : Normalized subjective confidence in [0, 1] computed as confidence_0_100 / 100 (Eq. 10).
- decision_rt_ms    : Decision response time in milliseconds from response-screen onset to keypress (NaN if > 3000 ms).
- confidence_rt_ms  : Confidence rating response time in milliseconds from slider onset to confirmation (NaN if > 5000 ms).

Missing Value Coding:
- Timed-out or missing responses are stored as NaN (empty cell in CSV) and are NOT silently converted to incorrect trials.
"""
    with open(DATA_DICT_PATH, "w", encoding="utf-8") as f:
        f.write(text)


def scan_directory_tree(data_root=DATA_ROOT):
    """Scans data/{train,test}/{closebody,farbody,heads,mediumbody}/{animal,non-animal}."""
    records = []
    for split_name in ["train", "test"]:
        for grp in GROUPS_FOLDERS:
            for cls_folder in CLASSES_FOLDERS:
                folder_path = os.path.join(data_root, split_name, grp, cls_folder)
                if not os.path.isdir(folder_path):
                    continue
                files = sorted(
                    f for f in os.listdir(folder_path) if f.lower().endswith(VALID_EXTS)
                )
                is_animal = cls_folder.lower() == "animal"
                true_label = "Animal" if is_animal else "Non-Animal"
                category = GROUP_TO_CATEGORY[grp]

                for idx, fname in enumerate(files):
                    fpath = os.path.normpath(os.path.join(folder_path, fname))
                    stim_id = f"{split_name}_{grp}_{cls_folder}_{idx:04d}_{os.path.splitext(fname)[0]}"
                    records.append({
                        "stimulus_id": stim_id,
                        "filepath": fpath,
                        "model_split": split_name,
                        "group": grp,
                        "category": category,
                        "true_label": true_label,
                        "true_label_int": int(is_animal),
                    })

    df = pd.DataFrame(records)
    assert len(df) > 0, f"No images found under '{data_root}/{{train,test}}/{{group}}/{{animal,non-animal}}'."
    return df


def sample_group_trials(pool_df, grp, n_trials, rng):
    """Samples n_trials from a single group, mixing animal and non-animal images randomly."""
    grp_df = pool_df[pool_df["group"] == grp]
    assert len(grp_df) > 0, f"No images available for group '{grp}'."

    animal_df = grp_df[grp_df["true_label"] == "Animal"]
    non_animal_df = grp_df[grp_df["true_label"] == "Non-Animal"]

    n_animal = n_trials // 2
    n_non_animal = n_trials - n_animal

    parts = []
    if len(animal_df) > 0 and n_animal > 0:
        replace_a = len(animal_df) < n_animal
        idx_a = rng.choice(animal_df.index.values, size=n_animal, replace=replace_a)
        parts.append(pool_df.loc[idx_a])
    if len(non_animal_df) > 0 and n_non_animal > 0:
        replace_na = len(non_animal_df) < n_non_animal
        idx_na = rng.choice(non_animal_df.index.values, size=n_non_animal, replace=replace_na)
        parts.append(pool_df.loc[idx_na])

    combined = pd.concat(parts, ignore_index=True)
    if len(combined) < n_trials:
        needed = n_trials - len(combined)
        extra_idx = rng.choice(grp_df.index.values, size=needed, replace=len(grp_df) < needed)
        combined = pd.concat([combined, pool_df.loc[extra_idx]], ignore_index=True)

    return combined.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)


def build_balanced_manifest(seed=42):
    """Builds 12 blocks of 120 trials (30 per group per block; randomized animal/non-animal)."""
    df = scan_directory_tree(DATA_ROOT)
    rng = np.random.default_rng(seed)

    train_pool = df[df["model_split"] == "train"].copy()
    test_pool = df[df["model_split"] == "test"].copy()

    block_specs = [
        (1, train_pool, "original"),
        (2, train_pool, "original"),
        (3, train_pool, "original"),
        (4, train_pool, "original"),
        (5, train_pool, "original"),
        (6, test_pool, "original"),
        (7, test_pool, "original"),
        (8, test_pool, "original"),
        (9, test_pool, "noise"),
        (10, test_pool, "noise"),
        (11, test_pool, "rotation"),
        (12, test_pool, "rotation"),
    ]

    all_blocks = []
    for block_num, pool_df, condition in block_specs:
        group_chunks = [
            sample_group_trials(pool_df, grp, TRIALS_PER_GROUP, rng) for grp in GROUPS_FOLDERS
        ]
        block_df = pd.concat(group_chunks, ignore_index=True)
        block_df = block_df.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)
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

        all_blocks.append(block_df)

    manifest = pd.concat(all_blocks, ignore_index=True)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    return manifest


def apply_condition(img_pil, condition, rotation_deg, noise_seed):
    img = img_pil.convert("L").resize((NATIVE_SIZE, NATIVE_SIZE))
    arr = np.asarray(img, dtype=np.float32)

    if condition == "noise":
        rng = np.random.default_rng(int(noise_seed))
        arr = np.clip(arr + rng.normal(0.0, 45.0, size=arr.shape), 0, 255)
    elif condition == "rotation":
        pil_rot = Image.fromarray(arr.astype(np.uint8)).rotate(
            float(rotation_deg), resample=Image.BILINEAR, expand=False, fillcolor=128
        )
        arr = np.asarray(pil_rot, dtype=np.float32)

    return arr.astype(np.uint8)


def make_scrambled_mask(stim_arr, rng):
    flat = stim_arr.flatten().copy()
    rng.shuffle(flat)
    return flat.reshape(stim_arr.shape)


def gray_array_to_surface(arr_2d, target_size=DISPLAY_SIZE):
    rgb = np.stack([arr_2d, arr_2d, arr_2d], axis=-1)
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    if target_size != arr_2d.shape[0]:
        surf = pygame.transform.scale(surf, (target_size, target_size))
    return surf


def wait_ms(target_ms):
    start = time.perf_counter()
    target_sec = target_ms / 1000.0
    while (time.perf_counter() - start) < target_sec:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                sys.exit(0)
        if target_sec - (time.perf_counter() - start) > 0.003:
            time.sleep(0.001)


def wait_for_space():
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                sys.exit(0)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                waiting = False
        time.sleep(0.01)


def draw_centered_text(screen, font, lines, y_offset=0, color=WHITE):
    w, h = screen.get_size()
    total_h = len(lines) * (font.get_height() + 10)
    start_y = (h - total_h) // 2 + y_offset
    for i, line in enumerate(lines):
        surf = font.render(line, True, color)
        rect = surf.get_rect(center=(w // 2, start_y + i * (font.get_height() + 10)))
        screen.blit(surf, rect)


def show_block_intro(screen, font, small_font, block_num, total_blocks, condition, n_trials):
    title, desc = CONDITION_BANNERS.get(
        condition, (f"Condition: {condition.upper()}", "")
    )
    screen.fill(BG_GRAY)
    draw_centered_text(
        screen,
        font,
        [
            f"Block {block_num} of {total_blocks}  ({n_trials} trials)",
            "",
            title,
        ],
        y_offset=-60,
        color=WARN_COLOR if condition != "original" else WHITE,
    )
    draw_centered_text(
        screen,
        small_font,
        [
            desc,
            "",
            "Keep your eyes on the '+' fixation cross.",
            "Press SPACE to start this block.",
        ],
        y_offset=70,
        color=WHITE,
    )
    pygame.display.flip()
    wait_for_space()


def collect_choice(screen, font):
    screen.fill(BG_GRAY)
    draw_centered_text(
        screen,
        font,
        [
            "Animal or Non-Animal?",
            "",
            "LEFT Arrow = Animal    |    RIGHT Arrow = Non-Animal",
        ],
        y_offset=-20,
    )
    pygame.display.flip()

    t0 = time.perf_counter()
    while True:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms >= CHOICE_TIMEOUT_MS:
            return np.nan, np.nan

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                sys.exit(0)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    return "Animal", round(elapsed_ms, 2)
                if event.key == pygame.K_RIGHT:
                    return "Non-Animal", round(elapsed_ms, 2)
        time.sleep(0.001)


def collect_confidence(screen, font, small_font, choice_label):
    w, h = screen.get_size()
    bar_w, bar_h = 500, 26
    bar_x = (w - bar_w) // 2
    bar_y = h // 2 + 20

    rating = 50.0
    t0 = time.perf_counter()

    while True:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms >= CONF_TIMEOUT_MS:
            return np.nan, np.nan

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                sys.exit(0)
            if event.type == pygame.MOUSEMOTION:
                mx, _ = event.pos
                rating = float(np.clip(((mx - bar_x) / bar_w) * 100.0, 0.0, 100.0))
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, _ = event.pos
                rating = float(np.clip(((mx - bar_x) / bar_w) * 100.0, 0.0, 100.0))
                return round(rating, 1), round(elapsed_ms, 2)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    rating = max(0.0, rating - 5.0)
                elif event.key == pygame.K_RIGHT:
                    rating = min(100.0, rating + 5.0)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return round(rating, 1), round(elapsed_ms, 2)

        screen.fill(BG_GRAY)
        draw_centered_text(
            screen,
            font,
            [
                f"You chose: {choice_label}",
                "How confident are you that your choice is CORRECT?",
            ],
            y_offset=-90,
        )

        pygame.draw.rect(screen, (80, 80, 80), (bar_x, bar_y, bar_w, bar_h), border_radius=6)
        fill_w = int((rating / 100.0) * bar_w)
        pygame.draw.rect(screen, ACCENT, (bar_x, bar_y, fill_w, bar_h), border_radius=6)
        pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_w, bar_h), 2, border_radius=6)

        knob_x = bar_x + fill_w
        pygame.draw.circle(screen, WHITE, (knob_x, bar_y + bar_h // 2), 14)

        val_surf = font.render(f"Confidence: {rating:.0f} / 100", True, WHITE)
        screen.blit(val_surf, val_surf.get_rect(center=(w // 2, bar_y + 60)))

        hint_surf = small_font.render(
            "0 = Not confident at all   |   100 = Completely confident   (Click or press ENTER to confirm)",
            True,
            WHITE,
        )
        screen.blit(hint_surf, hint_surf.get_rect(center=(w // 2, bar_y + 105)))
        pygame.display.flip()
        time.sleep(0.005)


def compute_group_stats(df_sub):
    valid = df_sub.dropna(subset=["correctness"])
    n_total = len(df_sub)
    n_valid = len(valid)
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "accuracy_pct": np.nan,
            "rt_mean_ms": np.nan,
            "rt_sd_ms": np.nan,
            "conf_mean_100": np.nan,
            "conf_sd_100": np.nan,
            "conf_mean_norm": np.nan,
            "conf_sd_norm": np.nan,
        }
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "accuracy_pct": round(float(valid["correctness"].mean() * 100.0), 2),
        "rt_mean_ms": round(float(valid["decision_rt_ms"].mean()), 2),
        "rt_sd_ms": round(float(valid["decision_rt_ms"].std(ddof=1)) if n_valid > 1 else 0.0, 2),
        "conf_mean_100": round(float(valid["confidence_0_100"].mean()), 2),
        "conf_sd_100": round(float(valid["confidence_0_100"].std(ddof=1)) if n_valid > 1 else 0.0, 2),
        "conf_mean_norm": round(float((valid["confidence_0_100"] / 100.0).mean()), 4),
        "conf_sd_norm": round(float((valid["confidence_0_100"] / 100.0).std(ddof=1)) if n_valid > 1 else 0.0, 4),
    }


def save_and_format_block_summary(subject_id, block_df, block_num, condition):
    valid = block_df.dropna(subset=["correctness"])
    acc = valid["correctness"].mean() * 100 if len(valid) else np.nan
    rt = valid["decision_rt_ms"].mean() if len(valid) else np.nan
    conf = valid["confidence_0_100"].mean() if len(valid) else np.nan

    lines = [
        f"Block {block_num} Complete! [{condition.upper()}] (Valid trials: {len(valid)}/{len(block_df)})",
        f"Overall — Accuracy: {acc:.1f}% | Mean RT: {rt:.0f} ms | Mean Confidence: {conf:.1f}",
        "",
        "Category Breakdown:",
    ]

    rows_to_save = []
    overall_stats = compute_group_stats(block_df)
    rows_to_save.append({
        "subject_id": subject_id,
        "block": block_num,
        "condition": condition,
        "category": "All Images",
        **overall_stats,
    })

    for cat in CATEGORIES_ORDER:
        sub = block_df[block_df["category"] == cat]
        if len(sub) > 0:
            stats = compute_group_stats(sub)
            rows_to_save.append({
                "subject_id": subject_id,
                "block": block_num,
                "condition": condition,
                "category": cat,
                **stats,
            })
            sub_valid = sub.dropna(subset=["correctness"])
            if len(sub_valid) > 0:
                lines.append(
                    f"  {cat:<12}: Acc {sub_valid['correctness'].mean()*100:5.1f}% | "
                    f"RT {sub_valid['decision_rt_ms'].mean():5.0f} ms | "
                    f"Conf {sub_valid['confidence_0_100'].mean():5.1f}"
                )

    block_csv_path = os.path.join(BEHAVIORAL_DIR, f"{subject_id}_block_summary.csv")
    new_block_df = pd.DataFrame(rows_to_save)
    if os.path.exists(block_csv_path):
        existing = pd.read_csv(block_csv_path)
        existing = existing[existing["block"] != block_num]
        new_block_df = pd.concat([existing, new_block_df], ignore_index=True).sort_values("block")
    new_block_df.to_csv(block_csv_path, index=False)

    block_txt_path = os.path.join(BEHAVIORAL_DIR, f"{subject_id}_block_summary.txt")
    with open(block_txt_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + ("=" * 65) + "\n")

    display_lines = lines + ["", "Take a short rest. Press SPACE to continue."]
    return display_lines


def _upsert_by_keys(existing_df, updates_df, keys):
    """Updates matching rows by `keys` and appends new keys without discarding prior records."""
    if existing_df is None or len(existing_df) == 0:
        return updates_df.copy()
    if updates_df is None or len(updates_df) == 0:
        return existing_df.copy()

    combined = pd.concat([existing_df, updates_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return combined


def save_overall_summaries():
    """Updates {subject_id}_overall_summary.csv and all_subjects_overall_summary.csv incrementally."""
    if not os.path.exists(OUTPUT_CSV):
        return

    df = pd.read_csv(OUTPUT_CSV)
    df = df.drop_duplicates(subset=["subject_id", "block", "trial", "stimulus_id"], keep="last")

    test_df = df[df["model_split"] == "test"].copy()
    if len(test_df) == 0:
        return

    report_categories = ["All Images", "Head", "Near-Body", "Middle-Body", "Far-Body"]
    subj_keys = ["subject_id", "condition", "category"]

    for subj, subj_df in test_df.groupby("subject_id"):
        subj_new_rows = []
        for cond in CONDITIONS_ORDER:
            cond_df = subj_df[subj_df["condition"] == cond]
            if len(cond_df) == 0:
                continue
            for cat in report_categories:
                sub = cond_df if cat == "All Images" else cond_df[cond_df["category"] == cat]
                if len(sub) > 0:
                    stats = compute_group_stats(sub)
                    subj_new_rows.append({
                        "subject_id": subj,
                        "condition": cond,
                        "category": cat,
                        **stats,
                    })

        if subj_new_rows:
            subj_out = os.path.join(BEHAVIORAL_DIR, f"{subj}_overall_summary.csv")
            existing_subj = pd.read_csv(subj_out) if os.path.exists(subj_out) else None
            merged_subj = _upsert_by_keys(existing_subj, pd.DataFrame(subj_new_rows), subj_keys)
            merged_subj.to_csv(subj_out, index=False)

    per_subj_files = [
        os.path.join(BEHAVIORAL_DIR, fname)
        for fname in sorted(os.listdir(BEHAVIORAL_DIR))
        if fname.endswith("_overall_summary.csv") and fname != "all_subjects_overall_summary.csv"
    ]
    if not per_subj_files:
        return

    all_subj_frames = [pd.read_csv(p) for p in per_subj_files]
    combined_subj_df = pd.concat(all_subj_frames, ignore_index=True)
    combined_subj_df = combined_subj_df[combined_subj_df["subject_id"] != "MEAN_ALL_SUBJECTS"]
    combined_subj_df = combined_subj_df.drop_duplicates(subset=subj_keys, keep="last").reset_index(drop=True)

    mean_across_subjects = (
        combined_subj_df.groupby(["condition", "category"], as_index=False)
        .agg(
            n_subjects=("subject_id", "nunique"),
            mean_accuracy_pct=("accuracy_pct", "mean"),
            sd_accuracy_pct=("accuracy_pct", "std"),
            mean_rt_ms=("rt_mean_ms", "mean"),
            sd_rt_ms=("rt_mean_ms", "std"),
            mean_conf_100=("conf_mean_100", "mean"),
            sd_conf_100=("conf_mean_100", "std"),
            mean_conf_norm=("conf_mean_norm", "mean"),
            sd_conf_norm=("conf_mean_norm", "std"),
        )
        .round(4)
    )
    mean_across_subjects["subject_id"] = "MEAN_ALL_SUBJECTS"

    combined_out = os.path.join(BEHAVIORAL_DIR, "all_subjects_overall_summary.csv")
    existing_all = pd.read_csv(combined_out) if os.path.exists(combined_out) else None
    existing_non_mean = (
        existing_all[existing_all["subject_id"] != "MEAN_ALL_SUBJECTS"]
        if existing_all is not None and len(existing_all) > 0
        else None
    )
    merged_all_subjects = _upsert_by_keys(existing_non_mean, combined_subj_df, subj_keys)

    final_all = pd.concat([merged_all_subjects, mean_across_subjects], ignore_index=True)
    final_all.to_csv(combined_out, index=False)


def main():
    os.makedirs(BEHAVIORAL_DIR, exist_ok=True)
    write_data_dictionary()

    if os.path.exists(MANIFEST_PATH):
        manifest = pd.read_csv(MANIFEST_PATH)
        expected_cols = {"block", "condition", "filepath", "true_label", "category"}
        if not expected_cols.issubset(manifest.columns):
            manifest = build_balanced_manifest(seed=42)
    else:
        manifest = build_balanced_manifest(seed=42)

    max_block = int(manifest["block"].max())

    print("Available blocks in manifest (120 trials/block = 30/group, animal/non-animal randomized):")
    for b, grp in manifest.groupby("block"):
        print(f"  Block {b:2d}: {len(grp)} trials ({grp['condition'].iloc[0]})")

    subject_id = input("\nEnter anonymous Subject ID (e.g., S01): ").strip() or "S01"
    start_block = int(input(f"Start block (1-{max_block}, default 1): ").strip() or "1")
    end_block = int(
        input(f"End block (1-{max_block}, default {max_block}): ").strip() or str(max_block)
    )

    pygame.init()
    win_w, win_h = get_screen_covering_size()
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("Rapid Object Categorization Task (HMAX Behavioral)")
    focus_pygame_window()

    font = pygame.font.SysFont("arial", 36, bold=True)
    small_font = pygame.font.SysFont("arial", 26, bold=True)
    fix_font = pygame.font.SysFont("arial", 64, bold=True)

    rng = np.random.default_rng(12345)

    screen.fill(BG_GRAY)
    draw_centered_text(
        screen,
        font,
        [
            "Rapid Animal vs. Non-Animal Categorization Task",
            "",
            "1. Focus on the central '+' fixation cross.",
            "2. An image will flash briefly (20 ms), followed by a noise mask.",
            "3. Press LEFT Arrow for ANIMAL or RIGHT Arrow for NON-ANIMAL.",
            "4. Rate how confident you are that YOUR CHOICE IS CORRECT (0 to 100).",
            "",
            "Press SPACE when ready to begin.",
        ],
    )
    pygame.display.flip()
    focus_pygame_window()
    wait_for_space()

    w, h = screen.get_size()
    stim_pos = ((w - DISPLAY_SIZE) // 2, (h - DISPLAY_SIZE) // 2)

    for block_num in range(start_block, end_block + 1):
        block_manifest = (
            manifest[manifest["block"] == block_num]
            .sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
            .reset_index(drop=True)
        )
        block_condition = str(block_manifest["condition"].iloc[0])

        show_block_intro(
            screen, font, small_font, block_num, max_block, block_condition, len(block_manifest)
        )

        block_records = []

        for trial_idx, row in block_manifest.iterrows():
            with Image.open(row["filepath"]) as pil_img:
                stim_arr = apply_condition(
                    pil_img, row["condition"], row["rotation_deg"], row["noise_seed"]
                )

            mask_arr = make_scrambled_mask(stim_arr, rng)
            stim_surf = gray_array_to_surface(stim_arr, DISPLAY_SIZE)
            mask_surf = gray_array_to_surface(mask_arr, DISPLAY_SIZE)

            # 1. Fixation Cross (500 ms)
            screen.fill(BG_GRAY)
            fix_surf = fix_font.render("+", True, WHITE)
            screen.blit(fix_surf, fix_surf.get_rect(center=(w // 2, h // 2)))
            pygame.display.flip()
            wait_ms(FIXATION_MS)

            # 2. Stimulus Presentation (20 ms)
            screen.fill(BG_GRAY)
            screen.blit(stim_surf, stim_pos)
            pygame.display.flip()
            wait_ms(STIMULUS_MS)

            # 3. Gray ISI (30 ms)
            screen.fill(BG_GRAY)
            pygame.display.flip()
            wait_ms(ISI_MS)

            # 4. Pixel-Scrambled Mask (80 ms)
            screen.fill(BG_GRAY)
            screen.blit(mask_surf, stim_pos)
            pygame.display.flip()
            wait_ms(MASK_MS)

            # 5. Decision & Confidence Report
            choice, decision_rt_ms = collect_choice(screen, font)
            if pd.isna(choice):
                correctness = np.nan
                conf_rating = np.nan
                conf_norm = np.nan
                conf_rt_ms = np.nan
            else:
                correctness = int(choice == row["true_label"])
                conf_rating, conf_rt_ms = collect_confidence(screen, font, small_font, choice)
                conf_norm = round(conf_rating / 100.0, 4) if not pd.isna(conf_rating) else np.nan

            rec = {
                "subject_id": subject_id,
                "block": block_num,
                "trial": trial_idx + 1,
                "stimulus_id": row["stimulus_id"],
                "filepath": row["filepath"],
                "model_split": row["model_split"],
                "true_label": row["true_label"],
                "category": row["category"],
                "group": row.get("group", ""),
                "condition": row["condition"],
                "rotation_deg": row["rotation_deg"],
                "noise_seed": row["noise_seed"],
                "choice": choice,
                "correctness": correctness,
                "confidence_0_100": conf_rating,
                "confidence_norm": conf_norm,
                "decision_rt_ms": decision_rt_ms,
                "confidence_rt_ms": conf_rt_ms,
            }
            block_records.append(rec)

            write_header = not os.path.exists(OUTPUT_CSV)
            pd.DataFrame([rec]).to_csv(OUTPUT_CSV, mode="a", header=write_header, index=False)

        display_lines = save_and_format_block_summary(
            subject_id, pd.DataFrame(block_records), block_num, block_condition
        )
        save_overall_summaries()

        print("\n".join(display_lines))
        screen.fill(BG_GRAY)
        draw_centered_text(screen, small_font, display_lines)
        pygame.display.flip()
        wait_for_space()

    pygame.quit()
    print(f"\nFinished blocks {start_block}-{end_block} for {subject_id}.")
    print(f"  Trial-level CSV   : {OUTPUT_CSV}")
    print(f"  Block summaries   : {BEHAVIORAL_DIR}/{subject_id}_block_summary.csv & .txt")
    print(f"  Overall summaries : {BEHAVIORAL_DIR}/{subject_id}_overall_summary.csv & all_subjects_overall_summary.csv")
    print(f"  Data dictionary   : {DATA_DICT_PATH}")


if __name__ == "__main__":
    main()