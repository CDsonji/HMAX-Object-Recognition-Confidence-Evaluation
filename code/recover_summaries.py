import os
import numpy as np
import pandas as pd

BEHAVIORAL_DIR = "results/behavioral"
TRIAL_CSV_PATH = os.path.join(BEHAVIORAL_DIR, "behavioral_data.csv")
ALL_SUBJECTS_OUT = os.path.join(BEHAVIORAL_DIR, "all_subjects_overall_summary.csv")

CONDITIONS_ORDER = ["original", "rotation", "noise"]
CATEGORIES_ORDER = ["All Images", "Head", "Near-Body", "Middle-Body", "Far-Body", "Non-Animal"]
OVERALL_CATEGORIES_ORDER = ["All Images", "Head", "Near-Body", "Middle-Body", "Far-Body"]


def _mean_or_nan(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.mean()) if len(s) > 0 else np.nan


def _sd_or_nan(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return np.nan
    return float(s.std(ddof=1)) if len(s) > 1 else 0.0


def compute_group_stats(df_sub):
    valid = df_sub.dropna(subset=["correctness"])
    n_total = len(df_sub)
    n_valid = len(valid)

    if n_valid == 0:
        return {
            "n_total": int(n_total),
            "n_valid": 0,
            "n_correct": 0,
            "n_incorrect": 0,
            "accuracy_pct": np.nan,
            "rt_mean_ms": np.nan,
            "rt_sd_ms": np.nan,
            "conf_mean_100": np.nan,
            "conf_sd_100": np.nan,
            "conf_mean_norm": np.nan,
            "conf_sd_norm": np.nan,
            "conf_correct_mean_100": np.nan,
            "conf_correct_sd_100": np.nan,
            "conf_incorrect_mean_100": np.nan,
            "conf_incorrect_sd_100": np.nan,
            "conf_correct_mean_norm": np.nan,
            "conf_correct_sd_norm": np.nan,
            "conf_incorrect_mean_norm": np.nan,
            "conf_incorrect_sd_norm": np.nan,
        }

    conf_100 = pd.to_numeric(valid["confidence_0_100"], errors="coerce")
    conf_norm = (
        pd.to_numeric(valid["confidence_norm"], errors="coerce")
        if "confidence_norm" in valid.columns
        else conf_100 / 100.0
    )
    rt_ms = pd.to_numeric(valid["decision_rt_ms"], errors="coerce")
    corr = pd.to_numeric(valid["correctness"], errors="coerce")

    corr_mask = corr == 1
    incorr_mask = corr == 0

    conf_corr_100 = conf_100[corr_mask]
    conf_incorr_100 = conf_100[incorr_mask]
    conf_corr_norm = conf_norm[corr_mask]
    conf_incorr_norm = conf_norm[incorr_mask]

    return {
        "n_total": int(n_total),
        "n_valid": int(n_valid),
        "n_correct": int(corr_mask.sum()),
        "n_incorrect": int(incorr_mask.sum()),
        "accuracy_pct": round(float(corr.mean() * 100.0), 2),
        "rt_mean_ms": round(float(rt_ms.mean()), 2),
        "rt_sd_ms": round(float(rt_ms.std(ddof=1)) if n_valid > 1 else 0.0, 2),
        "conf_mean_100": round(float(conf_100.mean()), 2),
        "conf_sd_100": round(float(conf_100.std(ddof=1)) if n_valid > 1 else 0.0, 2),
        "conf_mean_norm": round(float(conf_norm.mean()), 4),
        "conf_sd_norm": round(float(conf_norm.std(ddof=1)) if n_valid > 1 else 0.0, 4),
        "conf_correct_mean_100": round(_mean_or_nan(conf_corr_100), 2) if pd.notna(_mean_or_nan(conf_corr_100)) else np.nan,
        "conf_correct_sd_100": round(_sd_or_nan(conf_corr_100), 2) if pd.notna(_sd_or_nan(conf_corr_100)) else np.nan,
        "conf_incorrect_mean_100": round(_mean_or_nan(conf_incorr_100), 2) if pd.notna(_mean_or_nan(conf_incorr_100)) else np.nan,
        "conf_incorrect_sd_100": round(_sd_or_nan(conf_incorr_100), 2) if pd.notna(_sd_or_nan(conf_incorr_100)) else np.nan,
        "conf_correct_mean_norm": round(_mean_or_nan(conf_corr_norm), 4) if pd.notna(_mean_or_nan(conf_corr_norm)) else np.nan,
        "conf_correct_sd_norm": round(_sd_or_nan(conf_corr_norm), 4) if pd.notna(_sd_or_nan(conf_corr_norm)) else np.nan,
        "conf_incorrect_mean_norm": round(_mean_or_nan(conf_incorr_norm), 4) if pd.notna(_mean_or_nan(conf_incorr_norm)) else np.nan,
        "conf_incorrect_sd_norm": round(_sd_or_nan(conf_incorr_norm), 4) if pd.notna(_sd_or_nan(conf_incorr_norm)) else np.nan,
    }


def normalize_test_mask(df):
    """Identifies test trials using model_split if available, falling back to block >= 6."""
    if "model_split" in df.columns:
        split_series = df["model_split"].astype(str).str.strip().str.lower()
        has_valid_split = split_series.isin(["train", "val", "test"])
        mask = pd.Series(False, index=df.index)
        mask[has_valid_split] = split_series[has_valid_split] == "test"
        if "block" in df.columns:
            block_num = pd.to_numeric(df["block"], errors="coerce")
            mask[~has_valid_split] = block_num[~has_valid_split] >= 6
        return mask

    if "block" in df.columns:
        return pd.to_numeric(df["block"], errors="coerce") >= 6

    return pd.Series(True, index=df.index)


def format_block_text_entry(block_df, block_num, condition):
    valid = block_df.dropna(subset=["correctness"])
    acc = valid["correctness"].mean() * 100.0 if len(valid) else np.nan
    rt = valid["decision_rt_ms"].mean() if len(valid) else np.nan
    conf = valid["confidence_0_100"].mean() if len(valid) else np.nan
    conf_corr = valid.loc[valid["correctness"] == 1, "confidence_0_100"].mean() if (valid["correctness"] == 1).any() else np.nan
    conf_incorr = valid.loc[valid["correctness"] == 0, "confidence_0_100"].mean() if (valid["correctness"] == 0).any() else np.nan

    lines = [
        f"Block {block_num} Complete! [{str(condition).upper()}] (Valid trials: {len(valid)}/{len(block_df)})",
        f"Overall — Accuracy: {acc:.1f}% | Mean RT: {rt:.0f} ms | Mean Conf: {conf:.1f} "
        f"(Corr: {conf_corr:.1f} | Incorr: {conf_incorr:.1f})",
        "",
        "Category Breakdown:",
    ]

    for cat in CATEGORIES_ORDER:
        sub = block_df[block_df["category"] == cat]
        sub_valid = sub.dropna(subset=["correctness"])
        if len(sub_valid) > 0:
            c_corr = sub_valid.loc[sub_valid["correctness"] == 1, "confidence_0_100"].mean() if (sub_valid["correctness"] == 1).any() else np.nan
            c_incorr = sub_valid.loc[sub_valid["correctness"] == 0, "confidence_0_100"].mean() if (sub_valid["correctness"] == 0).any() else np.nan
            lines.append(
                f"  {cat:<12}: Acc {sub_valid['correctness'].mean() * 100:5.1f}% | "
                f"RT {sub_valid['decision_rt_ms'].mean():5.0f} ms | "
                f"Conf {sub_valid['confidence_0_100'].mean():5.1f} "
                f"(C:{c_corr:5.1f} / I:{c_incorr:5.1f})"
            )

    return "\n".join(lines) + "\n" + ("=" * 65) + "\n"


def recover_block_summaries(subj, subj_df, out_dir):
    """Recovers {subject_id}_block_summary.csv and {subject_id}_block_summary.txt for one subject."""
    if "block" not in subj_df.columns:
        return

    subj_df = subj_df.copy()
    subj_df["block_num"] = pd.to_numeric(subj_df["block"], errors="coerce")
    subj_df = subj_df.dropna(subset=["block_num"]).sort_values(
        ["block_num", "trial"] if "trial" in subj_df.columns else ["block_num"]
    )

    csv_rows = []
    txt_entries = []

    for block_num, b_df in subj_df.groupby("block_num", sort=True):
        b_int = int(block_num)
        cond = str(b_df["condition"].iloc[0]) if "condition" in b_df.columns and len(b_df) > 0 else "unknown"

        overall_stats = compute_group_stats(b_df)
        csv_rows.append({
            "subject_id": subj,
            "block": b_int,
            "condition": cond,
            "category": "All Images",
            **overall_stats,
        })

        extra_cats = [c for c in b_df["category"].dropna().unique() if c not in CATEGORIES_ORDER]
        for cat in CATEGORIES_ORDER + sorted(extra_cats):
            c_df = b_df[b_df["category"] == cat]
            if len(c_df) > 0:
                c_stats = compute_group_stats(c_df)
                csv_rows.append({
                    "subject_id": subj,
                    "block": b_int,
                    "condition": cond,
                    "category": cat,
                    **c_stats,
                })

        txt_entries.append(format_block_text_entry(b_df, b_int, cond))

    block_csv_path = os.path.join(out_dir, f"{subj}_block_summary.csv")
    pd.DataFrame(csv_rows).to_csv(block_csv_path, index=False)

    block_txt_path = os.path.join(out_dir, f"{subj}_block_summary.txt")
    with open(block_txt_path, "w", encoding="utf-8") as f:
        f.writelines(txt_entries)

    print(f"Recovered {block_csv_path} & {block_txt_path} ({len(txt_entries)} block(s))")


def recover_all_summaries(trial_csv_path=TRIAL_CSV_PATH, out_dir=BEHAVIORAL_DIR):
    if not os.path.exists(trial_csv_path):
        raise FileNotFoundError(f"Source-of-truth file not found: {trial_csv_path}")

    os.makedirs(out_dir, exist_ok=True)
    raw_df = pd.read_csv(trial_csv_path)
    if len(raw_df) == 0:
        raise ValueError(f"{trial_csv_path} is empty.")

    raw_df["subject_id"] = raw_df["subject_id"].astype(str).str.strip()

    for col in ["correctness", "confidence_0_100", "decision_rt_ms"]:
        if col in raw_df.columns:
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
    if "confidence_norm" in raw_df.columns:
        raw_df["confidence_norm"] = pd.to_numeric(raw_df["confidence_norm"], errors="coerce")
    elif "confidence_0_100" in raw_df.columns:
        raw_df["confidence_norm"] = raw_df["confidence_0_100"] / 100.0

    dedup_cols = [c for c in ["subject_id", "block", "trial", "stimulus_id"] if c in raw_df.columns]
    clean_df = raw_df.drop_duplicates(subset=dedup_cols, keep="last").copy() if dedup_cols else raw_df.copy()

    subjects = sorted(clean_df["subject_id"].unique())

    # 1. Recover block summaries (.csv and .txt) for every subject across all completed blocks
    for subj in subjects:
        subj_all_df = clean_df[clean_df["subject_id"] == subj]
        recover_block_summaries(subj, subj_all_df, out_dir)

    # 2. Recover per-subject overall test summaries & all_subjects_overall_summary.csv
    test_df = clean_df[normalize_test_mask(clean_df)].copy()
    if len(test_df) == 0:
        print("Warning: No test trials found; skipping overall test summaries.")
        return

    all_subject_rows = []
    for subj in sorted(test_df["subject_id"].unique()):
        subj_df = test_df[test_df["subject_id"] == subj]
        subj_rows = []

        extra_conds = [c for c in subj_df["condition"].dropna().unique() if c not in CONDITIONS_ORDER]
        cond_list = CONDITIONS_ORDER + sorted(extra_conds)

        for cond in cond_list:
            cond_df = subj_df[subj_df["condition"] == cond]
            if len(cond_df) == 0:
                continue

            extra_cats = [c for c in cond_df["category"].dropna().unique() if c not in OVERALL_CATEGORIES_ORDER]
            for cat in OVERALL_CATEGORIES_ORDER + sorted(extra_cats):
                sub = cond_df if cat == "All Images" else cond_df[cond_df["category"] == cat]
                if len(sub) > 0:
                    stats = compute_group_stats(sub)
                    rec = {
                        "subject_id": subj,
                        "condition": cond,
                        "category": cat,
                        **stats,
                    }
                    subj_rows.append(rec)
                    all_subject_rows.append(rec)

        subj_out_path = os.path.join(out_dir, f"{subj}_overall_summary.csv")
        pd.DataFrame(subj_rows).to_csv(subj_out_path, index=False)
        print(f"Recovered {subj_out_path} ({len(subj_rows)} rows, {len(subj_df)} test trials)")

    summary_df = pd.DataFrame(all_subject_rows)

    mean_across_subjects = (
        summary_df.groupby(["condition", "category"], as_index=False)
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
            mean_conf_correct_100=("conf_correct_mean_100", "mean"),
            sd_conf_correct_100=("conf_correct_mean_100", "std"),
            mean_conf_incorrect_100=("conf_incorrect_mean_100", "mean"),
            sd_conf_incorrect_100=("conf_incorrect_mean_100", "std"),
            mean_conf_correct_norm=("conf_correct_mean_norm", "mean"),
            sd_conf_correct_norm=("conf_correct_mean_norm", "std"),
            mean_conf_incorrect_norm=("conf_incorrect_mean_norm", "mean"),
            sd_conf_incorrect_norm=("conf_incorrect_mean_norm", "std"),
        )
        .round(4)
    )
    mean_across_subjects["subject_id"] = "MEAN_ALL_SUBJECTS"

    cond_rank = {c: i for i, c in enumerate(CONDITIONS_ORDER)}
    cat_rank = {c: i for i, c in enumerate(OVERALL_CATEGORIES_ORDER)}

    summary_df["_c_rank"] = summary_df["condition"].map(cond_rank).fillna(99)
    summary_df["_k_rank"] = summary_df["category"].map(cat_rank).fillna(99)
    summary_df = (
        summary_df.sort_values(["subject_id", "_c_rank", "_k_rank"])
        .drop(columns=["_c_rank", "_k_rank"])
        .reset_index(drop=True)
    )

    mean_across_subjects["_c_rank"] = mean_across_subjects["condition"].map(cond_rank).fillna(99)
    mean_across_subjects["_k_rank"] = mean_across_subjects["category"].map(cat_rank).fillna(99)
    mean_across_subjects = (
        mean_across_subjects.sort_values(["_c_rank", "_k_rank"])
        .drop(columns=["_c_rank", "_k_rank"])
        .reset_index(drop=True)
    )

    all_out_path = os.path.join(out_dir, "all_subjects_overall_summary.csv")
    pd.concat([summary_df, mean_across_subjects], ignore_index=True).to_csv(all_out_path, index=False)
    print(f"Recovered {all_out_path} across {len(subjects)} subject(s): {subjects}")


if __name__ == "__main__":
    recover_all_summaries()