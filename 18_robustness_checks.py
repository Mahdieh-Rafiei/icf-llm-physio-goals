"""
Step 18: Robustness checks for peer review.

"""


from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from utils.eval_utils import ( 
    NON_STANDARD,
    exact_match,
    one_level_up_match,
    component_match,
)

PROJECT_DIR = SCRIPTS_DIR.parent

# ─── Privacy guard ───────────────────────────────────────────────────────────

FORBIDDEN_COLUMNS = {"konzept", "set_goal", "reasoning", "raw_reasoning", "text",
                     "goal", "retrieved_examples", "predicted_codes", "gold_codes"}
MAX_CELL_CHARS = 80


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write a CSV only if it holds no text columns and no long text values."""
    bad = FORBIDDEN_COLUMNS & {str(c).lower() for c in df.columns}
    if bad:
        raise RuntimeError(f"Refusing to write {path.name}: text column(s) {sorted(bad)}")
    for col in df.columns:
        if df[col].dtype == object:
            too_long = df[col].dropna().astype(str).str.len() > MAX_CELL_CHARS
            if too_long.any():
                raise RuntimeError(
                    f"Refusing to write {path.name}: column '{col}' has values "
                    f"longer than {MAX_CELL_CHARS} characters"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    print(f"  Saved → {path}")


# ─── Paths ───────────────────────────────────────────────────────────────────

def resolve_paths(args) -> tuple[Path, Path, Path]:
    project = Path(args.project_dir).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else project / "output"
    if args.dataset_dir:
        dataset = Path(args.dataset_dir).resolve()
    else:
        dataset = project / "dataset"
        if not dataset.exists() and (project.parent / "dataset").exists():
            dataset = project.parent / "dataset"
    safe = Path(args.safe_dir).resolve() if args.safe_dir else project / "safe_output" / "robustness"
    return output, dataset, safe


# ─── Shared helpers ──────────────────────────────────────────────────────────

def load_env() -> None:
    """Load server settings from <project>/.env, or from <project>/../.env if that is where it is."""
    from dotenv import load_dotenv
    for candidate in (PROJECT_DIR / ".env", PROJECT_DIR.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=True)
            print(f"  Settings loaded from {candidate}")
            return
    sys.exit("ERROR: no .env file found in the project folder or the folder above it.")

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(t) -> str:
    t = _PUNCT.sub(" ", str(t).lower().strip())
    return " ".join(t.split())


def _chapter(code: str) -> str | None:
    c = str(code).lower().strip()
    if c in NON_STANDARD:
        return None
    m = re.match(r"^([bsde])(\d)", c)
    return m.group(1) + m.group(2) if m else None


def chapter_match(predicted: str, gold_codes: list[str]) -> bool:
    """True if the first-level chapter (e.g. d4) matches any gold code."""
    p = _chapter(predicted)
    if p is None:
        return exact_match(predicted, gold_codes)
    gold = {_chapter(g) for g in gold_codes}
    gold.discard(None)
    return p in gold


LEVELS = {
    "exact": exact_match,
    "second": one_level_up_match,   # 4-character prefix, e.g. d450
    "chapter": chapter_match,       # e.g. d4
    "component": component_match,   # b / s / d / e
}
MODES = ("any", "top1")  # any = manuscript rule (any predicted code); top1 = first code only


def is_standard(code: str) -> bool:
    c = str(code).lower().strip()
    return c not in NON_STANDARD and bool(re.match(r"^[bsde]\d", c))


def clean_codes(codes) -> list[str]:
    if not isinstance(codes, list):
        return []
    return [str(c).strip().lower() for c in codes if c is not None and str(c).strip()]


def score_row(pred: list[str], gold: list[str]) -> dict[str, bool]:
    out = {}
    for level, fn in LEVELS.items():
        out[f"{level}_any"] = any(fn(p, gold) for p in pred)
        out[f"{level}_top1"] = bool(pred) and fn(pred[0], gold)
    return out


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_splits(output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    def _load(p):
        df = pd.read_json(p, orient="records", lines=True)
        df["gold_codes"] = df["gold_codes"].apply(
            lambda x: clean_codes(x if isinstance(x, list) else json.loads(x)))
        return df
    return _load(output / "train.jsonl"), _load(output / "test.jsonl")


def load_reference_codes(dataset: Path) -> set[str] | None:
    p = dataset / "icf_codes_reference.csv"
    if not p.exists():
        print(f"  Note: {p} not found; invalid-code counts are skipped.")
        return None
    return set(pd.read_csv(p)["code"].astype(str).str.lower().str.strip())


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test (binomial test on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def pct(x) -> float:
    return round(float(x) * 100, 1) if pd.notna(x) else math.nan


# ─── Subgroups of test statements ────────────────────────────────────────────

def add_test_strata(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Add derived, non-identifying categories to each test row."""
    t = test.copy()

    def gold_type(codes):
        std = [is_standard(c) for c in codes]
        if all(std):
            return "standard_only"
        if not any(std):
            return "nonstandard_only"
        return "mixed"

    t["gold_type"] = t["gold_codes"].apply(gold_type)
    t["multi_gold"] = t["gold_codes"].apply(lambda c: "multi_code" if len(c) > 1 else "single_code")

    freq = Counter(c for codes in train["gold_codes"] for c in codes)

    def freq_bin(codes):
        m = max((freq.get(c, 0) for c in codes), default=0)
        if m == 0:
            return "a: 0 (unseen in train)"
        if m < 5:
            return "b: 1-4"
        if m < 20:
            return "c: 5-19"
        return "d: 20+"

    t["train_freq_bin"] = t["gold_codes"].apply(freq_bin)

    raw_train = set(train["konzept"].astype(str))
    norm_train = set(train["konzept"].map(normalize_text))

    def overlap(k):
        if str(k) in raw_train:
            return "exact_duplicate (excluded from retrieval)"
        if normalize_text(k) in norm_train:
            return "near_duplicate (NOT excluded)"
        return "no_duplicate"

    t["train_overlap"] = t["konzept"].apply(overlap)
    return t


STRATIFIERS = ["cohort", "gold_type", "multi_gold", "train_freq_bin", "train_overlap"]


# ─── Result discovery and per-row correctness ────────────────────────────────

def discover_results(output: Path) -> dict[str, Path]:
    files = {}
    for fname, label in [("results_option_a.jsonl", "A zero-shot"),
                         ("results_option_b.jsonl", "B few-shot"),
                         ("results_option_c.jsonl", "C RAG (05_rag)")]:
        if (output / fname).exists():
            files[label] = output / fname
    for p in sorted(output.glob("results_rag_*.jsonl")):
        files[f"RAG {p.stem[len('results_rag_'):]}"] = p
    return files


def build_correctness(output: Path, test: pd.DataFrame, ref_codes: set[str] | None):
    files = discover_results(output)
    if not files:
        sys.exit(f"No result files found in {output}")
    gold_by_id = dict(zip(test["idx"].astype(int), test["gold_codes"]))
    cohort_by_id = dict(zip(test["idx"].astype(int), test["cohort"]))
    valid = (ref_codes | NON_STANDARD) if ref_codes is not None else None

    rows, completeness = [], []
    for label, path in files.items():
        recs = load_jsonl(path)
        seen, dup, unknown = set(), 0, 0
        for r in recs:
            rid = int(r["row_id"])
            if rid in seen:
                dup += 1
                continue
            seen.add(rid)
            if rid not in gold_by_id:
                unknown += 1
                continue
            pred = clean_codes(r.get("predicted_codes", []))
            gold = gold_by_id[rid]
            reasoning = r.get("reasoning", "")
            row = {
                "row_id": rid,
                "cohort": cohort_by_id[rid],
                "condition": label,
                "n_pred": len(pred),
                "empty": len(pred) == 0,
                "retries_exceeded": isinstance(reasoning, str)
                                    and reasoning.startswith("max retries exceeded"),
                "flagged_error": bool(r.get("error") or r.get("parse_error")),
                "n_invalid_codes": (sum(c not in valid for c in pred) if valid is not None
                                    else math.nan),
            }
            row.update(score_row(pred, gold))
            rows.append(row)
        completeness.append({
            "condition": label,
            "file": path.name,
            "records": len(recs),
            "unique_rows_scored": len(seen) - unknown,
            "test_rows": len(test),
            "duplicate_records": dup,
            "row_ids_not_in_test": unknown,
            "missing_test_rows": len(set(gold_by_id) - seen),
        })
    return pd.DataFrame(rows), pd.DataFrame(completeness)


# ─── metrics subcommand ──────────────────────────────────────────────────────

def cmd_metrics(args) -> None:
    output, dataset, safe = resolve_paths(args)
    print(f"\n=== metrics ===\n  output: {output}\n  safe:   {safe}")
    train, test = load_splits(output)
    test = add_test_strata(train, test)
    ref = load_reference_codes(dataset)
    corr, completeness = build_correctness(output, test, ref)

    strata = test[["idx"] + STRATIFIERS[1:]].rename(columns={"idx": "row_id"})
    corr = corr.merge(strata, on="row_id", how="left")

    save_table(completeness, safe / "01_result_file_completeness.csv")
    save_table(corr, safe / "02_correctness_matrix.csv")

    # 1. Accuracy with Wilson and bootstrap CIs, both scoring rules
    rng = np.random.default_rng(args.seed)
    summary = []
    for cond, g in corr.groupby("condition", sort=False):
        n = len(g)
        boot_idx = rng.integers(0, n, size=(args.n_boot, n))
        base = {
            "condition": cond, "n": n,
            "mean_codes_per_goal": round(g["n_pred"].mean(), 2),
            "pct_goals_with_multiple_codes": pct((g["n_pred"] > 1).mean()),
            "n_empty_prediction": int(g["empty"].sum()),
            "n_retries_exceeded": int(g["retries_exceeded"].sum()),
            "n_invalid_codes": (int(g["n_invalid_codes"].sum())
                                if g["n_invalid_codes"].notna().all() else math.nan),
            "pct_predicted_codes_invalid": (pct(g["n_invalid_codes"].sum() / max(g["n_pred"].sum(), 1))
                                            if g["n_invalid_codes"].notna().all() else math.nan),
        }
        for level in LEVELS:
            for mode in MODES:
                x = g[f"{level}_{mode}"].to_numpy(dtype=float)
                k = int(x.sum())
                lo, hi = wilson(k, n)
                boot = x[boot_idx].mean(axis=1)
                base[f"{level}_{mode}_pct"] = pct(k / n)
                base[f"{level}_{mode}_wilson95"] = f"{pct(lo)}-{pct(hi)}"
                base[f"{level}_{mode}_boot95"] = (
                    f"{pct(np.percentile(boot, 2.5))}-{pct(np.percentile(boot, 97.5))}")
        summary.append(base)
    summary = pd.DataFrame(summary)
    save_table(summary, safe / "03_accuracy_with_ci.csv")

    # 2. Paired comparisons (McNemar exact + paired bootstrap of the difference)
    conds = list(summary["condition"])
    families = {
        "llm_comparison": [c for c in conds if c.startswith("RAG ")],
        "prompting": [c for c in conds if c[:2] in ("A ", "B ", "C ")]
                     + [c for c in conds if c.startswith("RAG qwen3.6")],
    }
    pair_rows = []
    for fam, members in families.items():
        if len(members) < 2:
            continue
        for level in LEVELS:
            for mode in MODES:
                col = f"{level}_{mode}"
                wide = corr.pivot_table(index="row_id", columns="condition",
                                        values=col, aggfunc="first")
                fam_rows = []
                for a, b in combinations(members, 2):
                    both = wide[[a, b]].dropna()
                    xa = both[a].astype(bool).to_numpy()
                    xb = both[b].astype(bool).to_numpy()
                    n = len(both)
                    if n == 0:
                        continue
                    b_only = int((xa & ~xb).sum())
                    c_only = int((~xa & xb).sum())
                    diff = xa.astype(float) - xb.astype(float)
                    idx = rng.integers(0, n, size=(args.n_boot, n))
                    boot = diff[idx].mean(axis=1)
                    fam_rows.append({
                        "family": fam, "metric": col, "model_a": a, "model_b": b,
                        "n_paired": n,
                        "acc_a_pct": pct(xa.mean()), "acc_b_pct": pct(xb.mean()),
                        "diff_pp": pct(diff.mean()),
                        "diff_boot95_pp": f"{pct(np.percentile(boot, 2.5))} to "
                                          f"{pct(np.percentile(boot, 97.5))}",
                        "only_a_correct": b_only, "only_b_correct": c_only,
                        "p_mcnemar_exact": mcnemar_exact(b_only, c_only),
                    })
                adj = holm([r["p_mcnemar_exact"] for r in fam_rows])
                for r, p in zip(fam_rows, adj):
                    r["p_holm"] = p
                    r["significant_holm_0.05"] = p < 0.05
                pair_rows.extend(fam_rows)
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        for c in ("p_mcnemar_exact", "p_holm"):
            pairs[c] = pairs[c].map(lambda v: float(f"{v:.4g}"))
        save_table(pairs, safe / "04_paired_tests.csv")

    # 3. Accuracy by subgroup
    strat_rows = []
    for cond, g in corr.groupby("condition", sort=False):
        for s in STRATIFIERS:
            for val, h in g.groupby(s):
                rec = {"condition": cond, "subgroup_type": s, "subgroup": val, "n": len(h)}
                for col in ("exact_any", "exact_top1", "second_any", "component_any",
                            "component_top1"):
                    rec[f"{col}_pct"] = pct(h[col].mean())
                strat_rows.append(rec)
    save_table(pd.DataFrame(strat_rows), safe / "05_accuracy_by_subgroup.csv")

    # 4. Test-set description (counts only)
    desc = []
    for s in STRATIFIERS:
        for val, n in test.groupby(s).size().items():
            desc.append({"subgroup_type": s, "subgroup": val, "n_test": int(n)})
    for cohort, n in train.groupby("cohort").size().items():
        desc.append({"subgroup_type": "train_cohort", "subgroup": cohort, "n_test": int(n)})
    desc = pd.DataFrame(desc).rename(columns={"n_test": "n"})
    save_table(desc, safe / "06_split_description.csv")

    write_metrics_summary(safe, summary, pairs, completeness, desc)


def write_metrics_summary(safe, summary, pairs, completeness, desc) -> None:
    lines = ["# Robustness checks: metrics summary", "",
             "Generated by scripts/18_robustness_checks.py. Counts and percentages only.", ""]
    lines += ["## Completeness of result files", "```",
              completeness.to_string(index=False), "```", ""]
    cols = ["condition", "n", "mean_codes_per_goal",
            "exact_any_pct", "exact_any_wilson95", "exact_top1_pct",
            "component_any_pct", "component_any_wilson95", "component_top1_pct",
            "n_empty_prediction", "n_retries_exceeded", "n_invalid_codes"]
    lines += ["## Accuracy: any-code rule (manuscript) vs first code only, with 95% CI", "```",
              summary[cols].to_string(index=False), "```", ""]
    if not pairs.empty:
        key = pairs[pairs["metric"].isin(["exact_any", "component_any", "exact_top1",
                                          "component_top1"])]
        lines += ["## Paired tests (exact McNemar, Holm-adjusted within family and metric)",
                  "```",
                  key[["family", "metric", "model_a", "model_b", "diff_pp", "diff_boot95_pp",
                       "only_a_correct", "only_b_correct", "p_holm"]].to_string(index=False),
                  "```", ""]
    lines += ["## Test set description", "```", desc.to_string(index=False), "```", ""]
    (safe / "00_metrics_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved → {safe / '00_metrics_summary.md'}")


# ─── codes subcommand ────────────────────────────────────────────────────────

def cmd_codes(args) -> None:
    """Which predicted codes are not in the ICF code list, and are all gold codes in it?
    Only code strings and counts are written (no goal text)."""
    output, dataset, safe = resolve_paths(args)
    print("\n=== codes ===")
    ref = load_reference_codes(dataset)
    if ref is None:
        print("  ICF reference list not found; skipping.")
        return
    valid = ref | NON_STANDARD
    train, test = load_splits(output)

    gold_all = [c for codes in pd.concat([train["gold_codes"], test["gold_codes"]]) for c in codes]
    gold_bad = Counter(c for c in gold_all if c not in valid)
    rows = [{"source": "gold standard (train + test)", "code": "(all codes)", "n": len(gold_all)},
            {"source": "gold standard (train + test)", "code": "(not in ICF list)",
             "n": sum(gold_bad.values())}]
    rows += [{"source": "gold standard (train + test)", "code": c, "n": n}
             for c, n in gold_bad.most_common(30)]

    gold_ids = set(test["idx"].astype(int))
    for label, path in discover_results(output).items():
        bad, total = Counter(), 0
        for r in load_jsonl(path):
            if int(r["row_id"]) not in gold_ids:
                continue
            for c in clean_codes(r.get("predicted_codes", [])):
                total += 1
                if c not in valid:
                    bad[c] += 1
        rows.append({"source": label, "code": "(all predicted codes)", "n": total})
        rows.append({"source": label, "code": "(not in ICF list)", "n": sum(bad.values())})
        rows += [{"source": label, "code": c[:MAX_CELL_CHARS], "n": n} for c, n in bad.most_common(15)]
    save_table(pd.DataFrame(rows), safe / "07_codes_not_in_icf_list.csv")


# ─── dataset subcommand ──────────────────────────────────────────────────────

ID_COLUMN_RE = re.compile(r"(^id$|_id$|^id_|pat|patient|proband|teilnehm|interview|"
                          r"fall|case|subject|person|nummer|^nr|pid)", re.IGNORECASE)


def cmd_dataset(args) -> None:
    from utils.data_utils import _COHORT_CONFIG

    output, dataset, safe = resolve_paths(args)
    print(f"\n=== dataset ===\n  dataset: {dataset}")
    id_override = dict(s.split("=", 1) for s in (args.id_columns or []))

    col_rows, cohort_rows, patient_rows = [], [], []
    rebuilt = []  # (idx, cohort, konzept, id values per candidate column) in load_all_cohorts order
    for cohort, cfg in _COHORT_CONFIG.items():
        path = dataset / cfg["file"]
        if not path.exists():
            print(f"  Missing {path}; skipping {cohort}")
            continue
        df = pd.read_excel(path, sheet_name=cfg["sheet"])
        candidates = [id_override[cohort]] if cohort in id_override else \
            [c for c in df.columns if ID_COLUMN_RE.search(str(c)) and c != "Konzept"]
        for c in df.columns:
            col_rows.append({"cohort": cohort, "column": str(c)[:MAX_CELL_CHARS],
                             "candidate_patient_id": c in candidates,
                             "n_unique_values": int(df[c].nunique(dropna=True)),
                             "n_missing": int(df[c].isna().sum())})

        n_rows = n_no_code = n_nd_explicit = 0
        for _, row in df.iterrows():
            konzept = str(row["Konzept"]).strip()
            if not konzept or konzept.lower() == "nan":
                continue
            codes = [str(row.get(c)).strip().lower() for c in cfg["link_cols"]
                     if pd.notna(row.get(c)) and str(row.get(c)).strip().lower() not in ("nan", "")]
            n_rows += 1
            n_no_code += not codes
            n_nd_explicit += "nd" in codes
            rebuilt.append({"cohort": cohort, "konzept": konzept,
                            **{f"id::{c}": row.get(c) for c in candidates}})
        cohort_rows.append({"cohort": cohort, "n_statements": n_rows,
                            "n_without_any_code (mapped to nd)": n_no_code,
                            "n_coded_nd_explicitly": n_nd_explicit,
                            "candidate_id_columns": len(candidates)})

    save_table(pd.DataFrame(col_rows), safe / "10_dataset_columns.csv")
    save_table(pd.DataFrame(cohort_rows), safe / "11_dataset_code_coverage.csv")

    # Patient overlap between train and test, for every candidate ID column
    try:
        train, test = load_splits(output)
    except FileNotFoundError:
        print("  train/test splits not found; skipping patient overlap.")
        return
    rb = pd.DataFrame(rebuilt)
    rb["idx"] = range(len(rb))
    split = pd.concat([train[["idx", "konzept"]].assign(split="train"),
                       test[["idx", "konzept"]].assign(split="test")])
    m = rb.merge(split, on="idx", suffixes=("", "_split"))
    n_mismatch = int((m["konzept"] != m["konzept_split"]).sum())
    if n_mismatch:
        print(f"  WARNING: {n_mismatch} rows do not line up with train/test by idx; "
              "patient overlap may be unreliable.")
    for col in [c for c in rb.columns if c.startswith("id::")]:
        name = col[4:]
        for cohort, g in m.groupby("cohort"):
            g = g[g[col].notna()]
            if g.empty:
                continue
            tr_ids = set(g.loc[g["split"] == "train", col])
            te = g[g["split"] == "test"]
            per_id = g.groupby(col).size()
            patient_rows.append({
                "cohort": cohort, "id_column": str(name)[:MAX_CELL_CHARS],
                "n_ids": int(g[col].nunique()),
                "statements_per_id_median": float(per_id.median()),
                "statements_per_id_max": int(per_id.max()),
                "n_test_statements": len(te),
                "n_test_statements_whose_id_is_also_in_train": int(te[col].isin(tr_ids).sum()),
                "pct_test_with_id_in_train": pct(te[col].isin(tr_ids).mean()) if len(te) else math.nan,
                "rows_not_aligned": n_mismatch,
            })
    if patient_rows:
        save_table(pd.DataFrame(patient_rows), safe / "12_patient_overlap.csv")
    else:
        print("  No candidate patient/interview ID column found. If one exists, pass e.g.\n"
              "    --id-columns Akut=PatNr Geriat=ID PostAkut=ID Vertigo=Interview")


# ─── phase2 subcommand ───────────────────────────────────────────────────────

def _assign_tier(r) -> str:
    """Same rule as assign_tier() in 12_gir_tier_validation.py."""
    if "?" in (r.comp_zeroshot, r.comp_rag, r.chapter_rag):
        return "Invalid"
    if r.comp_zeroshot != r.comp_rag:
        return "Low"
    if r.chapter_zeroshot == r.chapter_rag and r.conf_rag == "high":
        return "High"
    return "Medium"


def cmd_phase2(args) -> None:
    output, _, safe = resolve_paths(args)
    print("\n=== phase2 ===")
    path = output / "uke_reliability_tiers.csv"
    if not path.exists():
        path = output / "uke_annotations.csv"
    if not path.exists():
        print("  No EHR Uni annotation file found; skipping.")
        return
    df = pd.read_csv(path)
    if "tier" not in df.columns:
        df["tier"] = df.apply(_assign_tier, axis=1)
    df["norm"] = df["set_goal"].map(normalize_text)

    distinct = df.drop_duplicates("norm", keep="first")
    top_text_n = int(df["norm"].value_counts().iloc[0])
    without_top = df[df["norm"] != df["norm"].value_counts().index[0]]

    rows = []
    for label, d in [("all_statements", df), ("distinct_texts", distinct),
                     ("without_most_frequent_text", without_top)]:
        valid = d[d["comp_rag"] != "?"]
        rec = {"set": label, "n": len(d)}
        for t in ["High", "Medium", "Low", "Invalid"]:
            rec[f"tier_{t}_pct"] = pct((d["tier"] == t).mean())
        for c in "dbes":
            rec[f"component_{c}_pct"] = pct((valid["comp_rag"] == c).mean()) if len(valid) else math.nan
        for ch in ["d4", "d5"]:
            rec[f"chapter_{ch}_pct"] = pct((valid["chapter_rag"] == ch).mean()) if len(valid) else math.nan
        rows.append(rec)
    save_table(pd.DataFrame(rows), safe / "20_phase2_distinct_texts.csv")

    # Do identical texts get identical labels within one run?
    rep = df.groupby("norm").filter(lambda g: len(g) > 1).groupby("norm")
    consistency = pd.DataFrame([{
        "n_texts_repeated": rep.ngroups,
        "n_statements_in_repeated_texts": int(rep.size().sum()) if rep.ngroups else 0,
        "most_frequent_text_count": top_text_n,
        "most_frequent_text_pct": pct(top_text_n / len(df)),
        "pct_repeated_texts_with_inconsistent_component_rag":
            pct((rep["comp_rag"].nunique() > 1).mean()) if rep.ngroups else math.nan,
        "pct_repeated_texts_with_inconsistent_chapter_rag":
            pct((rep["chapter_rag"].nunique() > 1).mean()) if rep.ngroups else math.nan,
        "pct_repeated_texts_with_inconsistent_tier":
            pct((rep["tier"].nunique() > 1).mean()) if rep.ngroups else math.nan,
    }])
    save_table(consistency, safe / "21_phase2_duplicate_consistency.csv")


# ─── retrieval subcommand (embedding server) ─────────────────────────────────

def cmd_retrieval(args) -> None:
    output, _, safe = resolve_paths(args)
    print("\n=== retrieval ===")
    load_env()
    if args.embed_on_main_server:
        # Ignore EMBED_API_URL / EMBED_API_KEY and embed on the main Ollama server.
        os.environ.pop("EMBED_API_URL", None)
        os.environ.pop("EMBED_API_KEY", None)
        print("  Embeddings computed on the main server (OLLAMA_API_URL)")
    import utils.embed_utils as eu

    train, test = load_splits(output)
    test = add_test_strata(train, test)
    cidx = eu.ConceptIndex.load(output / "concept_index.pkl")
    kidx = eu.ICFCodeIndex.load(output / "icf_code_index.pkl")
    if len(cidx.metadata) != len(train):
        sys.exit("ERROR: concept index size differs from the training set.")
    print(f"  Embedding model: {eu.EMBED_MODEL}  (must be the one used to build the index)")

    konz = test["konzept"].astype(str).tolist()
    q_concept = eu.embed_texts(konz, as_query=True, instruction=eu._CONCEPT_QUERY_INSTRUCTION)
    q_code = eu.embed_texts(konz, as_query=True, instruction=eu._CODE_QUERY_INSTRUCTION)
    if q_concept.shape[1] != cidx.embeddings.shape[1]:
        sys.exit("ERROR: embedding dimension differs from the index; wrong EMBED_MODEL?")

    sims = q_concept @ cidx.embeddings.T
    train_konz = np.array([m["konzept"] for m in cidx.metadata], dtype=object)
    train_gold = [clean_codes(m["gold_codes"]) for m in cidx.metadata]
    code_list = [str(m["code"]).lower() for m in kidx.metadata]
    code_sims = q_code @ kidx.embeddings.T

    primary_counts = Counter(c[0] for c in train_gold if c)
    majority_code = primary_counts.most_common(1)[0][0]

    per_row = []
    for i, (rid, k, gold) in enumerate(zip(test["idx"], konz, test["gold_codes"])):
        s = sims[i].copy()
        s[train_konz == k] = -np.inf      # same exclusion as ConceptIndex.search
        nn = int(np.argmax(s))
        top = np.argsort(code_sims[i])[::-1]
        std_gold = [g for g in gold if is_standard(g)]
        rec = {"row_id": int(rid), "max_similarity": float(s[nn])}
        for kk in (10, 30, 60):
            cands = [code_list[j] for j in top[:kk]]
            rec[f"gold_in_top{kk}_exact"] = (any(g in cands for g in std_gold)
                                            if std_gold else math.nan)
            rec[f"gold_in_top{kk}_second"] = (any(c[:4] == g[:4] for c in cands for g in std_gold)
                                             if std_gold else math.nan)
        for name, pred in [("knn1", train_gold[nn]), ("majority_code", [majority_code])]:
            for key, v in score_row(pred, gold).items():
                rec[f"{name}_{key}"] = v
        per_row.append(rec)
    pr = pd.DataFrame(per_row)

    # Quartiles: query/passage similarities with instruction prefixes are on a
    # compressed scale, so fixed thresholds would put almost all rows in one bin.
    pr["similarity_bin"] = pd.qcut(
        pr["max_similarity"], 4,
        labels=["Q1 least similar", "Q2", "Q3", "Q4 most similar"]).astype(str)
    save_table(pr.drop(columns=["max_similarity"]).assign(
        max_similarity=pr["max_similarity"].round(3)), safe / "30_retrieval_per_row.csv")

    # Baselines without an LLM
    base = []
    for name in ("knn1", "majority_code"):
        rec = {"baseline": name, "n": len(pr)}
        for level in LEVELS:
            for mode in MODES:
                rec[f"{level}_{mode}_pct"] = pct(pr[f"{name}_{level}_{mode}"].mean())
        base.append(rec)
    save_table(pd.DataFrame(base), safe / "31_baselines_without_llm.csv")

    # Candidate recall: how often the gold code is among the RAG candidates
    rec_rows = []
    for kk in (10, 30, 60):
        for lvl in ("exact", "second"):
            col = f"gold_in_top{kk}_{lvl}"
            rec_rows.append({"top_k": kk, "level": lvl,
                             "n_rows_with_standard_gold": int(pr[col].notna().sum()),
                             "recall_pct": pct(pr[col].dropna().astype(float).mean())})
    save_table(pd.DataFrame(rec_rows), safe / "32_candidate_recall.csv")

    # Accuracy by similarity to the nearest training statement
    rows = [{"condition": "(test set)", "similarity_bin": b, "n": int(n)}
            for b, n in pr.groupby("similarity_bin").size().items()]
    corr_path = safe / "02_correctness_matrix.csv"
    if corr_path.exists():
        corr = pd.read_csv(corr_path).merge(pr[["row_id", "similarity_bin"]], on="row_id")
        for (cond, b), g in corr.groupby(["condition", "similarity_bin"]):
            rows.append({"condition": cond, "similarity_bin": b, "n": len(g),
                         "exact_any_pct": pct(g["exact_any"].mean()),
                         "component_any_pct": pct(g["component_any"].mean()),
                         "exact_top1_pct": pct(g["exact_top1"].mean())})
    else:
        print("  Run the 'metrics' subcommand first to get accuracy by similarity bin.")
    save_table(pd.DataFrame(rows), safe / "33_accuracy_by_similarity.csv")


# ─── context subcommand (Ollama; synthetic prompts only) ─────────────────────

SYNTHETIC_CONCEPT = "Wieder sicher ohne Hilfe die Treppe zur Wohnung hinaufsteigen"
SYNTHETIC_EXAMPLES = [
    {"konzept": "Ohne Rollator in der Wohnung gehen", "gold_codes": ["d450"]},
    {"konzept": "Weniger Schmerzen im Knie", "gold_codes": ["b280"]},
    {"konzept": "Selbstständig duschen können", "gold_codes": ["d510"]},
    {"konzept": "Wieder Auto fahren", "gold_codes": ["d475"]},
    {"konzept": "Mehr Kraft in den Beinen", "gold_codes": ["b730"]},
    {"konzept": "Unterstützung durch die Familie", "gold_codes": ["e310"]},
    {"konzept": "Wieder gesund werden", "gold_codes": ["nd-gh"]},
    {"konzept": "Weniger Schwindel beim Aufstehen", "gold_codes": ["b240"]},
]
DEFAULT_CONTEXT_MODELS = ["qwen3.6:35b", "deepseek-r1:32b", "aya-expanse:32b", "llama3.3:70b",
                          "qwen2.5:72b", "gemma4:latest", "llama4:latest", "gpt-oss:120b"]


def _prompt_tokens(url, headers, model, system, user, num_ctx=None, timeout=900):
    import requests
    options = {"num_predict": 1}
    if num_ctx:
        options["num_ctx"] = num_ctx
    # Synthetic text only; verify=False matches the project's existing server setup.
    resp = requests.post(f"{url}/api/chat", headers=headers, stream=True, timeout=timeout,
                         verify=False, json={
                             "model": model, "stream": True, "options": options,
                             "messages": [{"role": "system", "content": system},
                                          {"role": "user", "content": user}]})
    resp.raise_for_status()
    last = {}
    for line in resp.iter_lines():
        if line:
            last = json.loads(line)
            if last.get("done"):
                break
    return last.get("prompt_eval_count")


def _model_context(url, headers, model):
    import requests
    try:
        r = requests.post(f"{url}/api/show", headers=headers, json={"model": model},
                          timeout=60, verify=False)
        r.raise_for_status()
        info = r.json()
    except Exception as e:  # noqa: BLE001
        return None, f"show failed: {type(e).__name__}"
    max_ctx = next((v for k, v in (info.get("model_info") or {}).items()
                    if k.endswith("context_length")), None)
    m = re.search(r"num_ctx\s+(\d+)", info.get("parameters") or "")
    return max_ctx, (int(m.group(1)) if m else "not set in Modelfile")


def cmd_context(args) -> None:
    output, dataset, safe = resolve_paths(args)
    print("\n=== context ===  (synthetic prompts only)")
    load_env()
    import utils.llm_utils as lu
    from utils.data_utils import icf_list_text

    icf_df = pd.read_csv(dataset / "icf_codes_reference.csv")   # public ICF code list
    code_list = icf_list_text(icf_df)
    cands = [{"code": r["code"], "title_de": r["title_de"], "similarity": 0.5}
             for _, r in icf_df.head(30).iterrows()]
    rag_examples = [dict(e, similarity=0.8) for e in SYNTHETIC_EXAMPLES[:6]]
    prompts = {
        "zero_shot": lu.build_zeroshot_prompt(SYNTHETIC_CONCEPT, code_list),
        "few_shot": lu.build_fewshot_prompt(SYNTHETIC_CONCEPT, code_list, SYNTHETIC_EXAMPLES),
        "rag": lu.build_rag_prompt(SYNTHETIC_CONCEPT, cands, rag_examples),
    }
    url, headers = lu.OLLAMA_API_URL, lu._headers()

    rows = []
    for model in args.models or DEFAULT_CONTEXT_MODELS:
        max_ctx, modelfile_ctx = _model_context(url, headers, model)
        for name, prompt in prompts.items():
            print(f"  {model} / {name} ...", flush=True)
            rec = {"model": model, "prompt": name, "prompt_chars": len(prompt),
                   "model_max_context": max_ctx, "modelfile_num_ctx": modelfile_ctx}
            try:
                rec["tokens_seen_default_settings"] = _prompt_tokens(
                    url, headers, model, lu._SYSTEM_BASE, prompt)
                rec["tokens_seen_with_large_num_ctx"] = _prompt_tokens(
                    url, headers, model, lu._SYSTEM_BASE, prompt, num_ctx=args.large_ctx)
                d, big = rec["tokens_seen_default_settings"], rec["tokens_seen_with_large_num_ctx"]
                rec["TRUNCATED_in_study_setting"] = (d is not None and big is not None
                                                     and d < 0.98 * big)
            except Exception as e:  # noqa: BLE001
                rec["error"] = type(e).__name__
            rows.append(rec)
    df = pd.DataFrame(rows)
    save_table(df, safe / "40_context_truncation.csv")
    print(df.to_string(index=False))
    print("\nTRUNCATED_in_study_setting = True means the model saw fewer prompt tokens with "
          "the settings used in the study than with a large context window: the prompt was "
          "cut off.")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Robustness checks for peer review (aggregate outputs only).")
    p.add_argument("command", choices=["metrics", "codes", "dataset", "phase2", "retrieval",
                                       "context", "offline"])
    p.add_argument("--project-dir", default=str(PROJECT_DIR))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--safe-dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--id-columns", nargs="*", default=None,
                   help="Patient/interview ID column per cohort, e.g. Akut=PatNr Vertigo=Interview")
    p.add_argument("--models", nargs="*", default=None, help="Models for the context check")
    p.add_argument("--embed-on-main-server", action="store_true",
                   help="Retrieval check: use OLLAMA_API_URL for embeddings instead of EMBED_API_URL")
    p.add_argument("--large-ctx", type=int, default=65536,
                   help="Context window used as reference in the context check")
    args = p.parse_args()

    if args.command in ("metrics", "offline"):
        cmd_metrics(args)
    if args.command in ("codes", "offline"):
        cmd_codes(args)
    if args.command in ("dataset", "offline"):
        cmd_dataset(args)
    if args.command in ("phase2", "offline"):
        cmd_phase2(args)
    if args.command == "retrieval":
        cmd_retrieval(args)
    if args.command == "context":
        cmd_context(args)


if __name__ == "__main__":
    main()
