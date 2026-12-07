"""
Step 19: Post-hoc validation of predicted codes against the BfArM ICF 2005 code list.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location("robustness", SCRIPTS_DIR / "18_robustness_checks.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

PROJECT_DIR = SCRIPTS_DIR.parent
LEVELS = ("component", "chapter", "second", "exact")
# bare component letters also occur as annotations in the gold standard
BARE_COMPONENTS = {"b", "s", "d", "e"}

# standard-style code (or bare component/chapter) followed by a dash or colon and label text
_LABELED_STD = re.compile(r"^([bsde]\d*)\s*[-\u2013\u2014:]\s*.*$")
# non-standard qualifier followed by a separated label ("nd - nicht definierbar")
_LABELED_NS = re.compile(r"^(nd|nc|pf|hc)\s+[-\u2013\u2014:]\s*.*$")


def strip_label(code: str, valid: set[str] | None = None) -> str:
    """'b2801 - schmerz in einem koerperteil' -> 'b2801'; a string that is already
    a valid code (for example 'nd-gh') is returned unchanged."""
    c = str(code).strip().lower()
    if valid is not None and c in valid:
        return c
    m = _LABELED_STD.match(c) or _LABELED_NS.match(c)
    return m.group(1) if m else c


def validate(codes: list[str], valid: set[str]) -> tuple[list[str], int, int]:
    """Return (kept codes, number of codes with label text removed, number dropped)."""
    kept, relabelled, dropped = [], 0, 0
    for c in codes:
        s = strip_label(c, valid)
        if s != c:
            relabelled += 1
        if s in valid:
            if s not in kept:
                kept.append(s)
        else:
            dropped += 1
    return kept, relabelled, dropped


def run(args) -> None:
    output, dataset, _ = rb.resolve_paths(args)
    safe = Path(args.safe_dir).resolve() if args.safe_dir else PROJECT_DIR / "safe_output" / "validation"

    ref = rb.load_reference_codes(dataset)
    if ref is None:
        sys.exit("ICF reference list not found; cannot validate.")
    valid = ref | rb.NON_STANDARD | BARE_COMPONENTS

    _, test = rb.load_splits(output)
    gold = dict(zip(test["idx"].astype(int), test["gold_codes"]))
    files = rb.discover_results(output)
    if not files:
        sys.exit(f"No result files found in {output}")

    rows = []
    for label, path in files.items():
        raw_hits = {f"{lv}": 0 for lv in LEVELS}
        val_hits = {f"{lv}": 0 for lv in LEVELS}
        n_rows = n_codes = n_relab = n_drop = n_empty_after = n_empty_before = 0
        seen = set()
        for r in rb.load_jsonl(path):
            rid = int(r["row_id"])
            if rid in seen or rid not in gold:
                continue
            seen.add(rid)
            raw = rb.clean_codes(r.get("predicted_codes", []))
            kept, relab, drop = validate(raw, valid)
            n_rows += 1
            n_codes += len(raw)
            n_relab += relab
            n_drop += drop
            n_empty_before += int(len(raw) == 0)
            n_empty_after += int(len(kept) == 0)
            s_raw = rb.score_row(raw, gold[rid])
            s_val = rb.score_row(kept, gold[rid])
            for lv in LEVELS:
                raw_hits[lv] += int(s_raw[f"{lv}_any"])
                val_hits[lv] += int(s_val[f"{lv}_any"])
        row = {
            "condition": label,
            "n_statements": n_rows,
            "n_predicted_codes": n_codes,
            "codes_label_removed": n_relab,
            "codes_dropped": n_drop,
            "pct_codes_dropped": round(100 * n_drop / n_codes, 1) if n_codes else 0.0,
            "statements_empty_before": n_empty_before,
            "statements_empty_after": n_empty_after,
        }
        for lv in LEVELS:
            a = 100 * raw_hits[lv] / n_rows if n_rows else 0.0
            b = 100 * val_hits[lv] / n_rows if n_rows else 0.0
            row[f"{lv}_raw_pct"] = round(a, 1)
            row[f"{lv}_validated_pct"] = round(b, 1)
            row[f"{lv}_diff_pp"] = round(b - a, 1)
        rows.append(row)

    df = pd.DataFrame(rows)
    rb.save_table(df, safe / "validated_vs_raw_accuracy.csv")

    lines = ["# Validation of predicted codes against the BfArM ICF 2005 list", "",
             "| Condition | Codes | Label removed | Dropped | Exact raw | Exact validated | "
             "Second raw | Second validated | Component raw | Component validated |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n_predicted_codes']} | {r['codes_label_removed']} | "
            f"{r['codes_dropped']} ({r['pct_codes_dropped']}%) | {r['exact_raw_pct']} | "
            f"{r['exact_validated_pct']} | {r['second_raw_pct']} | {r['second_validated_pct']} | "
            f"{r['component_raw_pct']} | {r['component_validated_pct']} |")
    safe.mkdir(parents=True, exist_ok=True)
    (safe / "validated_vs_raw_accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description="Validate stored predictions against the ICF list and re-score.")
    p.add_argument("--project-dir", default=str(PROJECT_DIR))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--safe-dir", default=None)
    run(p.parse_args())


if __name__ == "__main__":
    main()
