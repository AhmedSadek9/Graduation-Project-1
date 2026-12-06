"""WANAS: paired synthetic V2.1/V2.2 E5 replay (never alters frozen outputs).
Place in Zenab/experiments/, run from any working directory with:
    python Zenab/experiments/evaluate_v22_frozen_e5.py
Both versions use the same questions, model, prefixes, threshold and fact-type guard.
No threshold calibration; previously inspected questions are NOT an independent blind test.
"""
from __future__ import annotations
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from fact_type_guard_step15 import allowed_fact_types

CONFIG = ROOT / "experiments/step16/frozen_e5_config_step16.json"
OLD = ROOT / "benchmark/fact_manifest.csv"
QUESTIONS = ROOT / "benchmark/question_manifest.csv"
NEW = ROOT / "data_versions/WANAS_Fictional_Relationships_V2.2.xlsx"
OUT = ROOT / "experiments/results/v22_frozen_e5_replay"


def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def xlsx_facts(p):
    wb = load_workbook(p, read_only=True, data_only=True)
    try:
        sh = wb["Fictional Memory Facts"]
        rows = sh.iter_rows(values_only=True)
        headers = next(rows)
        wanted = {k: headers.index(k) for k in ("fact_id", "person_id", "fictional_name", "fact_type", "memory_fact", "source_type", "verification_status")}
        facts = []
        for row in rows:
            if not row[wanted["fact_id"]]:
                continue
            d = {k: str(row[i]).strip() if row[i] is not None else "" for k, i in wanted.items()}
            d["person_name"] = d.pop("fictional_name")
            facts.append(d)
        return facts
    finally:
        wb.close()


def unique_by_id(rows):
    d = {}
    for row in rows:
        fid = row["fact_id"]
        if fid in d:
            raise ValueError("Duplicate fact_id " + fid)
        d[fid] = row
    return d


def validate(old, new):
    old_d, new_d = unique_by_id(old), unique_by_id(new)
    if set(old_d) != set(new_d) or len(old_d) != 120:
        raise ValueError("Fact IDs differ from baseline or count != 120. Stop before evaluation.")
    for fid in old_d:
        for key in ("person_id", "person_name", "fact_type", "source_type", "verification_status"):
            if old_d[fid][key] != new_d[fid][key]:
                raise ValueError(f"Metadata differs: {fid} / {key} / {old_d[fid][key]} / {new_d[fid][key]}")
    changed = [fid for fid in sorted(old_d) if old_d[fid]["memory_fact"] != new_d[fid]["memory_fact"]]
    print("Fact IDs:", len(old_d), "Changed text facts:", len(changed))
    if len(changed) != 39:
        print("WARNING: expected 39 text changes; observed", len(changed))
    return old_d, new_d, changed


def summarize(rows):
    out = {}
    for split in ("train", "validation", "test"):
        arr = [r for r in rows if r["split"] == split]
        ans = [r for r in arr if r["expected_outcome"] == "answerable"]
        un = [r for r in arr if r["expected_outcome"] != "answerable"]
        ranks = [next((i for i, fid in enumerate(r["ranked_fact_ids"], 1) if fid in r["acceptable_fact_ids"]), None) for r in ans]
        out[split] = {
            "n": len(arr), "answerable_n": len(ans), "unanswerable_n": len(un),
            "top1_raw_ranking_correct_n": sum(r["ranked_fact_ids"] and r["ranked_fact_ids"][0] in r["acceptable_fact_ids"] for r in ans),
            "recall_at_3": round(sum(v is not None and v <= 3 for v in ranks) / len(ans), 4) if ans else None,
            "mrr_at_5": round(sum(1 / v for v in ranks if v is not None and v <= 5) / len(ans), 4) if ans else None,
            "accepted_correct_n": sum(r["selected_fact_id"] in r["acceptable_fact_ids"] for r in ans if r["selected_fact_id"]),
            "accepted_wrong_n": sum(r["selected_fact_id"] not in r["acceptable_fact_ids"] for r in ans if r["selected_fact_id"]),
            "missed_answerable_n": sum(r["selected_fact_id"] is None for r in ans),
            "unsupported_answers_n": sum(r["selected_fact_id"] is not None for r in un),
            "correct_abstentions_n": sum(r["selected_fact_id"] is None for r in un),
        }
    return out


def evaluate(label, facts, questions, model, cfg):
    # Each distinct fact passage is encoded once, then reused in all questions.
    ordered = [facts[fid] for fid in sorted(facts)]
    passages = [cfg["e5_passage_prefix"] + f["person_name"] + ". " + f["memory_fact"] for f in ordered]
    embs = model.encode(passages, batch_size=32, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    query_texts = [cfg["e5_query_prefix"] + q["question"] for q in questions]
    qembs = model.encode(query_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    threshold = float(cfg["acceptance_threshold"])
    out = []
    for q, qe in zip(questions, qembs):
        pool = [(i, f) for i, f in enumerate(ordered) if f["person_id"] == q["person_id"] and f["source_type"] == "synthetic_test_data" and f["verification_status"] == "verified_in_fictional_scenario"]
        scored = sorted(((f["fact_id"], float(np.dot(qe, embs[i])), f["fact_type"]) for i, f in pool), key=lambda x: (-x[1], x[0]))
        allowed, rule = allowed_fact_types(q["question"])
        selected = None
        if allowed != set():
            for fid, score, ft in scored:
                if (allowed is None or ft in allowed) and score >= threshold:
                    selected = fid
                    break
        expected_ids = json.loads(q["acceptable_fact_ids"])
        out.append({
            "version": label, "query_id": q["query_id"], "split": q["split"],
            "person_id": q["person_id"], "expected_outcome": q["expected_outcome"],
            "acceptable_fact_ids": expected_ids,
            "ranked_fact_ids": [x[0] for x in scored],
            "scores": [round(x[1], 8) for x in scored],
            "top1_fact_id": scored[0][0] if scored else None,
            "selected_fact_id": selected,
            "guard_rule": rule,
            "threshold": threshold,
        })
    return out


def main():
    for p in (CONFIG, OLD, QUESTIONS, NEW):
        if not p.exists():
            raise SystemExit("Missing required file: " + str(p))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert cfg["model"] == "intfloat/multilingual-e5-small"
    assert float(cfg["acceptance_threshold"]) == 0.8824205
    old, new, changed = validate(read_csv(OLD), xlsx_facts(NEW))
    questions = read_csv(QUESTIONS)
    if len({q["query_id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    print("Questions:", len(questions), "split counts:", dict(Counter(q["split"] for q in questions)))
    print("Loading E5 model (first run may download checkpoint)...")
    model = SentenceTransformer(cfg["model"])
    old_rows = evaluate("v21", old, questions, model, cfg)
    new_rows = evaluate("v22", new, questions, model, cfg)
    before, after = summarize(old_rows), summarize(new_rows)
    changes = []
    for a, b in zip(old_rows, new_rows):
        if a["query_id"] != b["query_id"]:
            raise AssertionError("Case pairing mismatch")
        if (a["top1_fact_id"], a["selected_fact_id"], a["ranked_fact_ids"]) != (b["top1_fact_id"], b["selected_fact_id"], b["ranked_fact_ids"]):
            changes.append({"query_id": a["query_id"], "split": a["split"], "old_top1": a["top1_fact_id"], "new_top1": b["top1_fact_id"], "old_selected": a["selected_fact_id"], "new_selected": b["selected_fact_id"], "ranking_changed": a["ranked_fact_ids"] != b["ranked_fact_ids"]})
    OUT.mkdir(parents=True, exist_ok=True)
    # Distinct named files: do not overwrite the legacy experiments/results outputs.
    for label, records in (("v21", old_rows), ("v22", new_rows)):
        (OUT / f"{label}_predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    summary = {
        "scope": "SYNTHETIC - REPEATED / PREVIOUSLY INSPECTED SPLITS, NOT INDEPENDENT BLIND EVALUATION",
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "configuration_id": cfg["configuration_id"], "model": cfg["model"],
        "frozen_threshold": cfg["acceptance_threshold"],
        "fixed_threshold": True, "fact_type_guard": "fact_type_guard_step15.allowed_fact_types",
        "input_sha256": {"old_facts": sha256(OLD), "new_xlsx": sha256(NEW), "questions": sha256(QUESTIONS), "config": sha256(CONFIG)},
        "changed_text_facts": changed, "v21": before, "v22": after,
        "ranking_or_selection_change_count": len(changes),
        "ranking_or_selection_changes": changes,
        "limitations": ["Not a production approval", "Known synthetic questions", "Scores may differ across library/model versions", "No actual face/STT data"]
    }
    (OUT / "comparison_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "case_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["query_id", "split", "expected_outcome", "old_top1", "new_top1", "old_selected", "new_selected", "ranking_changed"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for a, b in zip(old_rows, new_rows):
            writer.writerow({"query_id": a["query_id"], "split": a["split"], "expected_outcome": a["expected_outcome"], "old_top1": a["top1_fact_id"], "new_top1": b["top1_fact_id"], "old_selected": a["selected_fact_id"], "new_selected": b["selected_fact_id"], "ranking_changed": a["ranked_fact_ids"] != b["ranked_fact_ids"]})
    print("\nFROZEN E5 COMPARISON (same model + threshold + guard)")
    for split in ("validation", "test"):
        print(split, "V2.1:", before[split])
        print(split, "V2.2:", after[split])
    print("Ranking or selection changes:", len(changes))
    print("Saved outputs to:", OUT)
    print("CAUTION: prior inspected synthetic cases; final independent validation still required.")


if __name__ == "__main__":
    main()
