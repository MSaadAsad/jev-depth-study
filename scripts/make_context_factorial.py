"""Build a paired depth × off-path-premise evaluation from the pinned E1 cohort."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from jevprobe.data.transitive import load_jsonl, save_jsonl
from jevprobe.data.context import DEPTHS, DISTRACTOR_COUNTS, context_variant, graph_id, path_edges
from jevprobe.evaluate import atomic_json, digest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/e1/test.jsonl")
    ap.add_argument("--out", default="data/context-factorial")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    source = Path(args.source)
    examples = [e for e in load_jsonl(source) if e.d in DEPTHS]
    counts = {d: sum(e.d == d for e in examples) for d in DEPTHS}
    if counts != {d: 300 for d in DEPTHS}:
        raise ValueError(f"expected 300 E1 items at each depth 1–4, found {counts}")
    if any(sum(e.answer for e in examples if e.d == d) != 150 for d in DEPTHS):
        raise ValueError("source cohort is not exactly answer-balanced")
    graph_counts = {d: len({graph_id(e) for e in examples if e.d == d}) for d in DEPTHS}
    if graph_counts != {d: 300 for d in DEPTHS}:
        raise ValueError(f"expected 300 distinct source graphs per depth, got {graph_counts}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants, layouts = [], []
    for ex in examples:
        for n in DISTRACTOR_COUNTS:
            variant, row = context_variant(ex, n, args.seed)
            variants.append(variant)
            layouts.append(row)
    clean_one_hop = [r for r in layouts if r["d"] == 1 and r["n_distractors"] == 0]
    diagnostic_rng = random.Random(f"format-diagnostic-{args.seed}")
    diagnostic_uids = []
    for answer in (False, True):
        candidates = [r["uid"] for r in clean_one_hop if r["answer"] is answer]
        diagnostic_uids.extend(diagnostic_rng.sample(candidates, 50))
    diagnostic_uids.sort()
    variants.sort(key=lambda e: e.uid)
    layouts.sort(key=lambda r: r["uid"])
    dataset = out / "test.jsonl"
    save_jsonl(variants, dataset)
    (out / "layouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in layouts))
    (out / "format-diagnostic.json").write_text(json.dumps({
        "purpose": "diagnose Qwen A/B readout on direct one-premise questions",
        "subset_of": "d=1, zero off-path premises in the primary factorial",
        "selection": "50 true and 50 false questions selected before model evaluation",
        "uids": diagnostic_uids,
    }, indent=2) + "\n")
    design = {
        "design": "paired 4 × 4 depth-by-off-path-premise factorial",
        "source_path": str(source.resolve()), "source_sha256": digest(source.read_bytes()),
        "dataset_path": str(dataset.resolve()), "dataset_sha256": digest(dataset.read_bytes()),
        "seed": args.seed, "depths": DEPTHS, "n_off_path_premises": DISTRACTOR_COUNTS,
        "items_per_cell": 300, "items_per_model": len(variants),
        "answers_per_cell": {"true": 150, "false": 150},
        "cohort": "the pinned E1 test examples, held-out names/relations/templates; identical queries across context doses and models",
        "context_definition": "all shortest-path premises are retained; context dose adds off-path main-chain edges, separate distractor-chain edges, and disconnected single-fact fillers only where needed to reach 24",
        "distractor_types": "each layout records counts and premise-level labels for original off-path main-chain edges, separate distractor-chain edges, and disconnected single-fact fillers",
        "graph_cluster_check": "300 unique source graph signatures per depth; each base question is its own graph-level bootstrap cluster",
        "format_diagnostic": "100 preselected clean one-hop prompts (50 per answer), reported as a Qwen A/B-readout diagnostic using primary-run scores",
        "limitations": [
            "This measures interference from off-path factual premises, not malicious instructions or contradictory evidence.",
            "The number of premises and prompt tokens increase together; token count is reported, so this does not isolate semantic distraction from raw context length.",
            "Premise position varies with the selected subset; the path-fact positions are recorded for diagnosis.",
            "One fixed synthetic task and prompt template; conclusions do not establish a general property of either model.",
        ],
        "primary_estimands": [
            "paired accuracy difference, 24 minus 0 off-path premises, within each model and depth",
            "difference in that paired context effect between JevK5 and Qwen3.5-4B",
            "accuracy change across hop depth at each fixed distractor dose",
        ],
    }
    atomic_json(out / "design.json", design)
    print(json.dumps(design, indent=2))


if __name__ == "__main__":
    main()
