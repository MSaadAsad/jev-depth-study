"""Paired off-path context variants, shared by evaluation and training preparation."""
from dataclasses import replace
import json
import random

from jevprobe.data.transitive import Example, Premise
from jevprobe.data.vocab import PREMISE_TEMPLATES, name_pool
from jevprobe.evaluate import digest
from jevprobe.prompts import render

DEPTHS = (1, 2, 3, 4)
DISTRACTOR_COUNTS = (0, 4, 12, 24)


def path_edges(ex: Example) -> set[frozenset[str]]:
    lo, hi = sorted((ex.rank_x, ex.rank_y))
    return {frozenset((ex.chain[i], ex.chain[i + 1])) for i in range(lo, hi)}


def graph_id(ex: Example) -> str:
    payload = json.dumps({"main_chain": ex.chain, "separate_chain": ex.distractors},
                         separators=(",", ":")).encode()
    return digest(payload)


def context_variant(ex: Example, n_distractors: int, seed: int = 0) -> tuple[Example, dict]:
    """Keep the complete query path; add a nested sample of off-path premise records."""
    if ex.d not in DEPTHS or n_distractors not in DISTRACTOR_COUNTS:
        raise ValueError("unsupported depth or distractor count")
    path = path_edges(ex)
    relevant = [(i, p) for i, p in enumerate(ex.premises)
                if frozenset((p.greater, p.lesser)) in path]
    if len(relevant) != ex.d:
        raise ValueError(f"{ex.uid}: expected {ex.d} path premises, found {len(relevant)}")
    irrelevant = [(i, p) for i, p in enumerate(ex.premises)
                  if frozenset((p.greater, p.lesser)) not in path]
    needed = 24 - len(irrelevant)
    # This seed/order reproduces the existing JevK5 one-hop context sweep exactly.
    rng = random.Random(f"context-{seed}-{ex.uid}")
    extras: list[tuple[int, Premise]] = []
    if needed > 0:
        used = set(ex.chain) | set(ex.distractors)
        used |= {name for p in ex.premises for name in (p.greater, p.lesser)}
        available = [n for n in name_pool(ex.split) if n not in used]
        if len(available) < 2 * needed:
            raise ValueError("not enough held-out names to create disconnected fillers")
        extra_names = rng.sample(available, 2 * needed)
        for j in range(needed):
            a, b = extra_names[2 * j:2 * j + 2]
            greater, lesser = (a, b) if rng.random() < .5 else (b, a)
            template_id = rng.randrange(len(PREMISE_TEMPLATES[ex.split]))
            # Synthetic filler indices follow all original premise positions.
            extras.append((len(ex.premises) + j, Premise(greater, lesser, template_id)))

    candidates = [*irrelevant, *extras]
    rng.shuffle(candidates)
    chosen = candidates[:n_distractors]
    active = [*relevant, *chosen]
    # Keep source order and the same nested distractor set at every dose.
    active.sort(key=lambda item: item[0])
    premises = [p for _, p in active]
    variant = replace(ex, uid=f"{ex.uid}-x{n_distractors:02d}", premises=premises)
    rel_positions = [i for i, p in enumerate(premises)
                     if frozenset((p.greater, p.lesser)) in path]
    main_edges = {frozenset((ex.chain[i], ex.chain[i + 1]))
                  for i in range(len(ex.chain) - 1)}
    separate_edges = {frozenset((ex.distractors[i], ex.distractors[i + 1]))
                      for i in range(len(ex.distractors) - 1)}
    categories = []
    category_counts = {"off_path_main_chain": 0, "separate_distractor_chain": 0,
                       "disconnected_single_fact": 0}
    for _, p in active:
        edge = frozenset((p.greater, p.lesser))
        if edge in path:
            categories.append("query_path")
        elif edge in main_edges:
            categories.append("off_path_main_chain")
            category_counts["off_path_main_chain"] += 1
        elif edge in separate_edges:
            categories.append("separate_distractor_chain")
            category_counts["separate_distractor_chain"] += 1
        else:
            categories.append("disconnected_single_fact")
            category_counts["disconnected_single_fact"] += 1
    layout = {
        "uid": variant.uid, "base_uid": ex.uid, "d": ex.d,
        "n_distractors": n_distractors, "n_premises": len(premises),
        "answer": ex.answer,
        "relevant_premise_positions": rel_positions,
        "premise_categories": categories, **category_counts,
        "graph_id": graph_id(ex),
        "prompt_sha256": digest(render(variant).text.encode()),
    }
    return variant, layout
