"""Deduction-chain examples: two category chains, one property with opposite polarity on each."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from jevprobe.data.vocab import name_pool

CHAIN_LEN = 12
HARD_CHAIN_LEN = 16
HARD_DISTRACTORS = 4
MAX_D = 6

_ONSETS = "bdfgklmnprstvz"
_VOWELS = "aeiou"
_CODAS = "mnrlskt"
_ENDS = ["pus", "mus", "tus", "rus", "lus", "dus"]

# Real or near-real words the syllable pattern can produce.
BLOCKLIST = frozenset(
    {"campus", "rumpus", "corpus", "octopus", "tempus", "lupus", "genus", "venus", "nimbus",
     "bonus", "minus", "sinus", "focus", "virus", "ruckus", "mumpus", "tumulus", "tarsus",
     "kirmus", "lotus", "versus", "nervus", "cursus", "tersus",
     # hits against /usr/share/dict/words, scanned once at development time
     "fastus", "fundus", "gallus", "gumpus", "gustus", "guttus", "lemmus", "litmus", "mallus", "nardus", "nummus", "palmus", "palpus", "pondus", "pontus", "pullus", "rallus", "rastus", "rattus", "saltus", "tilmus", "turdus", "villus"}
)

_POOL_SIZE = 400


def _all_categories() -> list[str]:
    words = {o + v + c + e for o in _ONSETS for v in _VOWELS for c in _CODAS for e in _ENDS}
    names = {n.lower() for s in ("train", "test") for n in name_pool(s)}
    words = sorted(words - BLOCKLIST - names)
    random.Random(1).shuffle(words)
    return words


_CATS = _all_categories()


def category_pool(split: str) -> list[str]:
    if split == "train":
        return _CATS[:_POOL_SIZE]
    if split == "test":
        return _CATS[_POOL_SIZE : 2 * _POOL_SIZE]
    raise ValueError(f"unknown split {split!r}")


PROPERTIES: dict[str, list[str]] = {
    "train": ["wooden", "shiny", "heavy", "sticky", "noisy", "fragile", "hollow", "slippery",
              "rough", "bitter", "warm", "brittle", "sweet", "dusty"],
    "test": ["metallic", "gentle", "spicy", "hairy", "flexible", "sleepy", "silent", "crooked",
             "fluffy", "magnetic", "damp", "rigid", "tidy", "humid"],
}

# Placeholders: {a}/{b} bare category, {A}/{B} category with its article, {e} entity, {p} adjective.
# Each entry is (positive form, negative form).
SUBSET_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "train": [("Every {a} is {B}.", "No {a} is {B}."),
              ("Each {a} is {B}.", "Not one {a} is {B}."),
              ("Any {a} is {B}.", "No single {a} is {B}.")],
    "test": [("Anything that is {A} is also {B}.", "Nothing that is {A} is also {B}."),
             ("If something is {A}, it is also {B}.", "If something is {A}, it is never {B}."),
             ("Whatever is {A} counts as {B}.", "Whatever is {A} does not count as {B}.")],
}
MEMBER_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "train": [("{e} is {A}.", "{e} is not {A}."),
              ("{e} counts as {A}.", "{e} does not count as {A}."),
              ("{e} happens to be {A}.", "{e} happens not to be {A}.")],
    "test": [("{e} has been identified as {A}.", "{e} has not been identified as {A}."),
             ("It is known that {e} is {A}.", "It is known that {e} is not {A}."),
             ("{e}, for one, is {A}.", "{e}, for one, is not {A}.")],
}
PROPERTY_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "train": [("Every {a} is {p}.", "Every {a} is not {p}."),
              ("Each {a} is {p}.", "Each {a} is not {p}."),
              ("Any {a} is {p}.", "Any {a} is not {p}.")],
    "test": [("Anything that is {A} is {p}.", "Anything that is {A} is not {p}."),
             ("If something is {A}, it is {p}.", "If something is {A}, it is not {p}."),
             ("Whatever is {A} is {p}.", "Whatever is {A} is not {p}.")],
}


def _art(word: str) -> str:
    return ("an " if word[0] in "aeiou" else "a ") + word


@dataclass(frozen=True)
class Sentence:
    kind: str  # 'subset' | 'member' | 'property'
    args: tuple  # subset: (low, high); member: (entity, category); property: (category, adjective, positive)
    template_id: int


@dataclass(frozen=True)
class DeductionExample:
    uid: str
    split: str
    d: int
    answer: bool
    hard: bool
    chains: list  # two lists of categories, index 0 = most specific
    entities: list
    entity_index: list
    prop: str
    negative_chain: int
    asked: int
    negated_question: bool
    sentences: list  # displayed order

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DeductionExample":
        sents = [Sentence(s["kind"], tuple(s["args"]), s["template_id"]) for s in d["sentences"]]
        return cls(**{**d, "sentences": sents})


def render_sentence(s: Sentence, split: str) -> str:
    if s.kind == "subset":
        lo, hi = s.args
        t = SUBSET_TEMPLATES[split][s.template_id][0]
        return t.format(a=lo, A=_art(lo), b=hi, B=_art(hi))
    if s.kind == "member":
        e, c = s.args
        return MEMBER_TEMPLATES[split][s.template_id][0].format(e=e, a=c, A=_art(c))
    c, p, pos = s.args
    return PROPERTY_TEMPLATES[split][s.template_id][0 if pos else 1].format(a=c, A=_art(c), p=p)


def render_state(ex: DeductionExample) -> str:
    return " ".join(render_sentence(s, ex.split) for s in ex.sentences)


def _template_regex(t: str, props: list[str]) -> re.Pattern:
    out = re.escape(t)
    for key, pat in [("a", "([a-z]+)"), ("b", "([a-z]+)"), ("A", "(an? [a-z]+)"), ("B", "(an? [a-z]+)"),
                     ("e", "([A-Z][a-z]+)"), ("p", "(" + "|".join(props) + ")")]:
        out = out.replace("\\{" + key + "\\}", pat)
    return re.compile(out)


def _strip_article(s: str) -> str:
    art, word = s.split(" ", 1)
    if art != _art(word).split(" ", 1)[0]:
        raise ValueError(f"wrong article in {s!r}")
    return word


def parse_state(text: str, split: str) -> list[Sentence]:
    """Parse rendered evidence back into Sentences using the split's templates."""
    props = PROPERTIES[split]
    cands = []  # (kind, template_id, positive, regex, placeholder order)
    for kind, T in (("subset", SUBSET_TEMPLATES), ("member", MEMBER_TEMPLATES), ("property", PROPERTY_TEMPLATES)):
        for i, pair in enumerate(T[split]):
            for pos in ((True,) if kind != "property" else (True, False)):
                t = pair[0 if pos else 1]
                cands.append((kind, i, pos, _template_regex(t, props), re.findall(r"\{(\w)\}", t)))
    out = []
    for sent in re.findall(r"[^.]+\.", text):
        sent = sent.strip()
        for kind, i, pos, rx, order in cands:
            m = rx.fullmatch(sent)
            if not m:
                continue
            v = dict(zip(order, m.groups()))
            if "A" in v:
                v["a"] = _strip_article(v["A"])
            if "B" in v:
                v["b"] = _strip_article(v["B"])
            if kind == "subset":
                args = (v["a"], v["b"])
            elif kind == "member":
                args = (v["e"], v["a"])
            else:
                args = (v["a"], v["p"], pos)
            out.append(Sentence(kind, args, i))
            break
        else:
            raise ValueError(f"unparseable sentence {sent!r}")
    if re.sub(r"[^.]+\.\s*", "", text.strip()):
        raise ValueError("trailing text without a final period")
    return out


def criterion(ex: DeductionExample) -> str:
    e = ex.entities[ex.asked]
    return f"Is {e} not {ex.prop}?" if ex.negated_question else f"Is {e} {ex.prop}?"


def sample_example(d, split, rng, uid, *, answer, negated_question, asked, hard=False) -> DeductionExample:
    if not 1 <= d <= MAX_D:
        raise ValueError(f"d must be in 1..{MAX_D}, got {d}")
    L = HARD_CHAIN_LEN if hard else CHAIN_LEN
    cats = rng.sample(category_pool(split), 2 * L)
    chains = [cats[:L], cats[L:]]
    entities = rng.sample(name_pool(split), 2)
    entity_index = [rng.randint(0, L - 1 - d) for _ in range(2)]
    props = PROPERTIES[split]
    prop = rng.choice(props)
    negative_chain = asked if (answer == negated_question) else 1 - asked
    ns = len(PROPERTY_TEMPLATES[split])
    nsub, nmem = len(SUBSET_TEMPLATES[split]), len(MEMBER_TEMPLATES[split])
    sents = []
    for c in range(2):
        for k in range(L - 1):
            sents.append(Sentence("subset", (chains[c][k], chains[c][k + 1]), rng.randrange(nsub)))
        sents.append(Sentence("member", (entities[c], chains[c][entity_index[c]]), rng.randrange(nmem)))
        sents.append(Sentence("property", (chains[c][entity_index[c] + d], prop, c != negative_chain),
                              rng.randrange(ns)))
    if hard:
        adjs = rng.sample([p for p in props if p != prop], HARD_DISTRACTORS)
        for c in range(2):
            free = [i for i in range(L) if i < entity_index[c] or i > entity_index[c] + d]
            for i in rng.sample(free, HARD_DISTRACTORS // 2):
                sents.append(Sentence("property", (chains[c][i], adjs.pop(), rng.random() < 0.5),
                                      rng.randrange(ns)))
    rng.shuffle(sents)
    return DeductionExample(uid, split, d, answer, hard, chains, entities, entity_index, prop,
                            negative_chain, asked, negated_question, sents)


def _cell_counts(n: int) -> dict:
    if n % 4:
        raise ValueError("n_per_d must be a multiple of 4 for exact margins")
    base = n // 8
    cells = {(a, q, k): base for a in (0, 1) for q in (0, 1) for k in (0, 1)}
    if n % 8:
        for key in [(0, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1)]:
            cells[key] += 1
    return cells


def build_dataset(n_per_d, split, seed, ds=range(1, MAX_D + 1), hard=False) -> list[DeductionExample]:
    counts = _cell_counts(n_per_d)
    rng = random.Random(f"{seed}-{split}-{hard}")
    out = []
    for d in ds:
        order = [key for key, c in counts.items() for _ in range(c)]
        rng.shuffle(order)
        for k, (a, q, asked) in enumerate(order):
            out.append(sample_example(d, split, rng, f"ded-{split}-{'h' if hard else 's'}-d{d}-{k}",
                                      answer=bool(a), negated_question=bool(q), asked=asked, hard=hard))
    rng.shuffle(out)
    return out


def solve(ex: DeductionExample) -> tuple[bool, int]:
    """Forward chaining over the sentences only."""
    entity = ex.entities[ex.asked]
    up: dict = {}
    cat = None
    rules: dict = {}
    for s in ex.sentences:
        if s.kind == "subset":
            lo, hi = s.args
            if lo in up:
                raise ValueError(f"category {lo!r} has two subset rules")
            up[lo] = hi
        elif s.kind == "member" and s.args[0] == entity:
            if cat is not None:
                raise ValueError("entity has two memberships")
            cat = s.args[1]
        elif s.kind == "property" and s.args[1] == ex.prop:
            rules.setdefault(s.args[0], []).append(s.args[2])
    if cat is None:
        raise ValueError("asked entity has no membership")
    depth_of = {cat: 0}
    cur = cat
    while cur in up:
        nxt = up[cur]
        if nxt in depth_of:
            raise ValueError("cycle in subset rules")
        depth_of[nxt] = depth_of[cur] + 1
        cur = nxt
    hits = [(depth_of[c], pols) for c, pols in rules.items() if c in depth_of]
    if len(hits) != 1 or len(hits[0][1]) != 1:
        raise ValueError(f"expected exactly one reachable property rule, found {len(hits)}")
    depth, (pol,) = hits[0]
    return (not pol if ex.negated_question else pol), depth


def graph_id(ex: DeductionExample) -> str:
    items = sorted(json.dumps([s.kind, list(s.args)]) for s in ex.sentences)
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def audit_example(ex: DeductionExample) -> dict:
    L = HARD_CHAIN_LEN if ex.hard else CHAIN_LEN
    if not 1 <= ex.d <= MAX_D:
        raise ValueError("depth out of range")
    if len(ex.chains) != 2 or any(len(c) != L or len(set(c)) != L for c in ex.chains):
        raise ValueError("chains malformed")
    if set(ex.chains[0]) & set(ex.chains[1]):
        raise ValueError("a category appears on both chains")
    if ex.negative_chain != (ex.asked if ex.answer == ex.negated_question else 1 - ex.asked):
        raise ValueError("negative chain inconsistent with factors")
    n_dist = HARD_DISTRACTORS if ex.hard else 0
    if len(ex.sentences) != 2 * (L - 1) + 2 + 2 + n_dist:
        raise ValueError("wrong sentence count")
    subs = {s.args for s in ex.sentences if s.kind == "subset"}
    want = {(ch[k], ch[k + 1]) for ch in ex.chains for k in range(L - 1)}
    if subs != want:
        raise ValueError("subset rules differ from chain edges")
    mems = {s.args for s in ex.sentences if s.kind == "member"}
    if mems != {(ex.entities[c], ex.chains[c][ex.entity_index[c]]) for c in range(2)}:
        raise ValueError("memberships differ from entity placement")
    for c in range(2):
        if not 0 <= ex.entity_index[c] <= L - 1 - ex.d:
            raise ValueError("entity index out of range")
        want_rule = (ex.chains[c][ex.entity_index[c] + ex.d], ex.prop, c != ex.negative_chain)
        if sum(1 for s in ex.sentences if s.kind == "property" and s.args == want_rule) != 1:
            raise ValueError("property rule misplaced or wrong polarity")
        if sum(1 for s in ex.sentences if s.kind == "property" and s.args[1] == ex.prop
               and s.args[0] in ex.chains[c]) != 1:
            raise ValueError("chain does not have exactly one rule about P")
    if parse_state(render_state(ex), ex.split) != list(ex.sentences):
        raise ValueError("rendered text does not parse back to the sentences")
    if solve(ex) != (ex.answer, ex.d):
        raise ValueError("solver disagrees with gold label or depth")
    return {"graph_id": graph_id(ex)}


# ---------------------------------------------------------------- records, shortcut audit, preparation

PREP_SIZES = {"train": 1000, "dev": 200, "final": 300}
PREP_SEEDS = {False: {"train": 2026120201, "dev": 2026120202, "final": 2026120203},
              True: {"train": 2026120211, "dev": 2026120212, "final": 2026120213}}
# role -> (vocabulary split, depths)
PREP_ROLES = {"train": ("train", range(1, 4)), "dev": ("train", range(1, MAX_D + 1)),
              "final": ("test", range(1, MAX_D + 1))}


def decision_record(ex: DeductionExample, role: str, tokenizer, *, max_length: int = 2048) -> dict:
    from jevk5.prompt import decision_options, prompt_text
    from jevprobe.loop_data import sha

    audit = audit_example(ex)
    state = render_state(ex)
    crit = criterion(ex)
    question = {"type": "noul", "instructions": crit}
    prompt = prompt_text(state, crit, [t for _, t in decision_options(question)])
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not ids or len(ids) > max_length:
        raise ValueError(f"{ex.uid}: prompt length {len(ids)} exceeds the accepted range")
    return {"id": ex.uid, "base_id": ex.uid, "split": role, "source": "synthetic_deduction",
            "vocabulary_split": ex.split, "d": ex.d, "answer": ex.answer,
            "graph_id": audit["graph_id"], "family_id": audit["graph_id"],
            "state": state, "question": question, "expected": "true" if ex.answer else "false",
            "label": 0 if ex.answer else 1, "input_ids": ids, "n_tokens": len(ids),
            "prompt_sha256": sha(prompt.encode()), "tokens_sha256": sha(ids),
            "n_premises": len(ex.sentences), "endpoint_cue": {"available": False, "prediction": None},
            "deduction": {"hard": ex.hard, "negated_question": ex.negated_question, "asked": ex.asked,
                          "negative_chain": ex.negative_chain}}


def _prop_rules(ex: DeductionExample) -> list:
    """(text position, category, polarity) of each rule about the asked property, in text order."""
    return [(i, s.args[0], s.args[2]) for i, s in enumerate(ex.sentences)
            if s.kind == "property" and s.args[1] == ex.prop]


def _pred(ex: DeductionExample, polarity: bool) -> bool:
    return (not polarity) if ex.negated_question else polarity


def _shared_chars(a: str, b: str) -> int:
    return sum((Counter(a) & Counter(b)).values())


def _rule_preds(ex: DeductionExample) -> dict:
    rules = _prop_rules(ex)
    ent = ex.entities[ex.asked]
    mem_pos = next(i for i, s in enumerate(ex.sentences) if s.kind == "member" and s.args[0] == ent)
    mem_cat = ex.sentences[mem_pos].args[1]
    nearest = min(rules, key=lambda r: (abs(r[0] - mem_pos), r[0]))
    overlap = max(rules, key=lambda r: (_shared_chars(r[1], mem_cat), -r[0]))
    return {"first_rule": _pred(ex, rules[0][2]), "last_rule": _pred(ex, rules[-1][2]),
            "nearest_rule": _pred(ex, nearest[2]), "char_overlap": _pred(ex, overlap[2]),
            "negation_only": not ex.negated_question}


def _bow_cv(examples, folds: int = 5) -> float:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(CountVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))
    texts = [render_state(e) + " " + criterion(e) for e in examples]
    return float(cross_val_score(clf, texts, [e.answer for e in examples], cv=folds).mean())


SHORTCUT_METRICS = ("negation_only", "first_rule", "last_rule", "nearest_rule", "char_overlap", "bow_cv")


def shortcut_report(examples) -> dict:
    by_d: dict = {}
    for e in examples:
        by_d.setdefault(e.d, []).append(e)
    out: dict = {m: {} for m in SHORTCUT_METRICS}
    for d in sorted(by_d):
        group = by_d[d]
        preds = [_rule_preds(e) for e in group]
        for m in SHORTCUT_METRICS[:-1]:
            out[m][str(d)] = sum(p[m] == e.answer for p, e in zip(preds, group)) / len(group)
        out["bow_cv"][str(d)] = _bow_cv(group)
    return out


def shortcut_gate(report: dict, n_per_d: int) -> list:
    """Failures beyond 3 binomial SDs of 0.5. Fixed rules are two-sided (a below-chance rule can be
    flipped and exploited). bow_cv is one-sided: it is a fitted model, and cross-validation on an exactly
    balanced factorial design gives below-chance scores (anti-learning) that do not transfer."""
    tol = 3 * math.sqrt(0.25 / n_per_d)
    return [f"{m} d={d}: {v:.3f}" for m, by_d in report.items() for d, v in by_d.items()
            if (v - 0.5 > tol if m == "bow_cv" else abs(v - 0.5) > tol)]


def _round_trip(files: dict) -> None:
    from jevprobe.loop_data import read_records

    with tempfile.TemporaryDirectory() as tmp:
        for role, records in files.items():
            path = Path(tmp) / f"{role}.jsonl"
            path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records))
            rows = read_records(path, allow_final=(role == "final"), train=(role == "train"))
            if rows != json.loads(json.dumps(records)):
                raise ValueError(f"{role}: records changed in a read_records round trip")


def prepare(tokenizer, *, hard: bool, gate: bool = True) -> tuple:
    """Build train, dev and final records; returns (files, audits). Any gate failure raises ValueError."""
    seen = {"graph": {}, "prompt": {}, "token": {}, "id": {}}
    files, audits = {}, {}
    for role, (vocab, depths) in PREP_ROLES.items():
        n = PREP_SIZES[role]
        examples = [replace(e, uid=f"ded-{role}-{e.uid[4:]}")
                    for e in build_dataset(n, vocab, PREP_SEEDS[hard][role], ds=depths, hard=hard)]
        counts = Counter((e.d, e.answer) for e in examples)
        if set(counts) != {(d, a) for d in depths for a in (False, True)} or len(set(counts.values())) != 1:
            raise ValueError(f"{role}: depth/answer cells missing or unequal")
        records = [decision_record(e, role, tokenizer) for e in examples]
        for r in records:
            for kind, key in (("graph", r["graph_id"]), ("prompt", r["prompt_sha256"]),
                              ("token", r["tokens_sha256"]), ("id", r["id"])):
                if key in seen[kind]:
                    raise ValueError(f"{role}: {kind} shared with {seen[kind][key]}")
                seen[kind][key] = role
        files[role] = records
        audits[role] = {"n": len(records), "cells": {f"{d}/{a}": c for (d, a), c in sorted(counts.items())},
                        "min_tokens": min(r["n_tokens"] for r in records),
                        "max_tokens": max(r["n_tokens"] for r in records)}
        if gate:
            report = shortcut_report(examples)
            failures = shortcut_gate(report, n)
            audits[role]["shortcuts"] = report
            audits[role]["gate_failures"] = failures
            if failures:
                raise ValueError(f"{role}: shortcut audit failed: {failures}")
    _round_trip(files)
    return files, audits
