import dataclasses
import random

import pytest

from jevprobe.data import deduction as D
from jevprobe.data.vocab import name_pool


def test_pools_disjoint_and_pseudo():
    tr, te = D.category_pool("train"), D.category_pool("test")
    assert len(tr) >= 400 and len(te) >= 400
    assert len(set(tr)) == len(tr) and len(set(te)) == len(te)
    assert not set(tr) & set(te)
    names = {n.lower() for s in ("train", "test") for n in name_pool(s)}
    assert not (set(tr) | set(te)) & names
    assert not (set(tr) | set(te)) & D.BLOCKLIST
    for w in ("gallus", "nardus", "palmus", "saltus", "fastus", "palpus", "litmus", "rattus", "turdus"):
        assert w in D.BLOCKLIST and w not in tr and w not in te
    assert all(w.islower() and w.isalpha() for w in tr + te)
    assert not set(D.PROPERTIES["train"]) & set(D.PROPERTIES["test"])
    assert all(len(v) >= 12 for v in D.PROPERTIES.values())
    for T in (D.SUBSET_TEMPLATES, D.MEMBER_TEMPLATES, D.PROPERTY_TEMPLATES):
        assert all(len(v) >= 3 for v in T.values())
        flat = lambda s: {t for pair in T[s] for t in pair}
        assert not flat("train") & flat("test")


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("d", range(1, 7))
def test_example_solves_to_gold(d, hard):
    rng = random.Random(d * 7 + hard)
    for k in range(20):
        ex = D.sample_example(
            d, rng.choice(["train", "test"]), rng, f"u{k}",
            answer=rng.random() < 0.5, negated_question=rng.random() < 0.5,
            asked=rng.randrange(2), hard=hard,
        )
        assert D.solve(ex) == (ex.answer, ex.d)
        assert D.audit_example(ex)["graph_id"] == D.graph_id(ex)


@pytest.mark.parametrize("n", [200, 300, 1000])
def test_factor_margins_exact(n):
    exs = D.build_dataset(n, "test", 1)
    for d in range(1, 7):
        sub = [e for e in exs if e.d == d]
        assert len(sub) == n
        for f in ("answer", "negated_question", "asked", "negative_chain"):
            assert sum(int(getattr(e, f)) for e in sub) == n // 2, (n, d, f)


def test_build_requires_multiple_of_four():
    with pytest.raises(ValueError):
        D.build_dataset(10, "train", 0)


def test_sentence_counts():
    rng = random.Random(0)
    std = D.sample_example(3, "train", rng, "a", answer=True, negated_question=False, asked=0)
    hard = D.sample_example(3, "train", rng, "b", answer=True, negated_question=False, asked=0, hard=True)
    assert len(std.sentences) == 26
    assert len(hard.sentences) == 2 * 15 + 2 + 2 + 4
    assert len(hard.chains[0]) == D.HARD_CHAIN_LEN


def _ex(**kw):
    args = dict(answer=True, negated_question=False, asked=0)
    args.update(kw)
    return D.sample_example(3, "train", random.Random(5), "t", **args)


def test_audit_rejects_tampering():
    ex = _ex()
    D.audit_example(ex)
    with pytest.raises(ValueError):
        D.audit_example(dataclasses.replace(ex, answer=not ex.answer))
    sents = list(ex.sentences)
    i = next(i for i, s in enumerate(sents) if s.kind == "property")
    cat, prop, pol = sents[i].args
    c = next(c for c in (0, 1) if cat in ex.chains[c])
    j = ex.chains[c].index(cat)
    new = ex.chains[c][j - 1 if j > 0 else j + 1]
    sents[i] = dataclasses.replace(sents[i], args=(new, prop, pol))
    with pytest.raises(ValueError):
        D.audit_example(dataclasses.replace(ex, sentences=sents))
    chains = [list(ex.chains[0]), list(ex.chains[1])]
    chains[1][0] = chains[0][0]
    with pytest.raises(ValueError):
        D.audit_example(dataclasses.replace(ex, chains=chains))


def test_graph_id_ignores_order():
    ex = _ex(hard=True)
    s = list(ex.sentences)
    random.Random(9).shuffle(s)
    assert D.graph_id(dataclasses.replace(ex, sentences=s)) == D.graph_id(ex)


def test_round_trip_and_render():
    import json
    ex = _ex(negated_question=True)
    assert D.DeductionExample.from_dict(json.loads(json.dumps(ex.to_dict()))) == ex
    assert D.criterion(ex).startswith("Is ") and " not " in D.criterion(ex)
    assert ex.entities[ex.asked] in D.render_state(ex)


@pytest.mark.parametrize("hard", [False, True])
def test_parse_state_round_trips(hard):
    rng = random.Random(3)
    for d in range(1, 7):
        for split in ("train", "test"):
            ex = D.sample_example(d, split, rng, "p", answer=bool(d % 2), negated_question=bool(d % 3 == 0),
                                  asked=d % 2, hard=hard)
            assert D.parse_state(D.render_state(ex), split) == ex.sentences


def test_audit_rejects_corrupted_rendering(monkeypatch):
    ex = _ex()
    D.audit_example(ex)
    orig = D.render_sentence

    def flipped(s, split):
        if s.kind == "property":
            s = dataclasses.replace(s, args=(s.args[0], s.args[1], not s.args[2]))
        return orig(s, split)

    monkeypatch.setattr(D, "render_sentence", flipped)
    with pytest.raises(ValueError):
        D.audit_example(ex)


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [abs(hash(w)) % 1000 + 1 for w in text.split()]


def test_record_round_trips_read_records(tmp_path):
    from jevprobe.loop_data import read_records
    exs = D.build_dataset(4, "train", 7, ds=range(1, 4))
    recs = [D.decision_record(e, "train", FakeTok()) for e in exs]
    assert len(recs) == 12
    assert recs[0]["source"] == "synthetic_deduction" and recs[0]["endpoint_cue"] == {"available": False, "prediction": None}
    assert set(recs[0]["deduction"]) == {"hard", "negated_question", "asked", "negative_chain"}
    path = tmp_path / "train.jsonl"
    import json
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    assert len(read_records(path, train=True)) == 12


@pytest.mark.parametrize("hard", [False, True])
def test_shortcut_report_near_chance(hard):
    exs = D.build_dataset(200, "train", 5, hard=hard)
    rep = D.shortcut_report(exs)
    assert set(rep) == {"negation_only", "first_rule", "last_rule", "nearest_rule", "char_overlap", "bow_cv"}
    assert D.shortcut_gate(rep, 200) == []


def test_gate_catches_leak():
    exs = [e for e in D.build_dataset(200, "train", 5) if e.negative_chain != e.asked]
    rep = D.shortcut_report(exs)
    fails = D.shortcut_gate(rep, 100)
    assert any(f.startswith("negation_only") for f in fails)


def test_prepare_small(monkeypatch):
    monkeypatch.setattr(D, "PREP_SIZES", {"train": 8, "dev": 4, "final": 4})
    files, audits = D.prepare(FakeTok(), hard=False, gate=False)
    assert set(files) == {"train", "dev", "final"}
    assert len(files["train"]) == 24 and len(files["dev"]) == 24 and len(files["final"]) == 24
    ids = [r["id"] for rs in files.values() for r in rs]
    assert len(set(ids)) == len(ids)
    assert audits["train"]["max_tokens"] >= audits["train"]["min_tokens"]


def test_gate_bow_cv_one_sided():
    base = {m: {"1": 0.5} for m in D.SHORTCUT_METRICS}
    assert D.shortcut_gate({**base, "bow_cv": {"1": 0.35}}, 300) == []
    assert any(f.startswith("bow_cv") for f in D.shortcut_gate({**base, "bow_cv": {"1": 0.65}}, 300))
    assert any(f.startswith("first_rule") for f in D.shortcut_gate({**base, "first_rule": {"1": 0.35}}, 300))
