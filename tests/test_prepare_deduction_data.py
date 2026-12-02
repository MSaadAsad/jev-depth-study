import json


def test_prepare_plan_only(capsys, monkeypatch):
    import transformers
    from scripts import prepare_deduction_data as P

    def boom(*a, **k):
        raise AssertionError("tokenizer loaded")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    P.main(["--out", "/nonexistent/x"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["hard"] is False
