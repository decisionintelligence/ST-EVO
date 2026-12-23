import io
import json
import tarfile

import pytest

from experiments import benchmarks
from experiments.benchmarks import load_records, score


@pytest.mark.parametrize("split", ["train", "test"])
def test_aqua_streams_only_requested_split(tmp_path, monkeypatch, split):
    monkeypatch.setattr(benchmarks, "_DATASETS", tmp_path)
    (tmp_path / "aqua").mkdir()
    row = {"question": "Pick two.", "options": ["A) 1", "B) 2"],
           "correct": "B", "rationale": "hidden explanation"}
    # An early limit must not parse the rest of the large JSONL file.
    (tmp_path / "aqua" / f"{split}.json").write_text(json.dumps(row) + "\nnot JSON\n")
    record = next(load_records("aqua", split))
    assert "B) 2" in record["task"] and "hidden" not in record["task"]
    solved, details = score("aqua", record, [r"\boxed{B}"])
    assert solved and details["Step"] == row["rationale"]
    assert details["Attempt answer"] == "B"
    assert not score("aqua", record, ["The answer is A", "B"])[0]


@pytest.mark.parametrize("split", ["train", "test"])
def test_multiarith_needs_only_requested_split(tmp_path, monkeypatch, split):
    monkeypatch.setattr(benchmarks, "_DATASETS", tmp_path)
    (tmp_path / "multiarith").mkdir()
    (tmp_path / "multiarith" / f"{split}.json").write_text(
        json.dumps([{"question": "How many?", "final_ans": "-1,250"}])
    )
    record, = load_records("multiarith", split)
    assert score("multiarith", record, ["The answer is -1,250."])[0]
    assert not score("multiarith", record, ["1250"])[0]


@pytest.mark.parametrize("domain,make_row", [
    ("gsm8k", lambda name: {"question": name, "answer": "hidden work\n#### 1,024"}),
    ("svamp", lambda name: {"Body": name, "Question": "How many?", "Answer": 5,
                            "Equation": "hidden work"}),
    ("humaneval", lambda name: {"prompt": name, "test": "hidden test"}),
    ("ds1000", lambda name: {"prompt": name, "code_context": "hidden test",
                             "metadata": {"library": "hidden library"}}),
])
def test_single_file_phases_keep_source_order_and_hide_labels(tmp_path, domain, make_row):
    names = ["zebra", "ant"]
    rows = [make_row(name) for name in names]
    path = tmp_path / "custom"
    path.write_text(json.dumps(rows) if domain == "svamp" else "\n".join(map(json.dumps, rows)))
    records = list(load_records(domain, "train", path))
    assert records == list(load_records(domain, "test", path))
    for name, record in zip(names, records, strict=True):
        assert name in record["task"] and "hidden" not in record["task"]

    first = records[0]
    if domain == "gsm8k":
        solved, details = score(domain, first, ["The answer is 1,024."])
        assert solved and details["Question"] == "zebra" and details["Step"] == "hidden work"
    elif domain == "svamp":
        solved, details = score(domain, first, [r"\boxed{5}"])
        assert solved and details["Question"] == "zebra How many?"
    else:
        # Empty responses never run the test harness or any generated code.
        solved, details = score(domain, first, [])
        assert not solved
        if domain == "humaneval":
            assert details["Tests"] == "hidden test"
        else:
            assert details["Metadata"] == rows[0]["metadata"]
    json.dumps(details, allow_nan=False)


@pytest.mark.parametrize("domain", ["gsm8k", "svamp", "multiarith"])
def test_missing_numeric_answer_does_not_score_as_zero(domain):
    record = {"task": "What is left?", "answer": "0"}
    assert not score(domain, record, ["no answer"])[0]
    assert not score(domain, record, [r"\boxed"])[0]
    assert score(domain, record, ["0"])[0]


@pytest.mark.parametrize("domain", ["gsm8k", "svamp", "multiarith"])
def test_numeric_scoring_preserves_decimal_and_sign(domain):
    record = {"task": "How much?", "answer": "0.5"}
    assert score(domain, record, ["The answer is 0.5."])[0]
    assert not score(domain, record, ["The answer is -0.5."])[0]


@pytest.mark.parametrize("phase,split", [("train", "dev"), ("test", "test"), ("val", "val")])
def test_mmlu_reads_only_requested_split_from_cached_archive(tmp_path, monkeypatch, phase, split):
    from datasets.MMLU import download

    root = tmp_path / "data"
    monkeypatch.setattr(download, "DATA_PATH", root)
    with tarfile.open(tmp_path / "data.tar", "w") as archive:
        for name in ("dev", "val", "test"):
            row = f"{name} question,001,NA,three,four,B\n".encode()
            member = tarfile.TarInfo(f"data/{name}/questions.csv")
            member.size = len(row)
            archive.addfile(member, io.BytesIO(row))

    record, = load_records("mmlu", phase)
    assert list(root.iterdir()) == [root / split]
    assert record["task"].startswith(f"{split} question\nOption A: 001\nOption B: NA\n")
    assert score("mmlu", record, ["The answer is Option B"])[0]
    assert not score("mmlu", record, ["The answer is"])[0]
    assert not score("mmlu", record, ["A"])[0]


def test_custom_mmlu_split_does_not_use_default_data(tmp_path):
    csv = tmp_path / "topic.csv"
    csv.write_text("Custom question,A,B,C,D,C\n")
    record, = load_records("mmlu", "test", csv)
    assert record["task"].startswith("Custom question\n")
    assert score("mmlu", record, ["C"])[0]
    with pytest.raises(FileNotFoundError):
        list(load_records("mmlu", "train", tmp_path / "missing"))


def test_unsupported_split_cannot_fall_through_to_test_data():
    with pytest.raises(ValueError, match="split"):
        list(load_records("aqua", "val"))
