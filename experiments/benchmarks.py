"""Benchmark inputs and scoring shared by training and evaluation."""

from collections.abc import Iterator
import json
from pathlib import Path
import re


_DATASETS = Path(__file__).resolve().parents[1] / "datasets"
_SINGLE_FILES = {
    "gsm8k": "gsm8k/gsm8k.jsonl",
    "svamp": "svamp/svamp.json",
    "humaneval": "humaneval/humaneval-py.jsonl",
    "ds1000": "ds-1000/test.jsonl",
}


def _rows(path: Path, *, array: bool = False) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        if array:
            yield from json.load(stream)
        else:
            for line in stream:
                if not line.isspace():
                    yield json.loads(line)


def _mmlu_records(split: str, path: Path | None) -> Iterator[dict]:
    from datasets.mmlu_dataset import MMLUDataset

    dataset = MMLUDataset("dev" if split == "train" else split, path)
    for row in dataset:
        record = dataset.record_to_input(row)
        record["answer"] = dataset.record_to_target_answer(row)
        yield record


def load_records(domain: str, split: str, path: Path | None = None) -> Iterator[dict]:
    """Only record['task'] is model input. All other fields are for scoring.

    For single-file benchmarks, both phases follow source order. The evaluation
    loop excludes the checkpoint's trained task hashes before applying a limit.
    A path overrides just the requested split (a CSV or split directory for MMLU).
    """
    if split not in ("train", "test") and not (domain == "mmlu" and split == "val"):
        raise ValueError(f"Unsupported split {split!r} for {domain}")
    if domain == "mmlu":
        return _mmlu_records(split, path)
    if domain in ("aqua", "multiarith"):
        path = path or _DATASETS / domain / f"{split}.json"
    elif domain in _SINGLE_FILES:
        path = path or _DATASETS / _SINGLE_FILES[domain]
    else:
        raise ValueError(f"Unknown benchmark: {domain}")

    if domain == "aqua":
        from datasets.aqua_dataset import aqua_data_process
        return aqua_data_process(_rows(path))
    if domain == "multiarith":
        from datasets.multiarith_dataset import multiarith_data_process
        return multiarith_data_process(_rows(path, array=True))
    if domain == "gsm8k":
        from datasets.gsm8k_dataset import gsm_data_process
        return gsm_data_process(_rows(path))
    if domain == "svamp":
        from datasets.svamp_dataset import svamp_data_process
        return svamp_data_process(_rows(path, array=True))
    if domain == "ds1000":
        from datasets.ds1000_dataset import ds1000_data_process
        return ds1000_data_process(_rows(path))
    return ({"task": row["prompt"], "test": row["test"]} for row in _rows(path))


def _score_humaneval(record: dict, response: str) -> tuple[bool, dict]:
    block = re.search(r"```(?:python)?\s*(.*?)```", response, re.IGNORECASE | re.DOTALL)
    code = (block.group(1) if block else response).strip()
    solved = False
    if code:
        from STEVO.tools.coding.python_executor import PyExecutor
        solved, _, _ = PyExecutor().execute(code, [record["test"]], timeout=100)
    return solved, {
        "Question": record["task"], "Tests": record["test"],
        "Attempt answer": code, "Solution": code,
    }


def score(domain: str, record: dict, answers: list[str]) -> tuple[bool, dict]:
    """Score the graph's first answer and return per-question log fields."""
    response = answers[0] if answers else ""
    if domain == "humaneval":
        return _score_humaneval(record, response)
    if domain == "ds1000":
        from datasets.ds1000_dataset import ds1000_evaluate_single

        result = ds1000_evaluate_single(record, response)
        solved = result["score"] == 1
        return solved, {
            "Prompt": record["task"],
            "Generated Code Context": "Pass" if solved else result["message"],
            "Raw Response": response,
            "Error Message": result["message"],
            "Metadata": record["metadata"],
        }

    if domain == "mmlu":
        from datasets.mmlu_dataset import MMLUDataset
        prediction = MMLUDataset.postprocess_answer(response.strip())
    elif domain == "aqua":
        from datasets.aqua_dataset import aqua_get_predict
        prediction = aqua_get_predict(response)
    elif domain == "gsm8k":
        from datasets.gsm8k_dataset import gsm_get_predict
        prediction = gsm_get_predict(response.replace(",", ""))
    elif domain == "svamp":
        from datasets.svamp_dataset import svamp_get_predict
        prediction = svamp_get_predict(response)
    elif domain == "multiarith":
        from datasets.multiarith_dataset import multiarith_get_predict
        prediction = multiarith_get_predict(response)
    else:
        raise ValueError(f"Unknown benchmark: {domain}")

    if domain in ("aqua", "mmlu"):
        solved = prediction == record["answer"]
    else:
        solved = bool(prediction) and float(prediction) == float(record["answer"])
    details = {
        "Question": record["task"], "Answer": record["answer"],
        "Response": answers, "Attempt answer": prediction,
    }
    if "step" in record:
        details["Step"] = record["step"]
    return solved, details
