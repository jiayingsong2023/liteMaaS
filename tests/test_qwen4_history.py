"""Alignment of the single-token Decode histories used by the comparison runner."""

import json
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.parametrize("outputs", [2, 512])
def test_llama_history_excludes_last_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outputs: int,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import llama_history

    prompt = [101, 202, 303]
    predictions = list(range(outputs))
    report = tmp_path / "llama.json"
    report.write_text(json.dumps({"rows": [{"input_ids": prompt, "output_ids": predictions}] * 3}))
    assert llama_history(report, prompt, outputs) == predictions[:-1]


@pytest.mark.parametrize("rows", [
    [],
    [{"input_ids": [], "output_ids": [1, 2]}],
    [{"input_ids": [6], "output_ids": [1, 2]}],
    [{"input_ids": [5], "output_ids": []}],
    [{"input_ids": [5], "output_ids": [1, 2, 3]}],
    [{"input_ids": [5], "output_ids": [1, -1]}],
    [{"input_ids": [5], "output_ids": [1, True]}],
    [{"input_ids": [5], "output_ids": [1, 2]}, {"input_ids": [5], "output_ids": [1, 3]}],
])
def test_llama_history_rejects_unmatched_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]],
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import llama_history

    report = tmp_path / "llama.json"
    report.write_text(json.dumps({"rows": rows}))
    with pytest.raises(ValueError):
        llama_history(report, [5], 2)
