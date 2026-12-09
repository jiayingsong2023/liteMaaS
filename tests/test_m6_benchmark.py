from pathlib import Path
from runpy import run_path

import pytest


runner = run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "run_baseline.py"))
Observation = runner["Observation"]
parse_sse = runner["parse_sse"]
scenarios = runner["scenarios"]
summarize = runner["summarize"]


def test_sse_timing_uses_visible_text_boundary() -> None:
    data = [
        b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"content":"one"},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"content":" two"},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        b'data: [DONE]',
    ]
    observation = Observation("128+32", 1_000_000, completed_ns=11_000_000)
    parse_sse(data, observation, iter((2_000_000, 3_000_000, 7_000_000, 9_000_000, 10_000_000)).__next__)
    assert observation.text == "one two"
    metrics = summarize([observation], {"prefill_steps": 1, "decode_steps": 2}, 10_000_000)
    assert metrics["ttft"]["p50_ms"] == 2.0
    assert metrics["visible_chunk_itl"]["p50_ms"] == 4.0
    assert metrics["generated_tokens"] == 3
    assert metrics["token_itl"]["n"] == 0


@pytest.mark.parametrize("last", [b"data: [DONE]", b'data: {"error":{"message":"cancelled"}}'])
def test_sse_transport_success_still_requires_finish_reason(last: bytes) -> None:
    with pytest.raises(ValueError):
        parse_sse([last], Observation("128+32", 0))


def test_matrix_is_deterministic_and_checks_context_and_capacity_separately() -> None:
    matrix = scenarios("full", 261209)
    assert matrix == scenarios("full", 261209)
    assert len(matrix) == 24
    assert [(trial.cases[0].prompt_tokens, trial.cases[0].max_output) for trial in matrix if trial.reject] == [
        (3969, 128), (4096, 128),
    ]
    assert [trial.name for trial in matrix if trial.capacity_probe] == ["capacity-3968+128/c4"]
