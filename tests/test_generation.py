"""M1 CPU regressions with seeded, randomly initialized Qwen2 weights."""

from typing import Any

import pytest
import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from mini_pd_engine.engine import generate


@pytest.fixture(scope="module")
def model() -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=None,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2ForCausalLM(config).cpu().eval()


def test_logits_and_tokens_match_hf_for_independent_requests(model: Qwen2ForCausalLM) -> None:
    settings = GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        max_new_tokens=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )
    for prompt in ([1, 7, 7, 5], [1, 3], [1, 7, 7, 5]):
        input_ids = torch.tensor([prompt])
        reference = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            generation_config=settings,
        )
        actual_logits: list[torch.Tensor] = []

        def record_logits(index: int, logits: torch.Tensor) -> None:
            actual_logits.append(logits.detach().clone())

        result = generate(
            model,
            input_ids,
            max_new_tokens=4,
            eos_token_ids=(),
            on_logits=record_logits,
        )
        assert result.finish_reason == "length"
        assert result.token_ids == tuple(reference.sequences[0, len(prompt):].tolist())
        assert len(actual_logits) == len(reference.logits) == 4
        for actual, expected in zip(actual_logits, reference.logits, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_prefill_and_decode_append_only_the_last_sampled_token(model: Qwen2ForCausalLM) -> None:
    inputs: list[list[int]] = []
    cache_lengths: list[int] = []
    prompt = [1, 5, 9, 11]

    def capture_step(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: CausalLMOutputWithPast,
    ) -> None:
        input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        tokens = input_ids[0].tolist()
        previous_length = cache_lengths[-1] if cache_lengths else 0
        next_length = previous_length + len(tokens)
        # HF versions can derive positions from the cache instead of explicit IDs.
        for name in ("cache_position", "position_ids"):
            if kwargs.get(name) is not None:
                assert kwargs[name].flatten().tolist() == list(range(previous_length, next_length))
        if kwargs.get("attention_mask") is not None:
            assert kwargs["attention_mask"].shape[-1] == next_length
        inputs.append(tokens)
        cache_lengths.append(int(output.past_key_values.get_seq_length()))

    with model.register_forward_hook(capture_step, with_kwargs=True):
        result = generate(
            model, torch.tensor([prompt]), max_new_tokens=3, eos_token_ids=(), max_model_len=7
        )
    assert result.finish_reason == "length"
    assert inputs == [prompt, [result.token_ids[0]], [result.token_ids[1]]]
    assert cache_lengths == [4, 5, 6]


@pytest.mark.parametrize(
    ("forced_token", "limit", "expected_reason"),
    [(2, 4, "stop"), (3, 1, "stop"), (7, 1, "length"), (7, 3, "length")],
)
def test_eos_and_output_limit(
    model: Qwen2ForCausalLM, forced_token: int, limit: int, expected_reason: str
) -> None:
    calls = 0

    def force_logits(
        module: torch.nn.Module, args: tuple[Any, ...], output: CausalLMOutputWithPast
    ) -> None:
        nonlocal calls
        calls += 1
        # A 1.1 repetition penalty would reverse the choice for repeated token 7.
        output.logits.fill_(0)
        output.logits[..., 4] = 0.99
        output.logits[..., forced_token] = 1.0

    with model.register_forward_hook(force_logits):
        result = generate(
            model, torch.tensor([[1, 7]]), max_new_tokens=limit, eos_token_ids=(2, 3)
        )
    expected_count = 1 if expected_reason == "stop" else limit
    assert result.finish_reason == expected_reason
    assert result.token_ids == (forced_token,) * expected_count
    assert calls == expected_count


@pytest.mark.parametrize(
    ("prompt", "limit", "context_limit"),
    [([], 1, 4), ([1], 0, 4), ([1, 2, 3], 2, 4)],
)
def test_invalid_lengths_fail_before_prefill(
    model: Qwen2ForCausalLM, prompt: list[int], limit: int, context_limit: int
) -> None:
    def reject_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        pytest.fail("forward ran before validating prompt and output lengths")

    with model.register_forward_pre_hook(reject_forward), pytest.raises(ValueError):
        generate(
            model,
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=limit,
            eos_token_ids=(2, 3),
            max_model_len=context_limit,
        )
