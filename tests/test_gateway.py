from typing import cast

import pytest
from pydantic import ValidationError
from transformers import PreTrainedTokenizerBase

from mini_pd_engine.gateway import ChatRequest, TextOutput, frame
from mini_pd_engine.remote.runtime_pb2 import TokenEvent


def test_stream_keeps_incomplete_utf8_until_tokenizer_completes_character() -> None:
    class Tokenizer:
        def decode(self, tokens: list[int], **kwargs: object) -> str:
            return {1: "\ufffd", 2: "你", 3: "你好"}[len(tokens)]

    out = TextOutput(cast(PreTrainedTokenizerBase, Tokenizer()))
    assert out.add(TokenEvent(token_id=1)) == ""
    assert out.add(TokenEvent(token_id=2)) == "你"
    assert out.add(TokenEvent(token_id=3, finish_reason="stop")) == "好"
    assert frame({"text": out.text}) == 'data: {"text": "你好"}\n\n'


@pytest.mark.parametrize("invalid", [{"n": 2}, {"temperature": 0.5}, {"max_tokens": 129}])
def test_gateway_rejects_unsupported_sampling(invalid: dict[str, int | float]) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "messages": [{"role": "user", "content": "Hello"}], **invalid,
        })
