"""Verify health and OpenAI JSON/SSE output through a locally forwarded Gateway."""

import argparse
import json
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    for check in ("healthz", "readyz"):
        with urlopen(f"{base}/{check}", timeout=10) as response:
            body = json.load(response)
        assert body["status"] == {"healthz": "alive", "readyz": "ready"}[check]

    def request(stream: bool) -> bytes:
        data = json.dumps({
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "stream": stream,
        }).encode()
        call = Request(f"{base}/v1/chat/completions", data=data,
                       headers={"Content-Type": "application/json"})
        with urlopen(call, timeout=45) as response:
            if stream:
                assert response.headers.get_content_type() == "text/event-stream"
            return response.read()

    complete = json.loads(request(False))["choices"][0]
    payloads = [line[6:] for line in request(True).decode().splitlines() if line.startswith("data: ")]
    assert payloads.pop() == "[DONE]"
    choices = [json.loads(payload)["choices"][0] for payload in payloads]
    assert choices[0]["delta"] == {"role": "assistant"}
    text = "".join(choice["delta"].get("content", "") for choice in choices)
    assert text == complete["message"]["content"] == "Hello! How can I assist you today?"
    assert choices[-1]["finish_reason"] == complete["finish_reason"] == "stop"
    print(json.dumps({"text": text, "finish_reason": "stop", "sse_chunks": len(choices)}))


if __name__ == "__main__":
    main()
