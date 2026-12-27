"""Run against a live falconrs --server, optionally passing its port."""
import json
import sys
import urllib.error
import urllib.request

base = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8080")


def request(path, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        if body.get("stream"):
            return [line[6:].strip() for line in response.read().decode().splitlines()
                    if line.startswith("data: ")]
        return json.load(response)


assert request("/health")["status"] == "ok"
model = request("/v1/models")["data"][0]["id"]
chat = "/v1/chat/completions"
params = dict(model=model, messages=[dict(role="user", content="What is the capital of France?")], max_tokens=8)
answer = request(chat, **params)["choices"][0]["message"]["content"]
assert "Paris" in answer, answer
assert request("/completion", prompt="Hello", n_predict=2)["tokens_predicted"] <= 2
assert request("/v1/completions", prompt="Hello", max_tokens=2)["choices"][0]["index"] == 0
events = request(chat, **params, stream=True)
assert events[-1] == "[DONE]"
assert "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1]) == answer
assert json.loads(request("/completion", prompt="Hello", stream=True, n_predict=2)[-1])["stop"]
try:
    request(chat, messages=[])
except urllib.error.HTTPError as error:
    assert error.code == 400
else:
    raise AssertionError("Invalid request accepted")
print("Server smoke tests passed")
