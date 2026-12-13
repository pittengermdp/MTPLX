#!/usr/bin/env python3
"""Record the Python server's answers to the contract cases.

Run it with the MTPLX runtime venv's Python, from the repository root, against a
Python server started on a spare port (never a production port; README.md has
the launch command):

    PYTHONPATH=$PWD "$PY" -I rust/tools/contract/record.py \
        --base-url http://127.0.0.1:8096 --pack "$P" --encode "$B" \
        --out rust/crates/mtplx-server/tests/fixtures/python

Each case becomes `<out>/<name>.json`:

- `request`: the method, path and body sent;
- `response`: the status, the headers that matter, and the JSON body or the
  server-sent event frames (`{"event", "data"}`, `{"comment"}`);
- `raw` (model cases): the chat request the route runs (Responses and Messages
  are translated with Python's own `translate_request` and
  `_anthropic_to_chat_request`), its prompt ids from `mtplx-rs encode`, and
  the text Python's `/v1/completions` generates for those ids with the same
  token budget, greedy. That text keeps `</think>` and the tool-call markup the
  chat route parses, so the Rust tests can replay it through a fake backend.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import http.client
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

DROPPED_HEADERS = {"date", "server", "content-length", "transfer-encoding", "connection"}


def expand_tools(value: Any, tools: dict[str, Any]) -> Any:
    """Replace each "$name" in a tools list with the shared tool of that name."""
    if isinstance(value, dict):
        return {k: expand_tools(v, tools) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_tools(v, tools) for v in value]
    if isinstance(value, str) and value.startswith("$") and value[1:] in tools:
        return copy.deepcopy(tools[value[1:]])
    return value


class Client:
    def __init__(self, base_url: str, timeout: float) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.port in (8000, 8003):
            raise SystemExit("refusing a production port: start a server on a spare port")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.timeout = timeout

    def send(
        self,
        method: str,
        path: str,
        body: Any = None,
        raw_body: str | None = None,
        sse_frames: int | None = None,
    ) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        headers = {"Accept": "*/*"}
        payload = None
        if raw_body is not None:
            payload = raw_body.encode()
            headers["Content-Type"] = "application/json"
        elif body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        record: dict[str, Any] = {
            "status": response.status,
            "headers": {
                k.lower(): v
                for k, v in response.getheaders()
                if k.lower() not in DROPPED_HEADERS
            },
        }
        content_type = response.getheader("content-type", "")
        if content_type.startswith("text/event-stream"):
            record["frames"] = read_sse(response, sse_frames)
        else:
            data = response.read().decode("utf-8", errors="replace")
            try:
                record["body"] = json.loads(data)
            except json.JSONDecodeError:
                record["text"] = data
        conn.close()
        return record


def read_sse(response: http.client.HTTPResponse, limit: int | None) -> list[dict[str, Any]]:
    """Frames in order: data frames (with their event name) and comments."""
    frames: list[dict[str, Any]] = []
    event: str | None = None
    data: list[str] = []
    while True:
        line = response.readline()
        if not line:
            break
        text = line.decode("utf-8").rstrip("\r\n")
        if text == "":
            if data:
                joined = "\n".join(data)
                try:
                    parsed: Any = json.loads(joined)
                except json.JSONDecodeError:
                    parsed = joined
                frame: dict[str, Any] = {"data": parsed}
                if event is not None:
                    frame = {"event": event, "data": parsed}
                frames.append(frame)
                if limit is not None and len([f for f in frames if "data" in f]) >= limit:
                    break
            event, data = None, []
        elif text.startswith(":"):
            frames.append({"comment": text[1:].strip()})
        elif text.startswith("event:"):
            event = text[len("event:"):].strip()
        elif text.startswith("data:"):
            data.append(text[len("data:"):].lstrip(" "))
    return frames


def scrub(text: str) -> str:
    """The fixture text with the home directory written as `~`."""
    return text.replace(json.dumps(str(Path.home()))[1:-1], "~")


def chat_request_for(path: str, body: dict[str, Any]) -> dict[str, Any]:
    """The chat request Python's route runs for `body`."""
    if path == "/v1/chat/completions":
        return copy.deepcopy(body)
    if path == "/v1/responses":
        from mtplx.server import responses as responses_api

        conversion = responses_api.translate_request(
            responses_api.ResponsesRequest.model_validate(body)
        )
        return json.loads(json.dumps(dict(conversion.chat), default=str))
    if path == "/v1/messages":
        from mtplx.server import openai as oa

        request = oa.AnthropicMessagesRequest.model_validate(body)
        chat = oa._anthropic_to_chat_request(request, fold_client_metadata=False, defer_tools=True)
        chat.stream = False
        return json.loads(chat.model_dump_json(exclude_none=True))
    raise ValueError(f"no chat request for {path}")


def token_budget(path: str, body: dict[str, Any]) -> int:
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        if isinstance(body.get(key), int):
            return int(body[key])
    raise ValueError(f"{path}: a raw case needs a token budget")


def encode(binary: str, pack: str, chat_request: dict[str, Any]) -> list[int]:
    out = subprocess.run(
        [binary, "encode", "--pack", pack, "--request", "-"],
        input=json.dumps(chat_request),
        capture_output=True,
        text=True,
        check=True,
    )
    return list(json.loads(out.stdout)["prompt_ids"])


def text_ids(pack: str, text: str) -> list[int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(pack) / "tokenizer-compat" / "tokenizer.json"))
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def prompt_tokens_of(path: str, body: Any) -> int | None:
    if not isinstance(body, dict):
        return None
    usage = body.get("usage") or {}
    if path in ("/v1/chat/completions", "/v1/completions"):
        return usage.get("prompt_tokens")
    if path == "/v1/responses":
        return usage.get("input_tokens")
    if path == "/v1/messages":
        if usage.get("input_tokens") is None:
            return None
        return int(usage["input_tokens"]) + int(usage.get("cache_read_input_tokens") or 0)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--encode", required=True, help="the mtplx-rs binary")
    parser.add_argument("--cases", default="rust/tools/contract/cases.json")
    parser.add_argument("--out", default="rust/crates/mtplx-server/tests/fixtures/python")
    parser.add_argument("--only", nargs="*", help="record only these cases (index.json keeps the others)")
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    spec = json.loads(Path(args.cases).read_text())
    tools = spec.get("tools", {})
    client = Client(args.base_url, args.timeout)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, dict[str, Any]] = {}
    problems: list[str] = []

    for case in spec["cases"]:
        name = case["name"]
        if args.only and name not in args.only:
            continue
        body = expand_tools(case.get("body"), tools)
        if isinstance(body, dict) and isinstance(body.get("prompt"), str) and body["prompt"].startswith("$ids:"):
            body["prompt"] = text_ids(args.pack, body["prompt"][len("$ids:"):])
        response = client.send(
            case["method"],
            case["path"],
            body=body,
            raw_body=case.get("raw_body"),
            sse_frames=case.get("sse_frames"),
        )
        fixture: dict[str, Any] = {
            "name": name,
            "request": {"method": case["method"], "path": case["path"]},
            "response": response,
        }
        if "raw_body" in case:
            fixture["request"]["raw_body"] = case["raw_body"]
        elif body is not None:
            fixture["request"]["body"] = body

        raw = case.get("raw")
        if raw == "self":
            choice = (response.get("body") or {}).get("choices", [{}])[0]
            fixture["raw"] = {
                "text": choice.get("text"),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": ((response.get("body") or {}).get("usage") or {}).get("completion_tokens"),
            }
        elif raw:
            chat_request = chat_request_for(case["path"], body)
            ids = encode(args.encode, args.pack, chat_request)
            completion_body: dict[str, Any] = {
                "prompt": ids,
                "max_tokens": token_budget(case["path"], body),
                "temperature": 0,
            }
            if case.get("raw_logprobs") is not None:
                completion_body["logprobs"] = case["raw_logprobs"]
            completion = client.send("POST", "/v1/completions", body=completion_body)
            choice = (completion.get("body") or {}).get("choices", [{}])[0]
            fixture["raw"] = {
                "chat_request": chat_request,
                "prompt_ids": ids,
                "text": choice.get("text"),
                "finish_reason": choice.get("finish_reason"),
                "logprobs": choice.get("logprobs"),
                "completion_tokens": ((completion.get("body") or {}).get("usage") or {}).get("completion_tokens"),
            }
            python_count = prompt_tokens_of(case["path"], response.get("body"))
            fixture["raw"]["python_prompt_tokens"] = python_count
            if python_count is not None and python_count != len(ids):
                problems.append(f"{name}: Python counted {python_count} prompt tokens, mtplx-rs encode {len(ids)}")
        elif case.get("raw_from"):
            fixture["raw_from"] = case["raw_from"]

        (out / f"{name}.json").write_text(scrub(json.dumps(fixture, indent=1, ensure_ascii=False)) + "\n")
        recorded[name] = fixture
        status = response["status"]
        frames = len(response.get("frames", []))
        print(f"{name}: {status}" + (f", {frames} frames" if frames else ""), flush=True)

    index = {
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "pack": Path(args.pack).name,
        "cases": sorted(recorded),
        "problems": problems,
    }
    index_path = out / "index.json"
    if args.only and index_path.exists():
        # Keep the other cases' entries; the re-recorded ones replace theirs.
        previous = json.loads(index_path.read_text())
        kept = [p for p in previous.get("problems", []) if p.split(":", 1)[0] not in recorded]
        index["cases"] = sorted(set(previous.get("cases", [])) | set(recorded))
        index["problems"] = kept + problems
        index["rerecorded"] = sorted(set(previous.get("rerecorded", [])) | set(recorded))
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    for problem in problems:
        print("PROBLEM", problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
