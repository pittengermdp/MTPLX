#!/usr/bin/env python3
"""Record the prompt ids the served Qwen4 chat path gives tool requests.

The Python server's Qwen4 clean-room encoder returns before the shared
normalizer's ``tool_prompt_mode`` injection, so the tool requests recorded
here carry the native XML tool section and no soft-schema contract.  The Rust
port's ``ChatEncoder`` is checked against this file.

Run with the runtime that serves production:

    "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/parity/tool_prompts_ref.py \
        --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \
        --out rust/tools/parity/tool-prompts-ref.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File to read."},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
                "mode": {"type": "string", "enum": ["text", "binary", "auto"]},
            },
            "required": ["path"],
        },
    },
}
EDIT_FILE = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace one exact string in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "oldString": {"type": "string"},
                "newString": {"type": "string"},
                "replace_all": {"type": "boolean"},
                "checks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            "required": ["path", "oldString", "newString"],
        },
    },
}
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "timeout_ms": {"type": "integer"}},
            "required": ["command"],
        },
    },
}


def cases() -> list[dict]:
    return [
        {
            "name": "single-user-read",
            "messages": [{"role": "user", "content": "Read /tmp/a.txt"}],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "system-and-user-edit",
            "messages": [
                {"role": "system", "content": "You are a careful coding assistant."},
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "tool-result-continuation",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {
                    "role": "assistant",
                    "content": "Let me check.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "/tmp/a.txt"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE, BASH],
            "tool_choice": "auto",
        },
        {
            "name": "forced-tool-choice",
            "messages": [{"role": "user", "content": "Inspect /tmp/a.txt before answering."}],
            "tools": [READ_FILE],
            "tool_choice": {"type": "function", "function": {"name": "read_file"}},
        },
        {
            "name": "system-content-parts",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are terse. "},
                        {"type": "text", "text": "Use tools when needed."},
                    ],
                },
                {"role": "user", "content": [{"type": "text", "text": "List the root."}]},
            ],
            "tools": [BASH],
            "tool_choice": "auto",
        },
        {
            "name": "developer-role",
            "messages": [
                {"role": "developer", "content": "Follow the workspace instructions."},
                {"role": "user", "content": "Show the first line of /tmp/a.txt."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import mtplx.server.openai as server
    from mtplx.runtime import _load_tokenizer_resilient, load_config

    tokenizer = _load_tokenizer_resilient(args.pack, load_config(args.pack))
    results = []
    for case in cases():
        messages = [server.ChatMessage(**message) for message in case["messages"]]
        observability: dict = {}
        ids = server._encode_messages_uncached(
            tokenizer,
            messages,
            enable_thinking=True,
            reasoning_effort=None,
            tools=case["tools"],
            tool_choice=case["tool_choice"],
            tool_prompt_mode="hybrid",
            template_observability=observability,
            qwen4_model_type="qwen4_moe",
        )
        results.append(
            {
                **case,
                "prompt_ids": [int(token) for token in ids],
                "prompt_tokens": len(ids),
                "observability": {
                    key: observability.get(key)
                    for key in (
                        "qwen4_encoder_active",
                        "qwen4_model_type",
                        "qwen4_resolved_effort",
                        "backend_chat_encoding",
                        "tool_result_continuation_hint_injected",
                        "forced_tool_choice_sentinel_injected",
                    )
                },
            }
        )
        print(case["name"], len(ids), results[-1]["observability"])

    payload = {
        "generated_by": "tool_prompts_ref.py",
        "python_source": server.__file__,
        "pack": str(args.pack),
        "tool_prompt_mode": "hybrid",
        "enable_thinking": True,
        "reasoning_effort": None,
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
