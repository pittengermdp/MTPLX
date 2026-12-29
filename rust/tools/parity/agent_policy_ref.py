#!/usr/bin/env python3
"""Record the live default-on agent request policy for the Rust port.

The Python server resolves a request policy before the chat prompt is encoded:
transcript canonicalization (simple-chitchat history dropping, aborted
assistant-turn removal, OpenCode tool-call preamble stripping and the
consecutive-user retry-pollution canonicalization), the trailing no-tools /
post-tool answer contracts, and deferred-tool filtering of the prompt's tool
section.  The live launch leaves ``MTPLX_AGENT_REWRITES`` unset, so the legacy
compaction and steering rewrites stay off.

This helper drives the overlay's own pure policy helpers and the Qwen4 prompt
encoder without loading model weights.  It records, for each request shape:

* the request fields the Rust policy sees,
* the messages after canonicalization and contract injection,
* the prompt's tool list,
* the exact prompt ids ``encode_qwen4_chat`` produces, and
* tables for the small classifiers (chitchat, read-only inspection, repeated
  user text, tool-choice disabling, OpenCode client detection, aborted-turn
  detection) so the Rust matchers can be checked independently of a pack.

Run with the live overlay package and the runtime that serves production:

    PYTHONPATH="$HOME/.mtplx/overlay-hol/pkg" \\
      "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \\
      rust/tools/parity/agent_policy_ref.py \\
      --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \\
      --out rust/tools/parity/agent-policy-ref.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable


READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File to read."}},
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
            },
            "required": ["path", "oldString", "newString"],
        },
    },
}
FETCH = {
    "type": "function",
    "function": {
        "name": "fetch",
        "description": "Fetch a URL.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
}

# The live launch has none of these set.  The generator clears them so a
# developer shell with an experimental rewrite enabled cannot leak into the
# recorded default posture.
AGENT_ENV_PREFIXES = (
    "MTPLX_AGENT_REWRITES",
    "MTPLX_TOOL_RESULT_COMPACT",
    "MTPLX_ACTIVE_READ",
    "MTPLX_ACTIVE_TOOL_RESULT",
    "MTPLX_READ_ONLY",
    "MTPLX_PI_CONVERGENCE",
)


@contextlib.contextmanager
def live_posture(mode: str):
    saved = dict(os.environ)
    try:
        for name in list(os.environ):
            if any(name.startswith(prefix) for prefix in AGENT_ENV_PREFIXES):
                os.environ.pop(name, None)
        if mode == "off":
            os.environ["MTPLX_AGENT_REWRITES"] = "off"
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
    }


def cases() -> list[dict[str, Any]]:
    read_call = tool_call("call_1", "read_file", {"path": "/tmp/a.txt"})
    edit_call = tool_call("call_2", "edit_file", {
        "path": "/tmp/a.txt",
        "oldString": "teh",
        "newString": "the",
    })
    return [
        {
            "name": "plain-chat-unchanged",
            "messages": [
                {"role": "system", "content": "You are a careful coding assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "no-tools-direct-reply",
            "messages": [
                {"role": "system", "content": "You are a careful coding assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "none",
        },
        {
            "name": "no-tools-direct-reply-object-none",
            "messages": [
                {"role": "user", "content": "Give me a short welcome message for the README."},
            ],
            "tools": [READ_FILE],
            "tool_choice": {"type": "none"},
        },
        {
            "name": "no-tools-direct-reply-mode-whitespace",
            "messages": [
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [READ_FILE],
            "tool_choice": " NoNe ",
        },
        {
            "name": "post-tool-answer",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "none",
        },
        {
            "name": "post-tool-answer-readonly",
            "messages": [
                {
                    "role": "user",
                    "content": "Review the code in /tmp/a.txt and list any problems.",
                },
                {"role": "assistant", "content": "Let me inspect.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "readonly-disabled-aborted-dropped",
            "messages": [
                {
                    "role": "user",
                    "content": "Review the code in /tmp/a.txt and summarize it.",
                },
                {
                    "role": "assistant",
                    "content": "I will review it now.",
                    "status": "aborted",
                },
                {"role": "assistant", "content": "Let me inspect.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "aborted-assistant-dropped",
            "messages": [
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
                {
                    "role": "assistant",
                    "content": "I will fix it now.",
                    "status": "aborted",
                },
                {"role": "assistant", "content": "Let me open the file.", "tool_calls": [edit_call]},
                {"role": "tool", "tool_call_id": "call_2", "content": "ok\n"},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "aborted-assistant-finish-reason-error-dropped",
            "messages": [
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
                {
                    "role": "assistant",
                    "content": "I was interrupted.",
                    "finish_reason": "error",
                },
                {"role": "assistant", "content": "Let me open the file.", "tool_calls": [edit_call]},
                {"role": "tool", "tool_call_id": "call_2", "content": "ok\n"},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "aborted-assistant-kept-with-tool-calls",
            "messages": [
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
                {
                    "role": "assistant",
                    "content": "I will start.",
                    "status": "aborted",
                    "tool_calls": [read_call],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "aborted-assistant-not-dropped-tools-disabled",
            "messages": [
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
                {
                    "role": "assistant",
                    "content": "I will fix it now.",
                    "status": "aborted",
                },
                {"role": "user", "content": "Please continue with the fix."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "chitchat-history-dropped",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {"role": "user", "content": "Hi, how are you?"},
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "chitchat-content-parts-history-dropped",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hi, "},
                        {"type": "text", "text": "how are you?"},
                    ],
                },
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "chitchat-history-drops-late-system-message",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {"role": "user", "content": "hello"},
                {"role": "system", "content": "Late system note."},
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "chitchat-tools-disabled-no-contract",
            "messages": [
                {"role": "user", "content": "Read /tmp/a.txt"},
                {"role": "assistant", "content": "alpha\nbeta\n"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "chitchat-tools-auto-history-preserved",
            "messages": [
                {"role": "user", "content": "Read /tmp/a.txt"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "thanks-is-not-chitchat-history-kept",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {"role": "user", "content": "thanks"},
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "plain-chat-consecutive-users-not-merged",
            "messages": [
                {"role": "user", "content": "Find the config file in the repo"},
                {"role": "user", "content": "and summarize what it sets"},
            ],
            "tools": [],
            "tool_choice": None,
        },
        {
            "name": "opencode-preamble-stripped",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
            "headers": {"user-agent": "opencode/0.5.0"},
        },
        {
            "name": "opencode-preamble-content-parts-stripped",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Let me check."}],
                    "tool_calls": [read_call],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
            "headers": {"user-agent": "opencode/0.5.0"},
        },
        {
            "name": "non-opencode-preamble-kept",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
            "headers": {"user-agent": "OpenAI-Python/1.0"},
        },
        {
            "name": "opencode-disabled-readonly",
            "messages": [
                {"role": "user", "content": "Review the code in /tmp/a.txt."},
                {"role": "assistant", "content": "Let me inspect.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
            "headers": {"x-mtplx-client": "OpenCode"},
        },
        {
            "name": "user-retry-consecutive-merged",
            "messages": [
                {"role": "user", "content": "Find the config file in the repo"},
                {"role": "user", "content": "and summarize what it sets"},
                {"role": "assistant", "content": "Let me look.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "user-retry-tandem-chitchat-collapsed",
            "messages": [
                {"role": "user", "content": "Hi, how are you?Hi, how are you?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "user-retry-duplicate-chitchat-dropped",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "user-retry-noneq-merged",
            "messages": [
                {"role": "user", "content": "ok"},
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
        },
        {
            "name": "deferred-tool-filtered",
            "messages": [
                {"role": "user", "content": "Explain how HTTP caching works."},
            ],
            "tools": [READ_FILE, FETCH],
            "tool_choice": "none",
            "deferred": ["fetch"],
        },
        {
            "name": "forced-tool-choice-no-contract",
            "messages": [
                {"role": "user", "content": "Inspect /tmp/a.txt before answering."},
            ],
            "tools": [READ_FILE],
            "tool_choice": {"type": "function", "function": {"name": "read_file"}},
        },
        {
            "name": "post-tool-contract-not-when-tool-results-are-in-an-earlier-turn",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
                {"role": "user", "content": "Now explain that result in one sentence."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "role-casing-user-message",
            "messages": [{"role": "User", "content": "hi"}],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "sentinel-already-present",
            "messages": [
                {
                    "role": "user",
                    "content": "MTPLX direct reply turn: this is a prior client echo.",
                },
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "sentinel-in-system-suppresses-no-tool",
            "messages": [
                {
                    "role": "system",
                    "content": "MTPLX direct reply turn: prior echo in the system message.",
                },
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
        },
        {
            "name": "count-tokens-chitchat-history",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {"role": "user", "content": "Hi, how are you?"},
            ],
            "tools": [],
            "tool_choice": None,
            "chat": False,
        },
        {
            "name": "count-tokens-tools-disabled-no-contract",
            "messages": [
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
            "chat": False,
        },
        {
            "name": "count-tokens-opencode-preamble-not-stripped",
            "messages": [
                {"role": "user", "content": "What is in /tmp/a.txt?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
            "headers": {"user-agent": "opencode/0.5.0"},
            "chat": False,
        },
        {
            "name": "count-tokens-tools-active-user-retry",
            "messages": [
                {"role": "user", "content": "Find the config file in the repo"},
                {"role": "user", "content": "and summarize what it sets"},
                {"role": "assistant", "content": "Let me look.", "tool_calls": [read_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "alpha\nbeta\n"},
            ],
            "tools": [READ_FILE],
            "tool_choice": "auto",
            "chat": False,
        },
        {
            "name": "mode-off-suppresses-contract",
            "messages": [
                {"role": "user", "content": "Explain how Rust ownership works."},
            ],
            "tools": [READ_FILE],
            "tool_choice": "none",
            "mode": "off",
        },
        {
            "name": "mode-off-chitchat-still-dropped",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain how Rust ownership works."},
                {"role": "assistant", "content": "Rust ownership ties each value to one owner."},
                {"role": "user", "content": "Hi, how are you?"},
            ],
            "tools": [],
            "tool_choice": None,
            "mode": "off",
        },
        {
            "name": "mode-off-tools-active-aborted-dropped",
            "messages": [
                {"role": "user", "content": "Fix the typo in /tmp/a.txt."},
                {
                    "role": "assistant",
                    "content": "I will fix it now.",
                    "status": "aborted",
                },
                {"role": "assistant", "content": "Let me open the file.", "tool_calls": [edit_call]},
                {"role": "tool", "tool_call_id": "call_2", "content": "ok\n"},
            ],
            "tools": [READ_FILE, EDIT_FILE],
            "tool_choice": "auto",
            "mode": "off",
        },
        {
            "name": "empty-tools-tool-choice-none",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [],
            "tool_choice": "none",
        },
    ]


def chitchat_cases() -> list[str]:
    return [
        "hi",
        "Hi!",
        "hello",
        "Hello there",
        "hey there",
        "hi, how are you?",
        "hi, how are you?!",
        "hi, how are u doing",
        "hi, thanks",
        "hi there how are you",
        "hello there how are you",
        "hey there how are you doing",
        "how are you",
        "how are you doing",
        "how are you doing today",
        "how r u today",
        "how u",
        "how's it going",
        "hows it going",
        "what's up",
        "whats up",
        "sup?",
        "yo",
        "hi hi",
        "hi hi hi hi hi hi",
        "hi hi hi hi hi hi hi",
        "hithere",
        "hihowareyou",
        "hello hello hello",
        "  hi  ",
        "",
        "thanks",
        "thank you",
        "hi, read this",
        "hey, fix the build",
        "what's the weather",
        "how are you doing today?",
        "hi there how are you doing today",
        "hi, please check the code",
        "hi, how are you doing?",
        "hey how you",
        "howdy there",
        "hi, there, how are you",
        "hi,, there",
        "hi, thank you",
        "hello how are you today",
        "hello how are you",
        "hello there!",
        "hi there?",
        "sup there",
        "yo how are you",
        "hi how r u",
        "hi how r u doing",
        "hi how u",
        "hi how you today",
        "hi codex",
        "hi mtplx please",
        "how r u",
        "how are u",
        "how r you",
        "how you doing",
        "whats up",
        "what's up?",
        "how's it going today",
        "how is it going",
        "hi, this is a much longer sentence that is definitely not a greeting at all",
        "a" * 81,
    ]


def inspection_cases() -> list[str]:
    return [
        "Review the code in /tmp/a.txt",
        "review the code",
        "fix the bug and review it",
        "do not edit anything, just review",
        "don't edit, review only",
        "no edits, inspect the project",
        "no edit",
        "without editing, summarize",
        "read-only summary",
        "read-only",
        "Summarize the repository",
        "identify the issue",
        "identify issue",
        "identify the bugs",
        "diagnose the failure",
        "diagnosis of the failure",
        "look through the files",
        "strengths and weaknesses",
        "weakness",
        "weaknesses",
        "weaknesse",
        "strength",
        "strengths",
        "improvements plan",
        "reviewing the code",
        "improvement plan",
        "improvement  plan",
        "what changes should I make",
        "which upgrade do you think I should do",
        "what upgrade do you think i should do?",
        "recommend an improvement to the API",
        "suggest upgrades for performance",
        "recommend something useful; upgrade the API later",
        "run the tests",
        "open the file",
        "audit",
        "evaluation",
        "evaluate",
        "assess quality",
        "inspect",
        "create a plan",
        "write a review",
        "review and fix",
        "review without editing",
        "no edits review",
        "read only",
        "diagnose",
        "how to fix the build",
        "look at the file",
        "What does /tmp/a.txt contain?",
        "Please read the README",
        "assess and then patch the bug",
        "what improvement would you make",
        "which changes should we make",
        "suggest a fix",
        "diagnose the issue and fix it",
    ]


def collapse_cases() -> list[str]:
    return [
        "abcdefg        hijklmn",
        "hi how are you? hi how are you?",
        "Hi, how are you?Hi, how are you?",
        "hello world hello world hello world",
        "please fix the build please fix the build",
        "hihi",
        "hi hi",
        "hi hi hi",
        "hi hi hi hi hi hi",
        "hi hi hi hi hi hi hi",
        "thanks thanks",
        "ok ok",
        "ok",
        "a b c d e f g h a b c d e f g h",
        "abcdefghijklmnopabcdefghijklmnop",
        "abcdefghijklmnopqrstuvwxyz",
        "  hello hello  ",
        "what is up what is up",
        "howsitgoinghowsitgoing",
        "hihowareyouhihowareyou",
        "hello there hello there",
        "hellohellohellohellohellohellohello",
        "",
        "   ",
    ]


def aborted_cases() -> list[dict[str, Any]]:
    calls = [tool_call("call_1", "read_file", {"path": "/tmp/a.txt"})]
    return [
        {"role": "assistant", "content": "x", "status": "aborted"},
        {"role": "assistant", "content": "x", "status": "ABORTED"},
        {"role": "assistant", "content": "x", "finish_reason": "cancelled"},
        {"role": "assistant", "content": "x", "error": "MessageAbortedError: stopped"},
        {"role": "assistant", "content": "x", "stop_reason": "error"},
        {"role": "assistant", "content": "x", "status": "AbortError"},
        {"role": "assistant", "content": "x", "status": "completed"},
        {"role": "assistant", "content": "x", "status": True},
        {"role": "assistant", "content": "x", "status": "Cancel"},
        {"role": "assistant", "content": "x", "tool_calls": calls, "status": "aborted"},
        {"role": "assistant", "content": "x", "tool_calls": [], "status": "aborted"},
        {"role": "user", "content": "x", "status": "aborted"},
        {"role": "Assistant", "content": "x", "status": "aborted"},
        {"role": "assistant", "content": "x", "metadata": {"status": "aborted"}},
    ]


def tool_choice_cases() -> list[Any]:
    return [
        None,
        "none",
        "None",
        " none ",
        "auto",
        "required",
        {"type": "none"},
        {"type": "None "},
        {"mode": "none"},
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "", "mode": "none"},
        {"type": 1, "mode": "none"},
        {"type": "required"},
        {"mode": "auto"},
        0,
        [],
    ]


def opencode_cases() -> list[dict[str, Any]]:
    return [
        {"headers": {}, "metadata": {}},
        {"headers": {"user-agent": "OpenCode/1.2.3"}, "metadata": {}},
        {"headers": {"x-mtplx-client": "opencode"}, "metadata": {}},
        {"headers": {"x-client-name": "OpenCode"}, "metadata": {}},
        {"headers": {}, "metadata": {"client": "opencode"}},
        {"headers": {}, "metadata": {"client_label": "my opencode"}},
        {"headers": {"user-agent": "opencode/1"}, "metadata": {"client": "pi"}},
        {"headers": {"user-agent": "claude-cli/2"}, "metadata": {}},
        {"headers": {"x-openwebui-chat-id": "1"}, "metadata": {}},
        {"headers": {"x-mtplx-client": "  OpenCode  "}, "metadata": {}},
        {"headers": {"user-agent": "opencode-desktop/1"}, "metadata": {}},
    ]


def project_messages(messages: Iterable[Any]) -> list[dict[str, Any]]:
    """The prompt-relevant fields of each ChatMessage after the policy."""

    out: list[dict[str, Any]] = []
    for message in messages:
        data = message.model_dump()
        item: dict[str, Any] = {
            "role": str(data.get("role") or ""),
            "content": data.get("content"),
        }
        for key in (
            "name",
            "tool_call_id",
            "tool_calls",
            "reasoning_content",
            "reasoning",
        ):
            if data.get(key) is not None:
                item[key] = data[key]
        out.append(item)
    return out


def apply_policy(server: Any, policy_mod: Any, case: dict[str, Any]) -> dict[str, Any]:
    messages = [server.ChatMessage(**message) for message in case["messages"]]
    headers = case.get("headers") or {}
    metadata = case.get("metadata") or {}
    chat = case.get("chat", True)
    requested = server._normalize_tool_specs(case.get("tools") or [])
    tool_choice = case.get("tool_choice")
    deferred = frozenset(case.get("deferred") or [])
    opencode = server._is_opencode_client(headers=headers, metadata=metadata)

    if chat:
        tool_specs = server._filter_tool_specs_for_request(
            requested,
            messages,
            tool_choice=tool_choice,
            client_manages_tools=opencode,
        )
        tools_active = server._tools_active_for_request(tool_specs, tool_choice)
    else:
        tool_specs = requested
        tools_active = server._tools_active_for_request(requested, tool_choice)

    raw_tool_result_history_present = any(
        str(message.role).lower() == "tool" for message in messages
    )
    agent_transcript_tools_active = bool(
        tools_active
        or (
            chat
            and requested
            and raw_tool_result_history_present
            and server._is_read_only_inspection_request(server._last_user_text(messages))
        )
    )
    read_only_force_answer_contract_active = bool(
        chat and server._request_should_force_answer_for_read_only_inspection(messages)
    )
    prompt_tool_specs = (
        policy_mod._without_deferred_tools(tool_specs, deferred)
        if (tools_active or server._tool_choice_disables_tools(tool_choice))
        else None
    )
    no_tools_contract_applies = bool(
        chat
        and not read_only_force_answer_contract_active
        and server._should_add_no_tool_contract(
            requested_tools=requested,
            tools_active=tools_active,
            messages=messages,
        )
    )
    post_tool_answer_contract_active = bool(
        no_tools_contract_applies and server._turn_tail_contains_tool_results(messages)
    )
    no_tools_contract_active = bool(
        no_tools_contract_applies and not post_tool_answer_contract_active
    )
    messages_for_generation, _stats = server._canonicalize_agent_transcript(
        messages,
        tools_active=agent_transcript_tools_active,
        replace_simple_chitchat_system_prompt=False,
        initial_client_system_prompt=None,
        strip_tool_call_preamble_text=opencode if chat else False,
    )
    if chat:
        if read_only_force_answer_contract_active:
            messages_for_generation = server._with_mtplx_read_only_force_answer_contract(
                messages_for_generation
            )
        elif post_tool_answer_contract_active:
            messages_for_generation = server._with_mtplx_post_tool_answer_contract(
                messages_for_generation
            )
        elif no_tools_contract_active:
            messages_for_generation = server._with_mtplx_no_tool_contract(
                messages_for_generation
            )
    return {
        "requested": requested,
        "opencode_client": bool(opencode),
        "tools_active": bool(tools_active),
        "agent_transcript_tools_active": agent_transcript_tools_active,
        "read_only_force_answer_contract_active": read_only_force_answer_contract_active,
        "prompt_tool_specs": prompt_tool_specs,
        "messages_for_generation": messages_for_generation,
        "no_tools_contract_active": no_tools_contract_active,
        "post_tool_answer_contract_active": post_tool_answer_contract_active,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--overlay",
        type=Path,
        default=Path.home() / ".mtplx/overlay-hol/pkg",
        help="package directory whose mtplx overlay the live server loads",
    )
    args = parser.parse_args()

    if args.overlay.is_dir():
        sys.path.insert(0, str(args.overlay))
    import mtplx.server.openai as server
    import mtplx.server.request_policy as policy_mod
    from mtplx.runtime import _load_tokenizer_resilient, load_config

    tokenizer = _load_tokenizer_resilient(args.pack, load_config(args.pack))
    date_line = server._current_date_line()
    no_tool_contract = server._mtplx_no_tool_contract_text()
    post_tool_contract = server._mtplx_post_tool_answer_contract_text()

    results: list[dict[str, Any]] = []
    with live_posture("default"):
        for case in cases():
            mode = case.get("mode", "default")
            with live_posture(mode):
                applied = apply_policy(server, policy_mod, case)
                if applied["read_only_force_answer_contract_active"]:
                    raise SystemExit(
                        f"{case['name']}: read-only force answer is legacy/opt-in "
                        "and must stay off in the recorded default posture"
                    )
                observability: dict[str, Any] = {}
                tools = applied["prompt_tool_specs"]
                ids = server._encode_messages_uncached(
                    tokenizer,
                    applied["messages_for_generation"],
                    enable_thinking=True,
                    reasoning_effort=None,
                    strip_assistant_reasoning_history=False,
                    tools=tools,
                    tool_choice=case.get("tool_choice"),
                    tool_prompt_mode="hybrid",
                    template_observability=observability,
                    qwen4_model_type="qwen4_moe",
                )
                if not observability.get("qwen4_encoder_active"):
                    raise SystemExit(f"{case['name']}: Qwen4 encoder did not run")
                record = {
                    "name": case["name"],
                    "chat": case.get("chat", True),
                    "mode": mode,
                    "messages": case["messages"],
                    "tools": applied["requested"],
                    "tool_choice": case.get("tool_choice"),
                    "headers": case.get("headers") or {},
                    "metadata": case.get("metadata"),
                    "deferred": case.get("deferred") or [],
                    "expected": {
                        "opencode_client": applied["opencode_client"],
                        "tools_active": applied["tools_active"],
                        "agent_transcript_tools_active": applied[
                            "agent_transcript_tools_active"
                        ],
                        "no_tools_contract_active": applied[
                            "no_tools_contract_active"
                        ],
                        "post_tool_answer_contract_active": applied[
                            "post_tool_answer_contract_active"
                        ],
                        "prompt_tools": applied["prompt_tool_specs"] or [],
                        "prompt_tool_section": applied["prompt_tool_specs"] is not None,
                        "messages": project_messages(
                            applied["messages_for_generation"]
                        ),
                        "prompt_ids": [int(token) for token in ids],
                        "prompt_tokens": len(ids),
                    },
                }
                results.append(record)
                print(
                    case["name"],
                    len(ids),
                    "tools_active=",
                    applied["tools_active"],
                    "agent=",
                    applied["agent_transcript_tools_active"],
                    "post=",
                    applied["post_tool_answer_contract_active"],
                    "no_tool=",
                    applied["no_tools_contract_active"],
                )

    tables = {
        "chitchat_cases": [
            {"text": text, "chitchat": bool(server._is_simple_chitchat_text(text))}
            for text in chitchat_cases()
        ],
        "inspection_cases": [
            {
                "text": text,
                "read_only_inspection": bool(
                    server._is_read_only_inspection_request(text)
                ),
            }
            for text in inspection_cases()
        ],
        "collapse_cases": [
            {
                "text": text,
                "collapsed": server._collapse_repeated_user_text(text),
            }
            for text in collapse_cases()
        ],
        "aborted_cases": [
            {
                "message": message,
                "aborted": bool(
                    server._message_declares_aborted_assistant_turn(
                        server.ChatMessage(**message)
                    )
                ),
            }
            for message in aborted_cases()
        ],
        "tool_choice_cases": [
            {"tool_choice": value, "disables": bool(server._tool_choice_disables_tools(value))}
            for value in tool_choice_cases()
        ],
        "opencode_cases": [
            {
                "headers": case["headers"],
                "metadata": case["metadata"],
                "opencode": bool(
                    server._is_opencode_client(
                        headers=case["headers"], metadata=case["metadata"]
                    )
                ),
            }
            for case in opencode_cases()
        ],
    }

    payload = {
        "generated_by": "agent_policy_ref.py",
        "python_source": server.__file__,
        "request_policy_source": policy_mod.__file__,
        "pack": str(args.pack),
        "tool_prompt_mode": "hybrid",
        "enable_thinking": True,
        "reasoning_effort": None,
        "date_line": date_line,
        "contracts": {
            "no_tool": no_tool_contract,
            "post_tool": post_tool_contract,
        },
        "tables": tables,
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
