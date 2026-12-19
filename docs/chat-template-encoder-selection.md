# Chat-template encoder selection: which families render Jinja, and what that costs

Status: **decision needed**. Nothing here is implemented. This exists because PR #9
landed a byte-exact Jinja renderer and PR #10 landed the second fused LUT4 lane, and
the next obvious commit — routing a pack family through the Jinja path — would
silently remove a protection the port has today.

Throughout, "a chat marker" means the special-token form of a role delimiter or
tool delimiter: the `<|` … `|>` spelled tokens such as the im_start, im_end, think
and tool-call markers, as opposed to their plain-text spelling inside user content.

## The rule that picks the path today

Python decides with one test, `_state_has_own_jinja_chat_template`
(`mtplx/server/openai.py:3367`): a **non-empty `chat_template.jinja` at the pack
root**. If it is there, the pack is not allowed into the Qwen4 clean-room encoder.

Measured against the five installed packs on 2026-12-19:

| pack | root template | `tokenizer-compat/` template | path |
| --- | --- | --- | --- |
| Qwen4-35B-A3B Optimized-Speed (serving on 8003) | no | yes | clean-room |
| Qwen4-35B-A3B Optimized-Quality | no | yes | clean-room |
| Qwen3.8-27B Optimized-Speed | **yes** | — | Jinja |
| Qwen3.8-Flash-Next Optimized-Speed | **yes** | — | Jinja |
| arsis-dev ukisai-Swift-Qwen3.8-27b | **yes** | — | Jinja |

The Qwen4 packs do ship a template, but under `tokenizer-compat/`, which the root
test deliberately ignores. That is why `mtplx-server` hashes
`tokenizer-compat/chat_template.jinja` for its settings view while still selecting
the clean-room encoder: the compat file is a compatibility artifact, not a selection
signal. The three Qwen3.8 packs share one identical template (sha256
`c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`), so this is one
target rather than three.

## What the Jinja path costs

The clean-room encoder never lets untrusted text become a chat marker.
`ChatEncoder::encode_text` implements Python's `_encode_text_anti_injection`
(`mtplx/tokenizers/qwen4_encoder.py:768`), whose own docstring sets the bar:

> Encode untrusted text while guaranteeing zero control-token IDs appear.

It does so by encoding through a tokenizer copy with `added_tokens` emptied and
`post_processor` nulled (`_plain_fast_backend`), then splitting any plain-text
marker across a character boundary so that even a mock tokenizer cannot collapse it
back into its id.

The Jinja path cannot do this, and the reason is structural rather than fixable:
`apply_chat_template` flattens every message into one string and tokenizes that
string once (`mtplx/chat_encoding.py:330`). By the time tokenization runs, the
boundary between template scaffolding and user text has been erased.

Measured on the installed Qwen3.8-27B pack tokenizer, from a user message that
spells the markers in plain text:

```
id(im_start) = 248045   id(im_end) = 248046
both are added tokens of this pack's vocabulary
rendered prompt kept 4 im_start and 3 im_end marker ids
```

A benign two-message conversation emits one im_start and one im_end per turn; the
counts above come from the message body. So on the Jinja path a caller can close the
turn they were given and open a synthetic `system` turn, and the model is served the
forged roles as genuine markers. That is what the Qwen4 path guarantees cannot
happen.

Note this is a property of the **tokenizer**, not of the template: the template
neither strips nor escapes those spellings, and HF's default `add_special_tokens`
setting does not affect it, since added tokens match their literal text anywhere in
the input.

## The options

### A. Take parity, inherit the weakness

Route the family through `ChatTemplate` and tokenize as HF does. Byte-exact with
Python, zero new code, and the port becomes exactly as exposed as the Python server
it replaces. This is the "faithful port" position.

### B. Refuse on detection, before rendering

Scan the untrusted strings — message contents, tool call arguments, tool
observations, and system text — for any of the pack's added-token literals, and
reject the request with a 400 when one appears.

Detection here is **complete, not heuristic**: an added token can only become an id
if its exact literal text is present, and BPE cannot assemble a marker literal from
characters that do not spell it. So a literal scan admits no false negatives, which
is what makes this option tractable.

- Benign prompts: untouched, so they stay byte-exact and every existing parity gate
  keeps passing unchanged.
- Hostile prompts: refused rather than accepted. This is a deliberate, documented
  divergence from Python on inputs that are attacks.
- Cost: one pass over the request's strings against a small set (the port already
  holds `control_ids` per pack), no second render, no second tokenization.

### C. Neutralize like the clean-room encoder does

Apply the Qwen4 splitting to user text before rendering. It keeps the request
serviceable instead of rejecting it, but it changes the prompt bytes for that
request, so a parity gate fed hostile input would report a numerics failure rather
than a refusal — and the resulting prompt is one Python would never have produced.
Strictly harder to reason about than B for the same protection.

### D. Harden on the Python side too, and let the port follow

Fix `apply_chat_template` usage in Python to keep per-segment boundaries, then port
whatever Python settles on. This keeps the two implementations equivalent by
construction, which is the project's whole premise, but it makes the Rust port wait
on a Python change that touches every served family.

## Recommendation

**B, as a precondition of ever enabling the Jinja path — not as a follow-up.**

Three reasons it is the right shape:

1. **It preserves the property the project actually gates on.** Parity is measured
   on benign corpora; B changes nothing for those, so no existing gate weakens. The
   only divergence from Python is on inputs a reasonable person would call attacks.
2. **The project already made this trade once.** `_encode_text_anti_injection` is
   Python's own choice to diverge from raw HF behavior for untrusted text, with a
   test asserting it (`tests/test_qwen4_day0_matrix.py:581`). B extends a decision
   MTPLX has already made rather than inventing a new policy.
3. **A refusal is auditable; a rewritten prompt is not.** B logs which marker was
   found in which message and returns an error. C silently ships a prompt that
   differs from what the client sent, which is the harder thing to debug at 3 a.m.

If the product position ends up being "never reject a request the Python server
would answer", then A is the honest choice — but it should be recorded as accepting
a known prompt-injection surface, and B should then be added as an operator opt-in
flag rather than the default.

## Where the decision belongs, and where it does not

This decision gates **serving Qwen3.8 from the port**. It does not gate PR #9 (the
renderer is inert until something calls it) and it does not gate PR #10 (a kernel
lane, off by default). Two other blockers stand in front of those families
regardless of how this lands:

- The Qwen3.8 model family is not implemented in `mtplx-models` / the engine, so
  there is currently nothing for the path to serve.
- Phase 7's Python retirement is gated on every served family passing parity, which
  needs both of the above plus the fused lanes' token gates.

So B is cheap to add and cannot be retrofitted cleanly after the fact: once a family
is serving traffic through the flat render, every request it has already answered
carries the exposure.

## Reproducing the measurement

```bash
PACK=~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed
V="/Users/pittengermdp/Library/Application Support/MTPLX/runtime-venv/bin/python"
# renders the pack template through the transformers jinja2 environment,
# tokenizes with the pack tokenizer.json, counts marker ids surviving from
# a hostile user message. See rust/tools/parity/chat_template_golden.py for the
# environment construction it must match.
```

The parity goldens this document relies on are generated by
`rust/tools/parity/chat_template_golden.py` and asserted by
`rust/crates/mtplx-pack/tests/chat_template.rs` (58 byte-exact renders, 16 matching
refusals). Re-run the script rather than editing `golden.json` by hand.
