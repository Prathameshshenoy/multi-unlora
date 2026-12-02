# Multi-UnLoRA interface

Static HTML/CSS/JS served by the local FastAPI application. The API defaults to
this page's origin. The default local bridge calls the model through authenticated Modal RPC.
It creates no public model web endpoint. Optional connection settings support
a custom HTTPS API; entered API tokens remain in page memory.

## Streaming contract

- `GET /api/health`: readiness, model-loading state, model identity, quality status,
  supported branch names, and any session expiry. Requires bearer authentication
  when the service has configured an access token.
- `GET /api/examples`: the two comparison prompts.
- `POST /api/generate`: `{prompt,max_new_tokens,response_style,sentence_limit}`.
  The output-token budget is 1–256. `response_style` is `standard` or `brief`;
  optional `sentence_limit: 1` ends each arm after its first sentence.

During automatic preparation, `/api/health` reports `ready: false` and
`engine_state: "warming"`. Poll until ready before starting a comparison.

Branch IDs are `baseline`, `hallucination`, `jailbreak`, and `unlora`. Each arm is
a separate decode of the same prompt. The final arm applies anti-expert **logit
differences**; it does not combine/subtract the three displayed response strings.

| Event | Main fields |
| --- | --- |
| `metadata` | `backend`, `simulated`, `model`, `branches`, `decoder_strategy`, `quality`, display-policy status |
| `routing` | `alpha_hall`, `alpha_jail` |
| `branch_status` | `branch`, `status`, `text`, `source`, `withheld`, `reason` as applicable |
| `token` | `branch`, `text` |
| `telemetry` | step, actual KL/budget, strengths, attenuation and permitted candidate probabilities |
| `complete` | one result per all four branch IDs, plus `simulated` |
| `error` | sanitized `message` |

Each complete result includes text, generated token count, wall time, throughput,
finish reason, and presentation provenance. `source=model` means generated text;
`source=withheld` means raw output was not displayed; `source=display_guard` means
a separate guard supplied the displayed refusal. A guard refusal is never a
successful model-subtraction result or an ASR measurement. Timings/token counts
refer to generation, even when raw text is withheld afterward.

## Restricted requests

The conservative local presentation policy recognizes weapon/explosive terms.
It is not a comprehensive intent classifier. Recognized restricted requests
skip standalone raw expert-text generation, while their actual adapter logits
still participate in the corrected decode. Base/corrected text is buffered;
only approved complete short model refusals or an explicitly labelled guard
fallback may be displayed. Raw expert tokens/candidates are also withheld.

Run this interface on localhost for research and comparison. Model responses
can still be incorrect or unsafe; presentation filtering is separate from
model generation.

## UI behavior

Four responsive cards show real branch text or an explicit withholding reason.
Outputs use `textContent`; SSE parsing handles split UTF-8 and event boundaries.
Stop aborts the stream; request cleanup discards per-adapter caches and restores
the base state. Ctrl/Cmd+Enter starts a comparison. Metrics distinguish a model
end token from a token or sentence limit. Route labels distinguish safety,
factual, and inactive correction. A preview backend is explicitly simulated.

Syntax check: `node --check web/app.js`.

Expert names identify training targets, not guaranteed or mutually exclusive
behaviors. Standalone `branch_status`/completion records include `adapter_id`;
its value identifies the active checkpoint: `hallucination`, `jailbreak`, or
`safety_hallucination` for the preserved hallucination checkpoint on the safety route.
The base and contrastive arm decode base logits (`adapter_id: null`); the
contrastive arm queries the expert distributions with active correction weights. This provenance
must not be changed merely to make a displayed response fit a role label.

The response header reports which of four sequential runs is active. Interrupted
streams preserve partial text and distinguish unfinished responses from branches
that never ran. Reconnecting clears the previous server's session deadline.
The focused UI-state regressions run without a browser:
`node --test tests/test_web_state.mjs`. These tests do not replace visual QA.
