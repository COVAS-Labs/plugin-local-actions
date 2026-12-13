# COVAS:NEXT Plugin Action Router

Select **Action Router (Qwen3.5-0.8B)** in the main LLM settings. The provider ID is
`action-router` and it is available only in the `llm` slot.

The local Qwen3.5-0.8B V5 Typed-DSL router handles explicit local tool calls,
in-character spoken action responses, compressed-context RAG closed Q&A, and
in-character event reactions on CPU or Vulkan, with per-category toggles deciding
which tasks stay on the small local model and which pass through transparently to an
optional OpenAI-compatible **Fallback LLM**.

### Local model tasks

Each task category has its own toggle controlling whether the local Qwen3.5-0.8B model
handles it. The four trained LoRA adapters share the single pinned Qwen3.5-0.8B base
model in memory via `llama_set_adapters_lora`:

| Category | Setting | Default | Behavior when enabled locally |
| --- | --- | --- | --- |
| Simple tool calls | `local_simple_tool_calls` | `true` (recommended) | Runs the V5 Typed-DSL routing adapter on tools without free-form string arguments (including integers and other high-cardinality non-string values when confident). |
| Complex tool calls | `local_complex_tool_calls` | `false` (not recommended) | Allows tools with free-form string arguments (text messages, route plotting, web search, memory retrieval) and falls back to the unadapted base model with a compressed tool prompt when V5 abstains or hints. |
| Action responses | `local_action_responses` | `true` (recommended) | Uses the trained spoken-response adapter (`response-adapter.gguf`) for matched local tool completions (and compressed unadapted generation if no fallback LLM is configured for multi-tool/unmatched results). Follow-ups to fallback-initiated tool calls always route back to the fallback LLM when configured. |
| Closed Q&A | `local_closed_qa` | `false` (recommended with Q&A adapter) | Uses hybrid Granite 97M section retrieval (`context_rag.py`) and the trained Q&A adapter (`qa-adapter.gguf`) to answer factual status/context questions locally when context is sufficient, escalating uncertain or unanswerable questions to the fallback LLM. |
| Chat responses | `local_chat_responses` | `false` (not recommended) | Answers open Q&A and non-action conversation with a compressed prompt on the base model without any adapter. |
| Event reactions | `local_event_reactions` | `false` (recommended with event adapter) | Reacts to pending `[IMPORTANT ...]` in-game, external, and quest events (no fresh user utterance) using the trained event-reactions adapter (`event-adapter.gguf`, falling back to the base model if absent). |
| Memory creation | `local_memory_creation` | `false` (not recommended) | Identified by the `"long-term memory storage"` substring in the system prompt; summarizes events for the ship logbook with a compressed prompt on the base model without any adapter. |

When a category is disabled locally:

- If a **Fallback LLM** is enabled and configured, the request passes through
  transparently to COVAS:NEXT's `OpenAILLMModel` with the original `messages`, `tools`,
  and `tool_choice`. When falling back on a tool call, if the router is certain the
  request is a tool call it sets `tool_choice="required"`, or
  `tool_choice={"type": "function", "function": {"name": ...}}` when the exact tool is
  also known with confidence.
- If no fallback LLM is configured, the call errors with
  `Request dismissed, fallback LLM not configured`.

### Fallback LLM (OpenAI-compatible)

Enable **Enable fallback LLM** to delegate disabled categories (and multi-step follow-ups
to fallback-initiated tool calls) transparently to any OpenAI-compatible endpoint via
COVAS:NEXT's `OpenAILLMModel` (including tool schema normalization, retries, usage stats,
and `LLMError` reporting).

| Setting | Default | Description |
| --- | --- | --- |
| Enable fallback LLM (`fallback_llm_enabled`) | `false` | Turns on transparent fallback to the configured endpoint. |
| Base URL (`fallback_llm_base_url`) | `https://api.openai.com/v1` | OpenAI-compatible API root (e.g. `https://api.openai.com/v1`, `https://openrouter.ai/api/v1`, or `http://localhost:1234/v1`). |
| API key (`fallback_llm_api_key`) | Empty | Masked in the UI. Leave empty for local endpoints without authentication. |
| Model name (`fallback_llm_model`) | Empty | Exact model ID served by the endpoint; required when enabled. |
| Temperature (`fallback_llm_temperature`) | `1.0` | Sampling temperature (`0.0`–`2.0`). |
| Reasoning effort (`fallback_llm_reasoning_effort`) | `default` | `default` omits the parameter; otherwise sent as `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`). |

Restart an active conversation after changing provider settings.

## Defaults

| Setting | Default |
| --- | --- |
| Context size (`n_ctx`) | `4096` |
| GPU layers (`n_gpu_layers`) | `-1` (all) |
| Device (`device`) | `auto` |
| Tool shortlist size (`shortlist_limit`) | `10` (`0` keeps all offered tools) |
| Confidence threshold (`min_confidence`) | `0.82` (`0.0`–`1.0`, minimum combined probability for the first token, tool name, and closed argument values) |

The shipped V4 adapter uses offered tool schemas to compile compact calls.
The router supports enums, constants, booleans, nulls, integers, numbers,
strings, arrays, nested objects, and unions. It uses bare atoms for simple
closed values and JSON for objects and free text. For example,
`CALL setTimer label="tea" minutes=5.5`. Object keys are sorted and unique.
The parser checks schema constraints such as numeric bounds, patterns,
unique items, and exclusive `oneOf` matches before a call can execute.

Free-text leaves must appear verbatim in the request when `require_verbatim`
is enabled. Open fields, including numbers and structured values, default to
a minimum mean raw token log probability of −0.45 and a maximum of 64 tokens
per field. The closed confidence gate includes the first token, tool name
and finite fields. A plot requires a named destination or
`clear_nav_route=true`.

Add a tool name to `blocked_open_tools` in `model/freeze.json` and restart
COVAS:NEXT to restrict that tool to name-only hints. The default denylist
contains `textMessage` and `generate_overlay_ui`. Existing configurations
can still specify `open_string_tools`. When explicitly set, it limits tools
with free-text fields to those listed. The denylist takes precedence.
Unsupported schemas such as references and recursive definitions also
yield name-only hints, which the plugin handles with its fallback response.

Structured values default to four levels of nesting, 16 items per array
when no schema maximum is supplied, and 16 additional properties per
object. Open strings default to 160 characters and exclude control
characters and surrogates. Top-level schemas with declared properties
accept extra keys only with an explicit schema for those keys. Top-level
map schemas can opt in with `additionalProperties: true` or a value schema.
The generation grammar uses up to 10 integer digits and six fractional
digits for open numbers.

Lookup examples need at least 0.82 cosine similarity to influence the shortlist
or appear in the model prompt. Set `min_neighbor_sim` to `null` to disable the
similarity threshold.

## Vulkan on Windows and Linux

With a working Vulkan driver and the packaged native backend, **Auto** can use a
Vulkan GPU. Choose **CPU only** for CPU execution, **Vulkan auto** for automatic
Vulkan device selection, or a named device such as **Vulkan0** from the detected
list. With **Vulkan auto**, the **Vulkan visible devices** field sets
`GGML_VK_VISIBLE_DEVICES` before model loading. It accepts values such as `0`,
`1`, or `0,1`. If the Vulkan backend has already initialized in the host process,
set the environment variable before launching COVAS:NEXT so it also applies during
device discovery.

The default Qwen model is `model/model-q4_k_m.gguf` paired with
`model/router-adapter.gguf` for tool calls and 4-way triage, `model/response-adapter.gguf`
for spoken action feedback, `model/qa-adapter.gguf` for compressed-context RAG closed Q&A,
and `model/event-adapter.gguf` for in-character event reactions. If you stage
another Qwen router GGUF in `model/`, restart COVAS:NEXT to expose the
**Model file** picker. Retrieval uses Granite Embedding 97M Multilingual R2
Q8_0 (`model/granite-embedding-97m-q8_0.gguf`) on the CPU. Both models run
through the bundled llama.cpp bridge and require no extra Python packages.

## Lookup examples

`lookup.json` ships with curated voice examples and lets you
steer or override mistakes at runtime without retraining the model. The file contains
an `entries` array with one `utterance` and `decision` per example. Exact normalized
utterances are matched directly in production, and nearby phrasings are retrieved as
in-context examples.

```json
{
  "entries": [
    {
      "utterance": "Close the galaxy map",
      "decision": {
        "name": "galaxyMapOpenOrClose",
        "arguments": {"desired_state": "close"}
      }
    },
    {"utterance": "Look up current market prices online", "decision": "web_search_agent"},
    {"utterance": "Don't close the galaxy map", "decision": null}
  ]
}
```

Use a call object for complete calls, a tool-name string for a hint, and `null` for
a fallback. Match the tool name and JSON argument types to the current COVAS:NEXT
schema. To extend the lookup, add reviewed examples or copy the file and point
**Lookup JSON file** at the copy. Relative paths resolve from the plugin directory.
Restart COVAS:NEXT to load the updated file. Check edits on distinct commands and
near misses, including cases where the tool is unavailable.

## Local development and packaging

From `plugin-action-router/`, run `uv run --locked python scripts/stage_local_assets.py`
to verify and stage the locally cached Qwen base, routing adapter, response adapter, Q&A adapter, event adapter, and Granite GGUF files. Use
`--download-qwen` or `--download-embedder` with `huggingface_hub` installed to
fetch missing files. Use `--symlink` to link verified local assets during development.

Run `./pack.sh` on Linux or `./pack.ps1` in PowerShell on Windows to build the
native bridge, bundle the models, and create `dist/cn-plugin-action-router.zip`.
Use the package for the platform running COVAS:NEXT.

To export the already packed V4 pair under its release filenames, run:

```bash
uv run --locked python scripts/export_router_assets.py /path/to/output
```

The exporter verifies and copies the original Q4_K_M base used for training and
the matching fused-target F16 LoRA. The release workflow and local staging verify
all six SHA-256 digests in `model/freeze.json` before installing the Qwen base as
`model/model-q4_k_m.gguf`, the adapters as `model/router-adapter.gguf`,
`model/response-adapter.gguf`, `model/qa-adapter.gguf`, and `model/event-adapter.gguf`,
and the Granite embedder as `model/granite-embedding-97m-q8_0.gguf`.
