# COVAS:NEXT Plugin Action Router

Select **Action Router (Qwen3.5-0.8B)** in the main LLM settings. The provider ID is
`action-router` and it is available only in the `llm` slot.

The local Qwen3.5-0.8B V4 Typed-DSL router takes the latest user utterance and the tools
offered by COVAS:NEXT. A complete, accepted decision returns one tool call with typed
arguments. Everything else can either use the built-in local responses or pass through
transparently to an optional OpenAI-compatible **Fallback LLM** (off by default).

### Fallback LLM (optional)

Enable **Enable fallback LLM** under **Fallback LLM (OpenAI-compatible)** to delegate
every turn the local router does not handle directly to a standard OpenAI-compatible LLM
via COVAS:NEXT's `OpenAILLMModel`:

- **Complex or uncertain actions (`hint` / call fallback):** passed through with the full
  `messages`, `tools`, and `tool_choice` so the fallback LLM can execute tool calls or
  answer conversationally.
- **Follow-ups to fallback tool calls & parallel/unmatched tool results:** automatically
  routed back to the fallback LLM so multi-step tool chains work transparently.
- **Conversation, game events, and memory summaries:** passed through unmodified,
  preserving COVAS:NEXT's prompt structure and prefix caching.
- **Local tool completions:** continue using the fast local spoken-response adapter (or
  custom **Tool completion response**) by default. Enable **Use fallback LLM for local
  tool responses** to send those to the fallback LLM as well.

| Setting | Default | Description |
| --- | --- | --- |
| Enable fallback LLM (`fallback_llm_enabled`) | `false` | Turns on transparent fallback to the configured endpoint. |
| Base URL (`fallback_llm_base_url`) | `https://api.openai.com/v1` | OpenAI-compatible API root (e.g. `https://api.openai.com/v1`, `https://openrouter.ai/api/v1`, or `http://localhost:1234/v1`). |
| API key (`fallback_llm_api_key`) | Empty | Masked in the UI. Leave empty for local endpoints without authentication. |
| Model name (`fallback_llm_model`) | Empty | Exact model ID served by the endpoint; required when enabled. |
| Temperature (`fallback_llm_temperature`) | `1.0` | Sampling temperature (`0.0`–`2.0`). |
| Reasoning effort (`fallback_llm_reasoning_effort`) | `default` | `default` omits the parameter; otherwise sent as `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`). |
| Use fallback LLM for local tool responses (`fallback_llm_tool_results`) | `false` | Off keeps local router tool completions on the local response adapter. |

Fallback requests reuse COVAS:NEXT's `OpenAILLMModel` directly (including tool schema
normalization, retries, usage stats, and `LLMError` reporting). Restart an active
conversation after changing provider settings.

### Responses (offline / local)

The provider's **Responses** settings apply when the fallback LLM is off (and **Tool
completion response** also applies to local router actions while **Use fallback LLM for
local tool responses** is off). Leaving **Tool completion response** empty lets Qwen
generate a spoken reply using the active character prompt, the executed call and its
result, and the latest request when present. This also covers actions triggered directly
from the UI. Qwen uses the same loaded base for both passes and switches to the response
adapter while writing the reply. Generated feedback is enabled by default on new
configurations. If an upgrade retains a saved reply such as `done`, clear **Tool
completion response** to try generation. Enter text to use a fixed reply. Leaving the
other fields empty gives an empty response.

| Setting | Default | When used |
| --- | --- | --- |
| Call fallback response (`fallback_response`) | `I'm afraid I don't know how to do that.` | The router detected a tool call or possible call that requires LLM fallback (e.g., name-only hint, low confidence, or blocked/open arguments). |
| Non-call response (`non_call_response`) | `I'm afraid I don't know how to answer that.` | The router is confident the request is not a tool call, tool use is disabled (`tool_choice="none"`), or there is no fresh user utterance. |
| Tool completion response (`tool_result_response`) | Empty (generate) | After a tool result. Empty generates an in-character reply for a matched call and result, even if the follow-up offers no tools. |
| No-tools response (`no_tools_response`) | `...` | The request has no tools, including memory summarization requests without tools. |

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
`model/router-adapter.gguf` for tool calls and `model/response-adapter.gguf` for spoken feedback. If you stage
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
to verify and stage the locally cached Qwen, routing adapter, response adapter, and Granite GGUF files. Use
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
all four SHA-256 digests in `model/freeze.json` before installing the Qwen base as
`model/model-q4_k_m.gguf`, the adapters as `model/router-adapter.gguf` and `model/response-adapter.gguf`, and the
Granite embedder as `model/granite-embedding-97m-q8_0.gguf`.
