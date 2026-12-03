# COVAS:NEXT Plugin Action Router

Select **Action Router (Qwen3.5-0.8B)** in the main LLM settings. The provider ID is
`action-router` and it is available only in the `llm` slot.

The local Qwen3.5-0.8B Typed-DSL router takes the latest user utterance and the tools
offered by COVAS:NEXT. A complete, accepted decision returns one tool call with typed
arguments. This version runs without a fallback LLM or prompt caching.

The provider's **Responses** settings let you customize these sentences. Leaving
**Tool completion response** empty lets Qwen generate a spoken reply using the active
character prompt, the latest request, the executed call, and its result. Qwen uses the
same loaded weights for both passes and disables the routing adapter while writing
the reply. Enter text to use a fixed reply. Leaving the other fields empty gives an
empty response.

| Setting | Default | When used |
| --- | --- | --- |
| Fallback response (`fallback_response`) | `im sorry dave i'm afraid i can't do that` | Tool use is disabled, there is no fresh utterance or pending tool result, or the router abstains or withholds a name-only hint. |
| Tool completion response (`tool_result_response`) | `done` | After a tool result. Empty generates an in-character reply for a matched call and result, even if the follow-up offers no tools. |
| No-tools response (`no_tools_response`) | `...` | The request has no tools, including memory summarization requests without tools. |

## Defaults

| Setting | Default |
| --- | --- |
| Context size (`n_ctx`) | `4096` |
| GPU layers (`n_gpu_layers`) | `-1` (all) |
| Device (`device`) | `auto` |
| Tool shortlist size (`shortlist_limit`) | `10` (`0` keeps all offered tools) |
| Confidence threshold (`min_confidence`) | `0.82` (`0.0`–`1.0`, minimum total semantic probability to execute a call) |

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
`model/router-adapter.gguf`. Use that pair for character feedback. If you stage
another Qwen router GGUF in `model/`, restart COVAS:NEXT to expose the
**Model file** picker. Retrieval uses Granite Embedding 97M Multilingual R2
Q8_0 (`model/granite-embedding-97m-q8_0.gguf`) on the CPU. Both models run
through the bundled llama.cpp bridge and require no extra Python packages.

## Lookup examples

`lookup.json` ships with a small curated starter set of voice examples and lets you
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
to verify and stage the locally cached Qwen, routing adapter, and Granite GGUF files. Use
`--download-embedder` with `huggingface_hub` installed to fetch the missing Granite GGUF or `--symlink` to link verified
local assets during development.

Run `./pack.sh` on Linux or `./pack.ps1` in PowerShell on Windows to build the
native bridge, bundle the models, and create `dist/cn-plugin-action-router.zip`.
Use the package for the platform running COVAS:NEXT.

To reproduce the Qwen pair from the saved training assets, use the converter and
quantizer from the pinned llama.cpp revision:

```bash
store="$PWD/../experiments/.local/qwen35-router"
uv run --offline --no-project --python "$store/train-env/bin/python" \
  scripts/export_router_assets.py "$store/llama-source" "$store/llama-b12823/llama-quantize" \
  "$store/train-source" "$store/top2-dsl-v2/fit/adapter" "$store/top2-dsl-v2/dynamic-lora"
```

GitHub release builds download `base-split-q4_k_m.gguf` and `router-adapter.gguf`
from the configured `QWEN_ROUTER_HF_REPO` and check both hashes against `model/freeze.json`.
