#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#define ROUTER_API __declspec(dllexport)
#else
#define ROUTER_API __attribute__((visibility("default")))
#endif

struct Router {
    llama_model *model = nullptr;
    llama_context *context = nullptr;
    llama_adapter_lora *routing_adapter = nullptr;
    llama_adapter_lora *response_adapter = nullptr;
    llama_adapter_lora *qa_adapter = nullptr;
    llama_adapter_lora *event_adapter = nullptr;
    llama_batch batch = {};
    int n_ctx = 0;

    std::string grammar_text;
    llama_sampler *grammar = nullptr;
    llama_sampler *active = nullptr;
    std::vector<llama_token_data> candidates;
    std::vector<int> order;

    ~Router() {
        if (active) llama_sampler_free(active);
        if (grammar) llama_sampler_free(grammar);
        llama_batch_free(batch);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

struct Embedder {
    llama_model *model = nullptr;
    llama_context *context = nullptr;
    llama_batch batch = {};
    int n_ctx = 0;
    int n_embd = 0;
    bool encoder_only = false;
    std::vector<llama_token> tokens;

    ~Embedder() {
        llama_batch_free(batch);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

namespace {

std::atomic<bool> backend_verbose{false};
std::once_flag backend_once;

bool select_adapter(Router *router, llama_adapter_lora *adapter) {
    // Finish any queued decode before changing weights and clearing its state.
    llama_synchronize(router->context);
    float scale = 1.0f;
    if (llama_set_adapters_lora(router->context, adapter ? &adapter : nullptr,
                                adapter ? 1 : 0, adapter ? &scale : nullptr) != 0) {
        return false;
    }
    // Both attention and recurrent state depend on which weights produced them.
    llama_memory_clear(llama_get_memory(router->context), true);
    return true;
}

void copy_device_string(char *buffer, int capacity, const char *value) {
    if (buffer && capacity > 0) {
        std::snprintf(buffer, capacity, "%s", value ? value : "");
    }
}

ggml_backend_dev_t first_vulkan_device(bool gpu_only) {
    ggml_backend_dev_t fallback = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        const char *name = ggml_backend_dev_name(dev);
        if (!name || std::strncmp(name, "Vulkan", 6) != 0) continue;
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return dev;
        }
        if (!fallback) fallback = dev;
    }
    return gpu_only ? nullptr : fallback;
}

} // namespace

extern "C" {

ROUTER_API int router_init_backends(const char *backends, int verbose) {
    backend_verbose.store(verbose != 0, std::memory_order_relaxed);
    std::call_once(backend_once, [backends] {
        llama_log_set([](ggml_log_level level, const char *text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR ||
                (level >= GGML_LOG_LEVEL_INFO && backend_verbose.load(std::memory_order_relaxed))) {
                std::fputs(text, stderr);
            }
        }, nullptr);
        ggml_backend_load_all_from_path(backends && backends[0] ? backends : nullptr);
        llama_backend_init();
    });
    return 1;
}

ROUTER_API int router_device_count(void) {
    return static_cast<int>(ggml_backend_dev_count());
}

ROUTER_API int router_device_info(int index, char *name_buf, int name_cap,
                                  char *desc_buf, int desc_cap, int *dev_type) {
    if (index < 0 || static_cast<size_t>(index) >= ggml_backend_dev_count()) return 0;
    auto dev = ggml_backend_dev_get(static_cast<size_t>(index));
    copy_device_string(name_buf, name_cap, ggml_backend_dev_name(dev));
    copy_device_string(desc_buf, desc_cap, ggml_backend_dev_description(dev));
    if (dev_type) *dev_type = static_cast<int>(ggml_backend_dev_type(dev));
    return 1;
}

ROUTER_API Router *router_open(const char *path, const char *backends, int threads,
                               int n_gpu_layers, const char *device_name, int n_ctx, int verbose) {
    router_init_backends(backends, verbose);
    n_ctx = n_ctx > 0 ? n_ctx : 4096;
    threads = threads > 0 ? threads : 4;
    const std::string device = device_name && device_name[0] ? device_name : "auto";

    auto router = std::make_unique<Router>();
    router->n_ctx = n_ctx;
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (device != "cpu" && n_gpu_layers != 0) {
        if (device == "auto" || device == "vulkan") {
            devices[0] = first_vulkan_device(device == "auto");
            if (!devices[0] && device == "vulkan") {
                devices[0] = ggml_backend_dev_by_name("Vulkan0");
            }
        } else {
            devices[0] = ggml_backend_dev_by_name(device.c_str());
        }
        if (!devices[0] && device != "auto") {
            std::fprintf(stderr, "Action Router: device '%s' was not found.\n", device.c_str());
            return nullptr;
        }
    }
    // A non-null empty list prevents llama.cpp from selecting devices itself.
    model_params.devices = devices;
    model_params.n_gpu_layers = devices[0] ? (n_gpu_layers < 0 ? 999 : n_gpu_layers) : 0;
    router->model = llama_model_load_from_file(path, model_params);
    if (!router->model || llama_model_n_embd_out(router->model) != 1024) return nullptr;
    auto params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = n_ctx;
    params.n_ubatch = std::min(512, n_ctx);
    params.n_outputs_max = 1;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    router->context = llama_init_from_model(router->model, params);
    if (!router->context) return nullptr;
    // Qwen3.5 exposes the final normalized hidden row as h_nextn. Mask it
    // with the same last-token output flag as logits, and keep the graph mode
    // fixed across prefill and generation.
    llama_set_embeddings_nextn(router->context, true, true);
    router->batch = llama_batch_init(n_ctx, 0, 1);
    return router.release();
}

ROUTER_API void router_close(Router *router) { delete router; }

ROUTER_API bool router_use_adapter(Router *router, bool enabled) {
    if (enabled && !router->routing_adapter) return false;
    return select_adapter(router, enabled ? router->routing_adapter : nullptr);
}

ROUTER_API bool router_load_adapter(Router *router, const char *path) {
    if (router->routing_adapter) return false;
    // The model owns the adapters and frees them after the context is destroyed.
    router->routing_adapter = llama_adapter_lora_init(router->model, path);
    return router_use_adapter(router, true);
}

ROUTER_API bool router_load_response_adapter(Router *router, const char *path) {
    if (router->response_adapter) return false;
    router->response_adapter = llama_adapter_lora_init(router->model, path);
    return router->response_adapter != nullptr;
}

ROUTER_API bool router_use_response_adapter(Router *router) {
    return router->response_adapter && select_adapter(router, router->response_adapter);
}

ROUTER_API bool router_load_qa_adapter(Router *router, const char *path) {
    if (router->qa_adapter) return false;
    router->qa_adapter = llama_adapter_lora_init(router->model, path);
    return router->qa_adapter != nullptr;
}

ROUTER_API bool router_use_qa_adapter(Router *router) {
    return router->qa_adapter && select_adapter(router, router->qa_adapter);
}

ROUTER_API bool router_load_event_adapter(Router *router, const char *path) {
    if (router->event_adapter) return false;
    router->event_adapter = llama_adapter_lora_init(router->model, path);
    return router->event_adapter != nullptr;
}

ROUTER_API bool router_use_event_adapter(Router *router) {
    return router->event_adapter && select_adapter(router, router->event_adapter);
}

ROUTER_API int router_tokenize(Router *router, const char *text, int length, int *tokens, int capacity) {
    return llama_tokenize(llama_model_get_vocab(router->model), text, length, tokens, capacity, false, true);
}

ROUTER_API int router_piece(Router *router, int token, char *piece, int capacity) {
    return llama_token_to_piece(llama_model_get_vocab(router->model), token, piece, capacity, 0, true);
}

ROUTER_API bool router_eog(Router *router, int token) {
    return llama_vocab_is_eog(llama_model_get_vocab(router->model), token);
}

ROUTER_API void router_clear(Router *router) {
    llama_memory_clear(llama_get_memory(router->context), false);
}

ROUTER_API int router_decode(Router *router, const int *tokens, int count, int position, int output) {
    if (count < 1 || count > router->n_ctx) return -1;
    auto &batch = router->batch;
    batch.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = position + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = output != 0 && i == count - 1;
    }
    return llama_decode(router->context, batch);
}

ROUTER_API const float *router_hidden(Router *router) {
    return llama_get_embeddings_nextn_ith(router->context, -1);
}

ROUTER_API int router_greedy(Router *router) {
    const auto *logits = llama_get_logits_ith(router->context, -1);
    if (!logits) return -1;
    const auto n = llama_vocab_n_tokens(llama_model_get_vocab(router->model));
    const auto *best = std::max_element(logits, logits + n);
    return std::isfinite(*best) ? static_cast<int>(best - logits) : -1;
}

ROUTER_API int router_token_logprobs(Router *router, const int *token_ids, int count, float *out_logprobs) {
    if (!router || !token_ids || !out_logprobs || count <= 0) return -1;
    const float *logits = llama_get_logits_ith(router->context, -1);
    if (!logits) return -1;
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(router->model));
    const float best = *std::max_element(logits, logits + n);
    if (!std::isfinite(best)) return -1;
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        total += std::exp(static_cast<double>(logits[i] - best));
    }
    const double lse = static_cast<double>(best) + std::log(total);
    for (int i = 0; i < count; ++i) {
        const int tid = token_ids[i];
        out_logprobs[i] = (tid >= 0 && tid < n) ? static_cast<float>(static_cast<double>(logits[tid]) - lse) : -INFINITY;
    }
    return count;
}

ROUTER_API int router_logits(Router *router, float *out, int capacity) {
    if (!router || !out) return -1;
    const float *logits = llama_get_logits_ith(router->context, -1);
    if (!logits) return -1;
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(router->model));
    if (capacity < n) return -1;
    std::memcpy(out, logits, static_cast<size_t>(n) * sizeof(float));
    return n;
}

ROUTER_API llama_sampler *router_feedback_sampler_open(
    Router *router, int top_k, float top_p, float min_p, float temperature,
    float repeat_penalty, int repeat_last_n, uint32_t seed) {
    if (!router || !router->model) return nullptr;
    auto *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!sampler) return nullptr;
    if (top_k > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
    }
    if (min_p > 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_min_p(min_p, 1));
    }
    if (repeat_penalty > 1.0f && repeat_last_n > 0) {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(router->model));
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(n_vocab, repeat_last_n, repeat_penalty, 0.0f, 0.0f));
    }
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed == 0 ? LLAMA_DEFAULT_SEED : seed));
    }
    return sampler;
}

ROUTER_API int router_feedback_sample(Router *router, llama_sampler *sampler) {
    if (!llama_get_logits_ith(router->context, -1)) return -1;
    return llama_sampler_sample(sampler, router->context, -1);
}

ROUTER_API void router_feedback_sampler_close(llama_sampler *sampler) {
    llama_sampler_free(sampler);
}

ROUTER_API bool router_compile(Router *router, const char *grammar) {
    auto *sampler = llama_sampler_init_grammar(llama_model_get_vocab(router->model), grammar, "root");
    if (!sampler) return false;
    if (router->grammar) llama_sampler_free(router->grammar);
    router->grammar = sampler;
    router->grammar_text = grammar;
    return true;
}

ROUTER_API bool router_start_grammar(Router *router, const char *grammar) {
    if (!router->grammar || router->grammar_text != grammar) return false;
    if (router->active) llama_sampler_free(router->active);
    router->active = llama_sampler_clone(router->grammar);
    return router->active != nullptr;
}

using Clock = std::chrono::steady_clock;

struct Sample {
    float raw_logprob;
    float raw_margin;
    float masked_logprob;
    float masked_margin;
    double grammar_ms;
};

ROUTER_API int router_constrained(Router *router, Sample *sample, bool need_masked) {
    const float *logits = llama_get_logits_ith(router->context, -1);
    if (!logits || !router->active) return -1;
    const auto *vocab = llama_model_get_vocab(router->model);
    const int n = llama_vocab_n_tokens(vocab);

    if (!need_masked) {
        const int raw_top = std::max_element(logits, logits + n) - logits;
        const float raw_best = logits[raw_top];
        float raw_second = -INFINITY;
        double raw_total = 0;
        for (int i = 0; i < n; ++i) {
            raw_total += std::exp(logits[i] - raw_best);
            if (i != raw_top) raw_second = std::max(raw_second, logits[i]);
        }

        const auto started = Clock::now();
        int token = -1;
        llama_token_data probe{raw_top, raw_best, 0};
        llama_token_data_array single{&probe, 1, -1, false};
        llama_sampler_apply(router->active, &single);
        if (std::isfinite(probe.logit)) {
            token = raw_top;
        } else {
            auto &order = router->order;
            if ((int)order.size() != n) order.resize(n);
            for (int i = 0; i < n; ++i) order[i] = i;
            const int k = std::min(n, 64);
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                [logits](int a, int b) {
                    return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
                });
            for (int idx = 0; idx < k; ++idx) {
                const int id = order[idx];
                if (id == raw_top) continue;
                probe = {id, logits[id], 0};
                single = {&probe, 1, -1, false};
                llama_sampler_apply(router->active, &single);
                if (std::isfinite(probe.logit)) {
                    token = id;
                    break;
                }
            }
            if (token < 0) {
                auto &candidates = router->candidates;
                candidates.resize(n);
                for (int i = 0; i < n; ++i) candidates[i] = {i, logits[i], 0};
                llama_token_data_array batch{candidates.data(), candidates.size(), -1, false};
                llama_sampler_apply(router->active, &batch);
                const auto *best = std::max_element(batch.data, batch.data + batch.size,
                    [](auto &left, auto &right) { return left.logit < right.logit; });
                if (!std::isfinite(best->logit)) return -1;
                token = best->id;
            }
        }
        llama_sampler_accept(router->active, token);
        sample->grammar_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();

        const float raw_other = token == raw_top ? raw_second : raw_best;
        sample->raw_logprob = (logits[token] - raw_best) - std::log(raw_total);
        sample->raw_margin = logits[token] - raw_other;
        sample->masked_logprob = NAN;
        sample->masked_margin = NAN;
        return token;
    }

    const auto started = Clock::now();
    auto &candidates = router->candidates;
    candidates.resize(n);
    for (int i = 0; i < n; ++i) candidates[i] = {i, logits[i], 0};
    llama_token_data_array batch{candidates.data(), candidates.size(), -1, false};
    llama_sampler_apply(router->active, &batch);
    const auto *best = std::max_element(batch.data, batch.data + batch.size,
        [](auto &left, auto &right) { return left.logit < right.logit; });
    if (!std::isfinite(best->logit)) return -1;
    const int token = best->id;
    llama_sampler_accept(router->active, token);
    sample->grammar_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();

    const float raw_best = *std::max_element(logits, logits + n);
    float raw_other = -INFINITY, masked_other = -INFINITY;
    double raw_total = 0, masked_total = 0;
    for (int i = 0; i < n; ++i) {
        raw_total += std::exp(logits[i] - raw_best);
        if (i != token) raw_other = std::max(raw_other, logits[i]);
    }
    for (size_t i = 0; i < batch.size; ++i) {
        const auto &candidate = batch.data[i];
        if (!std::isfinite(candidate.logit)) continue;
        masked_total += std::exp(candidate.logit - best->logit);
        if (candidate.id != token) masked_other = std::max(masked_other, candidate.logit);
    }
    sample->raw_logprob = (logits[token] - raw_best) - std::log(raw_total);
    sample->raw_margin = logits[token] - raw_other;
    sample->masked_logprob = -std::log(masked_total);
    sample->masked_margin = best->logit - masked_other;
    return token;
}

ROUTER_API bool router_allows(Router *router, const char *grammar, const char *text, int length) {
    if (!router_start_grammar(router, grammar)) return false;
    const auto *vocab = llama_model_get_vocab(router->model);
    std::vector<llama_token> ids(length + 1);
    const int count = llama_tokenize(vocab, text, length, ids.data(), ids.size(), false, false);
    if (count < 0) return false;
    for (int i = 0; i <= count; ++i) {
        llama_token_data candidate{i < count ? ids[i] : llama_vocab_eos(vocab), 0, 0};
        llama_token_data_array batch{&candidate, 1, -1, false};
        llama_sampler_apply(router->active, &batch);
        if (!std::isfinite(candidate.logit)) return false;
        llama_sampler_accept(router->active, candidate.id);
    }
    return true;
}

ROUTER_API Embedder *embedder_open(const char *path, const char *backends, int threads,
                                   int n_gpu_layers, const char *device_name, int n_ctx, int verbose) {
    router_init_backends(backends, verbose);
    n_ctx = n_ctx > 0 ? n_ctx : 512;
    threads = threads > 0 ? threads : 4;
    const std::string device = device_name && device_name[0] ? device_name : "cpu";

    auto emb = std::make_unique<Embedder>();
    emb->n_ctx = n_ctx;
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (device != "cpu" && n_gpu_layers != 0) {
        if (device == "auto" || device == "vulkan") {
            devices[0] = first_vulkan_device(device == "auto");
            if (!devices[0] && device == "vulkan") {
                devices[0] = ggml_backend_dev_by_name("Vulkan0");
            }
        } else {
            devices[0] = ggml_backend_dev_by_name(device.c_str());
        }
        if (!devices[0] && device != "auto") {
            std::fprintf(stderr, "Action Router embedder: device '%s' was not found.\n", device.c_str());
            return nullptr;
        }
    }
    model_params.devices = devices;
    model_params.n_gpu_layers = devices[0] ? (n_gpu_layers < 0 ? 999 : n_gpu_layers) : 0;
    emb->model = llama_model_load_from_file(path, model_params);
    if (!emb->model) return nullptr;
    emb->n_embd = llama_model_n_embd_out(emb->model);
    if (emb->n_embd <= 0) return nullptr;
    emb->encoder_only = llama_model_has_encoder(emb->model) && !llama_model_has_decoder(emb->model);

    auto params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = n_ctx;
    params.n_ubatch = n_ctx;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
    emb->context = llama_init_from_model(emb->model, params);
    if (!emb->context) return nullptr;
    emb->batch = llama_batch_init(n_ctx, 0, 1);
    return emb.release();
}

ROUTER_API void embedder_close(Embedder *emb) { delete emb; }

ROUTER_API int embedder_dim(Embedder *emb) {
    return emb ? emb->n_embd : 0;
}

ROUTER_API int embedder_encode(Embedder *emb, const char *text, int length, float *out, int capacity) {
    if (!emb || !out || capacity < emb->n_embd) return -1;
    const auto *vocab = llama_model_get_vocab(emb->model);
    int cap = std::max(length + 8, 32);
    emb->tokens.resize(cap);
    int n_tok = llama_tokenize(vocab, text, length, emb->tokens.data(), cap, true, false);
    if (n_tok < 0) {
        cap = -n_tok + 4;
        emb->tokens.resize(cap);
        n_tok = llama_tokenize(vocab, text, length, emb->tokens.data(), cap, true, false);
    }
    if (n_tok <= 0) return -2;
    if (n_tok > emb->n_ctx) {
        n_tok = emb->n_ctx;
        const llama_token eos = llama_vocab_eos(vocab);
        if (eos != LLAMA_TOKEN_NULL) emb->tokens[n_tok - 1] = eos;
    }

    auto *mem = llama_get_memory(emb->context);
    if (mem) llama_memory_clear(mem, false);

    auto &batch = emb->batch;
    batch.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        batch.token[i] = emb->tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }

    const int rc = emb->encoder_only
        ? llama_encode(emb->context, batch)
        : llama_decode(emb->context, batch);
    if (rc != 0) return -3;

    const float *src = llama_get_embeddings_seq(emb->context, 0);
    if (!src) src = llama_get_embeddings_ith(emb->context, 0);
    if (!src) return -4;

    double norm_sq = 0.0;
    for (int i = 0; i < emb->n_embd; ++i) {
        norm_sq += static_cast<double>(src[i]) * static_cast<double>(src[i]);
    }
    const double inv_norm = norm_sq > 1e-24 ? (1.0 / std::sqrt(norm_sq)) : 0.0;
    for (int i = 0; i < emb->n_embd; ++i) {
        out[i] = static_cast<float>(src[i] * inv_norm);
    }
    return emb->n_embd;
}
}
