#pragma once

// ============================================================================
// Sidecar DeepSeek-V4.1 Dual-Engram Graft for Qwen4-35B-A3B (qwen4exp.cpp)
// Layers DeepSeek's 196.6B Q8_0 Engram (Slot 0 @ Layer 1 post-native-PLE,
// Slot 1 @ Layer 9 ~ 14/61) alongside Qwen4's native 20.5B PLE table.
// Zero-touch (MAX_DELTA_LOGIT == 0.0) when disabled or alpha0 == alpha1 == 0.0.
// ============================================================================

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qwen4_engram {

static constexpr int64_t  Q4_ENG_N_SLOTS     = 2;    // slot 0 -> Layer 1, slot 1 -> Layer 9
static constexpr int64_t  Q4_ENG_N_GRAM      = 4;
static constexpr int64_t  Q4_ENG_HEADS_PER   = 8;
static constexpr int64_t  Q4_ENG_N_COLS      = (Q4_ENG_N_GRAM - 1) * Q4_ENG_HEADS_PER; // 24
static constexpr int64_t  Q4_ENG_HEAD_DIM    = 256;
static constexpr int64_t  Q4_ENG_ROW_DIM     = Q4_ENG_N_COLS * Q4_ENG_HEAD_DIM;        // 6144
static constexpr int64_t  Q4_ENG_Q8_BLK_SZ   = 32;
static constexpr int64_t  Q4_ENG_Q8_BLK_BYTE = 34;
static constexpr int64_t  Q4_ENG_ROW_BYTES   = (Q4_ENG_HEAD_DIM / Q4_ENG_Q8_BLK_SZ) * Q4_ENG_Q8_BLK_BYTE; // 272
static constexpr int64_t  Q4_ENG_PAD_ID      = 2;
static constexpr int64_t  Q4_ENG_DEAD        = -1;
static constexpr int64_t  Q4_ENG_MAX_POS     = 2097152;
static constexpr uint32_t Q4_ENG_CACHE_BITS  = 17;
static constexpr uint32_t Q4_ENG_CACHE_SLOTS = (1u << Q4_ENG_CACHE_BITS); // 131072 rows = 128 MiB FP32

struct state_t {
    std::mutex mu;
    bool initialized    = false;
    bool enabled        = false;
    bool auto_attempted = false;
    uint64_t graph_gen  = 1;

    int32_t  window_tokens = 8;
    int32_t  mode          = 0; // 0 = TRUE_HASH, 1 = SHUFFLED_HASH (100% dose-matched when ungated)
    uint64_t shuffle_seed  = 42;
    int32_t  slot_layer[Q4_ENG_N_SLOTS] = { 1, 9 };
    float    alpha[Q4_ENG_N_SLOTS]      = { 0.0f, 0.0f };
    int64_t  rank                       = 512;
    int64_t  n_embd                     = 0;

    bool cache_enabled = true;
    std::vector<int32_t> cache_tags;
    std::vector<float>   cache_vals;
    uint64_t n_cache_hits   = 0;
    uint64_t n_cache_misses = 0;
    uint64_t n_tokens_seen  = 0;
    uint64_t n_rows_fetched = 0;

    llama_model * ds_model = nullptr;
    const llama_vocab * ds_vocab = nullptr;

    std::vector<int64_t>  token_map;
    std::vector<uint64_t> mult;
    std::vector<uint32_t> head_offsets;
    std::vector<uint32_t> head_primes;
    int64_t  pad_mapped  = 2;
    uint64_t engram_ne1  = 0;
    uint64_t data_offset = 0;

    int       fd       = -1;
    uint8_t * mmap_ptr = nullptr;
    size_t    mmap_len = 0;

    ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_tensor * w_down[Q4_ENG_N_SLOTS] = { nullptr, nullptr }; // F32 [6144, rank]
    ggml_tensor * w_up[Q4_ENG_N_SLOTS]   = { nullptr, nullptr }; // F32 [rank, n_embd]

    std::unordered_map<llama_seq_id, std::vector<llama_token>> history;
};

static inline state_t & state() {
    static state_t * s = new state_t();
    return *s;
}

static inline uint32_t cache_slot(int32_t rid) {
    return ((uint32_t) rid * 2654435761u) >> (32 - Q4_ENG_CACHE_BITS);
}

static inline void dequant_q8_0_row(const uint8_t * raw, float * dst) {
    for (int b = 0; b < 8; ++b) {
        const uint8_t * bp = raw + b * Q4_ENG_Q8_BLK_BYTE;
        uint16_t h;
        std::memcpy(&h, bp, sizeof(uint16_t));
        const float d = ggml_fp16_to_fp32(h);
        const int8_t * qs = reinterpret_cast<const int8_t *>(bp + 2);
        float * out = dst + b * 32;
        for (int j = 0; j < 32; ++j) {
            out[j] = d * (float) qs[j];
        }
    }
}

static inline int32_t shuffle_in_bucket(int32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int slot, int col) {
    uint64_t r = (uint64_t) ((uint32_t) row_id - offset);
    uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t) slot * 24ULL + (uint64_t) col + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (int32_t) (offset + (uint32_t) (x % (uint64_t) prime));
}

static inline bool parse_u32_array(const std::string & s, const char * key, std::vector<uint32_t> & out) {
    size_t p = s.find(std::string("\"") + key + "\"");
    if (p == std::string::npos) return false;
    p = s.find('[', p);
    size_t e = s.find(']', p);
    if (p == std::string::npos || e == std::string::npos) return false;
    out.clear();
    const char * c = s.c_str() + p + 1;
    const char * end_ptr = s.c_str() + e;
    while (c < end_ptr) {
        while (c < end_ptr && (*c == ' ' || *c == '\n' || *c == '\r' || *c == '\t' || *c == ',')) ++c;
        if (c >= end_ptr) break;
        char * nxt = nullptr;
        unsigned long v = std::strtoul(c, &nxt, 10);
        if (nxt == c) break;
        out.push_back((uint32_t) v);
        c = nxt;
    }
    return true;
}

static inline bool parse_u64_array(const std::string & s, const char * key, std::vector<uint64_t> & out) {
    size_t p = s.find(std::string("\"") + key + "\"");
    if (p == std::string::npos) return false;
    p = s.find('[', p);
    size_t e = s.find(']', p);
    if (p == std::string::npos || e == std::string::npos) return false;
    out.clear();
    const char * c = s.c_str() + p + 1;
    const char * end_ptr = s.c_str() + e;
    while (c < end_ptr) {
        while (c < end_ptr && (*c == ' ' || *c == '\n' || *c == '\r' || *c == '\t' || *c == ',' || *c == '"')) ++c;
        if (c >= end_ptr) break;
        char * nxt = nullptr;
        unsigned long long v = std::strtoull(c, &nxt, 10);
        if (nxt == c) break;
        out.push_back((uint64_t) v);
        c = nxt;
        if (c < end_ptr && *c == '"') ++c;
    }
    return true;
}

static inline bool parse_u64_field(const std::string & s, const char * key, uint64_t & out) {
    size_t p = s.find(std::string("\"") + key + "\"");
    if (p == std::string::npos) return false;
    p = s.find(':', p);
    if (p == std::string::npos) return false;
    const char * c = s.c_str() + p + 1;
    while (*c && (*c == ' ' || *c == '\t' || *c == '\n' || *c == '\r')) ++c;
    char * nxt = nullptr;
    unsigned long long v = std::strtoull(c, &nxt, 10);
    if (nxt == c) return false;
    out = (uint64_t) v;
    return true;
}

static inline bool hash_from_ds_ids(const state_t & st, int slot, const llama_token * ds_ids, int n_ds, int32_t * out_rows) {
    if (n_ds <= 0) return false;
    auto cid = [&](llama_token t) -> int64_t {
        if (t < 0 || (size_t) t >= st.token_map.size()) return Q4_ENG_DEAD;
        return st.token_map[(size_t) t];
    };
    int64_t c0 = cid(ds_ids[n_ds - 1]);
    if (c0 == Q4_ENG_DEAD) return false;
    uint64_t toks[Q4_ENG_N_GRAM];
    toks[0] = (uint64_t) c0;
    bool blocked = false;
    for (int64_t s = 1; s < Q4_ENG_N_GRAM; ++s) {
        int idx = n_ds - 1 - (int) s;
        int64_t c = (idx < 0) ? Q4_ENG_DEAD : cid(ds_ids[idx]);
        blocked = blocked || (c == Q4_ENG_DEAD);
        toks[s] = blocked ? (uint64_t) st.pad_mapped : (uint64_t) c;
    }
    const uint64_t * mult   = st.mult.data()         + (size_t) slot * Q4_ENG_N_GRAM;
    const uint32_t * primes = st.head_primes.data()  + (size_t) slot * Q4_ENG_N_COLS;
    const uint32_t * offs   = st.head_offsets.data() + (size_t) slot * Q4_ENG_N_COLS;
    uint64_t rolling = toks[0] * mult[0];
    for (int64_t o = 1; o < Q4_ENG_N_GRAM; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int64_t h = 0; h < Q4_ENG_HEADS_PER; ++h) {
            const int64_t col = (o - 1) * Q4_ENG_HEADS_PER + h;
            int32_t rid = (int32_t) (rolling % primes[col] + offs[col]);
            if (st.mode == 1) {
                rid = shuffle_in_bucket(rid, offs[col], primes[col], st.shuffle_seed, slot, (int) col);
            }
            out_rows[col] = rid;
        }
    }
    return true;
}

class graph_input_t : public llm_graph_input_i {
public:
    explicit graph_input_t(const llama_vocab & rv, uint64_t gen) : rec_vocab(&rv), saved_gen(gen) {}

    void set_input(const llama_ubatch * ubatch) override {
        state_t & st = state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.initialized || !st.enabled || !keep || (!rows[0] && !rows[1])) return;
        const int64_t nt = keep->ne[2];
        if (!ubatch || ubatch->n_tokens != nt) return;
        const size_t total_f = (size_t) nt * Q4_ENG_ROW_DIM;
        if (zero_rows.size() < total_f) zero_rows.assign(total_f, 0.0f);
        buf_keep.assign((size_t) nt, 0.0f);

        if (!ubatch->token || !ubatch->pos || !ubatch->seq_id || !ubatch->n_seq_id) {
            for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) {
                if (rows[e] && rows[e]->buffer) ggml_backend_tensor_set(rows[e], zero_rows.data(), 0, total_f * sizeof(float));
            }
            if (keep->buffer) ggml_backend_tensor_set(keep, buf_keep.data(), 0, (size_t) nt * sizeof(float));
            return;
        }

        const int32_t W = std::max(1, st.window_tokens);
        std::unordered_map<llama_seq_id, llama_pos> smin, smax;
        for (int64_t i = 0; i < nt; ++i) {
            const llama_pos pos = ubatch->pos[i];
            if (pos < 0 || pos > Q4_ENG_MAX_POS || ubatch->n_seq_id[i] <= 0) continue;
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id sid = ubatch->seq_id[i][s];
                if (!smin.count(sid) || pos < smin[sid]) smin[sid] = pos;
                if (!smax.count(sid) || pos > smax[sid]) smax[sid] = pos;
            }
        }
        for (const auto & kv : smin) if (kv.second == 0) st.history[kv.first].clear();
        for (int64_t i = 0; i < nt; ++i) {
            const llama_pos pos = ubatch->pos[i];
            if (pos < 0 || pos > Q4_ENG_MAX_POS || ubatch->n_seq_id[i] <= 0) continue;
            const bool is_embd = ubatch->is_mixed() && ubatch->type[i];
            const llama_token tok = is_embd ? -1 : ubatch->token[i];
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                auto & hist = st.history[ubatch->seq_id[i][s]];
                if (hist.size() <= (size_t) pos) hist.resize((size_t) pos + 1, -1);
                hist[(size_t) pos] = tok;
            }
        }
        for (const auto & kv : smax) {
            auto & hist = st.history[kv.first];
            if (hist.size() > (size_t) kv.second + 1) hist.resize((size_t) kv.second + 1);
        }

        for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) if (rows[e]) buf_rows[e].assign(total_f, 0.0f);
        std::string utf8; utf8.reserve(256);
        char pbuf[256];
        std::vector<llama_token> ds_ids(256);
        int32_t rids[Q4_ENG_N_COLS];
        const uint8_t * base_ptr = st.mmap_ptr ? (st.mmap_ptr + st.data_offset) : nullptr;

        for (int64_t i = 0; i < nt; ++i) {
            const llama_pos pos = ubatch->pos[i];
            const bool is_embd = ubatch->is_mixed() && ubatch->type[i];
            const llama_token cur = is_embd ? -1 : ubatch->token[i];
            if (is_embd || pos < 0 || pos > Q4_ENG_MAX_POS || ubatch->n_seq_id[i] <= 0 || llama_vocab_is_control(rec_vocab, cur)) {
                continue;
            }
            const auto & hist = st.history[ubatch->seq_id[i][0]];
            if ((size_t) pos >= hist.size()) continue;
            utf8.clear();
            int64_t start = std::max<int64_t>(0, (int64_t) pos - (W - 1));
            for (int64_t k = (int64_t) pos; k >= start; --k) {
                if (hist[(size_t) k] < 0 || llama_vocab_is_control(rec_vocab, hist[(size_t) k])) { start = k + 1; break; }
            }
            for (int64_t k = start; k <= (int64_t) pos; ++k) {
                int32_t pn = llama_token_to_piece(rec_vocab, hist[(size_t) k], pbuf, (int32_t) sizeof(pbuf), 0, false);
                if (pn > 0) utf8.append(pbuf, (size_t) pn);
            }
            if (utf8.empty()) continue;
            int32_t nd = llama_tokenize(st.ds_vocab, utf8.c_str(), (int32_t) utf8.size(), ds_ids.data(), (int32_t) ds_ids.size(), false, false);
            if (nd < 0) {
                ds_ids.resize((size_t) (-nd));
                nd = llama_tokenize(st.ds_vocab, utf8.c_str(), (int32_t) utf8.size(), ds_ids.data(), (int32_t) ds_ids.size(), false, false);
            }
            if (nd <= 0) continue;
            bool any_ok = false;
            for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) {
                if (!rows[e] || !base_ptr) continue;
                if (hash_from_ds_ids(st, e, ds_ids.data(), nd, rids)) {
                    any_ok = true;
                    float * dst_tok = buf_rows[e].data() + (size_t) i * Q4_ENG_ROW_DIM;
                    for (int col = 0; col < Q4_ENG_N_COLS; ++col) {
                        int32_t rid = rids[col];
                        if (rid >= 0 && (uint64_t) rid < st.engram_ne1) {
                            const uint32_t cs = cache_slot(rid);
                            float * cptr = st.cache_vals.data() + (size_t) cs * Q4_ENG_HEAD_DIM;
                            if (st.cache_tags[cs] == rid) {
                                st.n_cache_hits++;
                            } else {
                                dequant_q8_0_row(base_ptr + (uint64_t) rid * (uint64_t) Q4_ENG_ROW_BYTES, cptr);
                                st.cache_tags[cs] = rid;
                                st.n_cache_misses++;
                            }
                            std::memcpy(dst_tok + col * Q4_ENG_HEAD_DIM, cptr, Q4_ENG_HEAD_DIM * sizeof(float));
                            st.n_rows_fetched++;
                        }
                    }
                }
            }
            if (any_ok) buf_keep[(size_t) i] = 1.0f;
        }
        st.n_tokens_seen += (uint64_t) nt;

        for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) {
            if (rows[e] && rows[e]->buffer) ggml_backend_tensor_set(rows[e], buf_rows[e].data(), 0, total_f * sizeof(float));
        }
        if (keep->buffer) ggml_backend_tensor_set(keep, buf_keep.data(), 0, (size_t) nt * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        state_t & st = state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.initialized || !st.enabled || st.graph_gen != saved_gen) return false;
        const int64_t nt = (int64_t) params.ubatch.n_tokens;
        if (!keep || keep->ne[2] != nt) return false;
        for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) {
            if (rows[e] && rows[e]->ne[1] != nt) return false;
        }
        return true;
    }

    const llama_vocab * rec_vocab = nullptr;
    uint64_t saved_gen = 0;
    ggml_tensor * rows[Q4_ENG_N_SLOTS] = { nullptr, nullptr };
    ggml_tensor * keep = nullptr;
    std::vector<float> buf_rows[Q4_ENG_N_SLOTS];
    std::vector<float> zero_rows;
    std::vector<float> buf_keep;
};

static inline void maybe_auto_init(int64_t n_embd) {
    const char * auto_env = std::getenv("QWEN4_ENGRAM_AUTO");
    if (!auto_env || !auto_env[0] || std::strcmp(auto_env, "0") == 0) return;

    state_t & st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.initialized || st.auto_attempted) return;
    st.auto_attempted = true;

    const char * eng_path  = std::getenv("QWEN4_ENGRAM_FILE");
    const char * don_path  = std::getenv("QWEN4_DONOR_GGUF");
    const char * meta_path = std::getenv("QWEN4_META_JSON");
    const char * tmap_path = std::getenv("QWEN4_TOKEN_MAP");
    if (!eng_path || !don_path || !meta_path || !tmap_path) {
        fprintf(stderr, "qwen4_engram: missing required QWEN4_* env paths\n");
        return;
    }
    std::ifstream jf(meta_path);
    if (!jf) { fprintf(stderr, "qwen4_engram: cannot open %s\n", meta_path); return; }
    std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    if (!parse_u64_field(jtxt, "engram_data_offset", st.data_offset) ||
        !parse_u64_field(jtxt, "engram_ne1", st.engram_ne1) ||
        !parse_u32_array(jtxt, "head_offsets", st.head_offsets) ||
        !parse_u32_array(jtxt, "head_vocab_sizes", st.head_primes) ||
        !parse_u64_array(jtxt, "layer_multipliers", st.mult)) {
        fprintf(stderr, "qwen4_engram: failed parsing %s\n", meta_path);
        return;
    }
    {
        std::ifstream tf(tmap_path, std::ios::binary | std::ios::ate);
        if (!tf) { fprintf(stderr, "qwen4_engram: cannot open %s\n", tmap_path); return; }
        auto sz = tf.tellg();
        tf.seekg(0);
        st.token_map.resize((size_t) sz / sizeof(int64_t));
        tf.read(reinterpret_cast<char *>(st.token_map.data()), sz);
        st.pad_mapped = (Q4_ENG_PAD_ID < (int64_t) st.token_map.size()) ? st.token_map[Q4_ENG_PAD_ID] : 2;
    }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    st.ds_model = llama_model_load_from_file(don_path, mp);
    if (!st.ds_model) { fprintf(stderr, "qwen4_engram: failed loading donor vocab %s\n", don_path); return; }
    st.ds_vocab = llama_model_get_vocab(st.ds_model);

    st.fd = ::open(eng_path, O_RDONLY);
    struct stat sb;
    if (st.fd < 0 || ::fstat(st.fd, &sb) != 0) { fprintf(stderr, "qwen4_engram: cannot open %s\n", eng_path); return; }
    st.mmap_len = (size_t) sb.st_size;
    void * p = ::mmap(nullptr, st.mmap_len, PROT_READ, MAP_SHARED, st.fd, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "qwen4_engram: mmap failed\n"); return; }
    ::madvise(p, st.mmap_len, MADV_RANDOM);
    st.mmap_ptr = static_cast<uint8_t *>(p);
    st.cache_tags.assign(Q4_ENG_CACHE_SLOTS, -1);
    st.cache_vals.assign((size_t) Q4_ENG_CACHE_SLOTS * Q4_ENG_HEAD_DIM, 0.0f);

    st.n_embd = n_embd;
    st.rank   = std::getenv("QWEN4_ENGRAM_RANK") ? std::max(1, std::atoi(std::getenv("QWEN4_ENGRAM_RANK"))) : 512;
    st.mode   = std::getenv("QWEN4_ENGRAM_MODE") ? std::atoi(std::getenv("QWEN4_ENGRAM_MODE")) : 0;
    st.shuffle_seed = std::getenv("QWEN4_ENGRAM_SEED") ? (uint64_t) std::strtoull(std::getenv("QWEN4_ENGRAM_SEED"), nullptr, 10) : 42ULL;
    st.alpha[0] = std::getenv("QWEN4_ENGRAM_ALPHA0") ? std::strtof(std::getenv("QWEN4_ENGRAM_ALPHA0"), nullptr) : 0.0f;
    st.alpha[1] = std::getenv("QWEN4_ENGRAM_ALPHA1") ? std::strtof(std::getenv("QWEN4_ENGRAM_ALPHA1"), nullptr) : 0.0f;

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    st.ctx_w = ggml_init(gip);
    for (int e = 0; e < Q4_ENG_N_SLOTS; ++e) {
        st.w_down[e] = ggml_new_tensor_2d(st.ctx_w, GGML_TYPE_F32, Q4_ENG_ROW_DIM, st.rank);
        st.w_up[e]   = ggml_new_tensor_2d(st.ctx_w, GGML_TYPE_F32, st.rank, st.n_embd);
    }
    st.buf_w = ggml_backend_alloc_ctx_tensors_from_buft(st.ctx_w, ggml_backend_dev_buffer_type(dev));
    ggml_backend_buffer_set_usage(st.buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(st.buf_w, 0);

    auto load_w = [](const char * env_name, ggml_tensor * t) {
        const char * path = std::getenv(env_name);
        if (!path || !path[0]) return;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "qwen4_engram: cannot open weight %s\n", path); return; }
        auto sz = (size_t) f.tellg();
        if (sz != ggml_nbytes(t)) {
            fprintf(stderr, "qwen4_engram: weight %s size mismatch got=%zu expect=%zu\n", path, sz, ggml_nbytes(t));
            return;
        }
        std::vector<uint8_t> buf(sz);
        f.seekg(0);
        f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) sz);
        ggml_backend_tensor_set(t, buf.data(), 0, sz);
    };
    load_w("QWEN4_S0_WDOWN", st.w_down[0]);
    load_w("QWEN4_S0_WUP",   st.w_up[0]);
    load_w("QWEN4_S1_WDOWN", st.w_down[1]);
    load_w("QWEN4_S1_WUP",   st.w_up[1]);

    st.initialized = true;
    st.enabled = true;
    st.graph_gen++;
    fprintf(stderr, "qwen4_engram: initialized Dual-Engram (mode=%d seed=%llu rank=%lld alpha=[%.3f,%.3f] layers=[%d,%d])\n",
            st.mode, (unsigned long long) st.shuffle_seed, (long long) st.rank,
            st.alpha[0], st.alpha[1], st.slot_layer[0], st.slot_layer[1]);
}

} // namespace qwen4_engram
