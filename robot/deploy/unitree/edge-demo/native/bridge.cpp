// Single-model, single-request bridge for InternVL on Jetson (llama.cpp 2850bc6).
#include "llama.h"
#include "gguf.h"
#include "ggml.h"
#include <cstdio>
#include <map>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include "mtmd.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

namespace {
llama_model *model = nullptr;
llama_context *ctx = nullptr;
mtmd_context *vision = nullptr;
const llama_vocab *vocab = nullptr;
std::string result;
int prefix = 0;
std::ifstream weights_file;
std::map<int, std::vector<float>> tok_rows;
size_t tok_offset, row_bytes;
ggml_type emb_type;
std::vector<float> packed;
double extra[8];
void open_table(const char *path) {
    auto g = gguf_init_from_file(path, {true, nullptr});
    if (!g)
        throw std::runtime_error("no gguf");
    auto index = gguf_find_tensor(g, "token_embd.weight");
    if (index < 0)
        throw std::runtime_error("no token embeddings");
    emb_type = gguf_get_tensor_type(g, index);
    tok_offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, index);
    int width = llama_model_n_embd_inp(model);
    row_bytes = ggml_row_size(emb_type, width);
    gguf_free(g);
    weights_file.open(path, std::ios::binary);
    if (!weights_file || !ggml_get_type_traits(emb_type)->to_float)
        throw std::runtime_error("row format");
}
void append_ids(std::vector<float> &dst, const std::vector<llama_token> &ids) {
    int w = llama_model_n_embd_inp(model);
    for (auto id : ids) {
        auto &values = tok_rows[id];
        if (values.empty()) {
            std::vector<char> raw(row_bytes);
            weights_file.seekg(tok_offset + size_t(id) * row_bytes);
            weights_file.read(raw.data(), row_bytes);
            if (!weights_file)
                throw std::runtime_error("cannot read embedding");
            values.resize(w);
            ggml_get_type_traits(emb_type)->to_float(raw.data(), values.data(), w);
        }
        dst.insert(dst.end(), values.begin(), values.end());
    }
}

std::vector<llama_token> tokenize(const std::string &text, bool special) {
    std::vector<llama_token> ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, special);
    if (n <= 0)
        throw std::runtime_error("invalid token count");
    ids.resize(n);
    return ids;
}

void evaluate(llama_batch batch) {
    if (llama_decode(ctx, batch) != 0)
        throw std::runtime_error("llama_decode failed");
}

void add_image(const unsigned char *pixels, int count, double *stats) {
    auto start = Clock::now();
    auto head = tokenize("<|im_start|>user\n<img>", true);
    std::vector<float> embeddings;
    const int width = llama_model_n_embd_inp(model);
    if (!vision) {
        const float *features = reinterpret_cast<const float *>(pixels);
        embeddings.assign(features, features + count * 256 * width);
    }
    for (int i = 0; vision && i < count; ++i) {
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(
            mtmd_bitmap_init(448, 448, pixels + i * 448 * 448 * 3), mtmd_bitmap_free);
        const mtmd_bitmap *images[] = {bmp.get()};
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),
                                                                                     mtmd_input_chunks_free);
        mtmd_input_text text{mtmd_default_marker(), false, true};
        if (!bmp || mtmd_tokenize(vision, chunks.get(), &text, images, 1)) {
            throw std::runtime_error("image preprocessing failed");
        }
        for (size_t j = 0; j < mtmd_input_chunks_size(chunks.get()); ++j) {
            auto chunk = mtmd_input_chunks_get(chunks.get(), j);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE)
                continue;
            if (mtmd_input_chunk_get_n_tokens(chunk) != 256 || mtmd_encode_chunk(vision, chunk)) {
                throw std::runtime_error("unexpected vision output");
            }
            const float *data = mtmd_get_output_embd(vision);
            embeddings.insert(embeddings.end(), data, data + 256 * width);
        }
    }
    if (embeddings.size() != size_t(count * 256 * width))
        throw std::runtime_error("missing tile");
    stats[0] = elapsed(start);
    packed.clear();
    packed.reserve(512 * width);
    append_ids(packed, head);
    packed.insert(packed.end(), embeddings.begin(), embeddings.end());
    prefix = head.size() + 256 * count;
}

llama_token select_token(const char *choices) {
    const float *scores = llama_get_logits_ith(ctx, -1);
    if (!scores)
        throw std::runtime_error("no logits");
    if (!*choices)
        return std::max_element(scores, scores + llama_vocab_n_tokens(vocab)) - scores;
    llama_token best = -1;
    for (const char *p = choices; *p; ++p) {
        auto tokens = tokenize(std::string(1, *p), false);
        if (tokens.size() != 1)
            throw std::runtime_error("choice is not a single token");
        if (best < 0 || scores[tokens[0]] > scores[best])
            best = tokens[0];
    }
    return best;
}
} // namespace

extern "C" void release_model() {
    if (vision)
        mtmd_free(vision);
    if (ctx)
        llama_free(ctx);
    if (model)
        llama_model_free(model);
    vision = nullptr;
    ctx = nullptr;
    model = nullptr;
    prefix = 0;
    tok_rows.clear();
    weights_file.close();
    llama_backend_free();
}

extern "C" int load_model(const char *weights, const char *projector) {
    llama_backend_init();
    if (!llama_supports_gpu_offload())
        return 1;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    model = llama_model_load_from_file(weights, mp);
    if (!model)
        return 2;
    vocab = llama_model_get_vocab(model);
    try {
        open_table(weights);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 7;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 3;
    if (!projector)
        return llama_model_n_embd_inp(model) == 1024 ? 0 : 8; // TensorRT supplies projected image embeddings.
    auto vp = mtmd_context_params_default();
    vp.use_gpu = true;
    vp.n_threads = 2;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    vision = mtmd_init_from_file(projector, model, vp);
    return vision ? 0 : 4;
}

// A negative tile count reuses only the image prefix of the immediately preceding question.
extern "C" const char *ask(const char *question, int limit, const char *choices, const unsigned char *pixels,
                           int tiles, bool stop_at_box, double *stats) {
    try {
        const auto start = Clock::now();
        std::fill(extra, extra + 8, 0.0);
        auto memory = llama_get_memory(ctx);
        if (tiles < 0) {
            if (!prefix || !llama_memory_seq_rm(memory, 0, prefix, -1)) {
                throw std::runtime_error("could not rewind image prefix");
            }
            stats[4] = prefix;
        } else {
            prefix = 0;
            llama_memory_clear(memory, false);
            if (tiles)
                add_image(pixels, tiles, stats);
        }
        std::string header = tiles ? "</img>\n" : "<|im_start|>user\n";
        auto ids = tokenize(header + question + "<|im_end|>\n<|im_start|>assistant\n", true);
        std::string prefill;
        std::string query(question);
        auto a = query.find("<ref>"), b = query.find("</ref>");
        if (tiles < 0 && a != std::string::npos && b != std::string::npos && b > a + 5) {
            prefill = query.substr(a + 5, b - a - 5) + "[[";
            auto known = tokenize("<ref>" + query.substr(a + 5, b - a - 5) + "</ref><box>[[", true);
            ids.insert(ids.end(), known.begin(), known.end());
        }
        stats[5] = prefix + ids.size();
        if (tiles > 0) {
            append_ids(packed, ids);
            llama_batch batch{};
            batch.n_tokens = prefix + ids.size();
            batch.embd = packed.data();
            std::vector<int8_t> flags(batch.n_tokens, 0);
            flags.back() = 1;
            batch.logits = flags.data();
            evaluate(batch);
        } else
            evaluate(llama_batch_get_one(ids.data(), ids.size()));
        result = prefill;
        auto first = start;
        int pending = -1;
        const bool spec = !prefill.empty() && !*choices;
        int n_digit = 0, n_comma = 0;
        static const auto sep = tokenize(", ", false);
        if (spec && sep.size() != 2)
            throw std::runtime_error("unexpected separator");
        int next_pos = prefix + int(ids.size());
        for (int i = 0; i < limit; ++i) {
            llama_token id = pending >= 0 ? pending : select_token(choices);
            pending = -1;
            if (i == 0) {
                first = Clock::now();
                stats[1] = elapsed(start);
            }
            stats[3] = i + 1;
            if (llama_vocab_is_eog(vocab, id))
                break;
            char buf[1024];
            int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
            if (n < 0)
                throw std::runtime_error("token conversion failed");
            result.append(buf, n);
            if (tiles > 0 && (result == "Yes" || result == "No"))
                break;
            if (!prefill.empty() && result.find("]]") != std::string::npos)
                break;
            if (stop_at_box && (result.find(']') != std::string::npos || result == "NONE"))
                break;
            if (i + 1 >= limit)
                break;
            int guesses = 0;
            if (spec) {
                if (n == 1 && buf[0] >= '0' && buf[0] <= '9') {
                    ++n_digit;
                    if (n_comma < 3 && (n_digit == 3 || (n_digit == 1 && buf[0] == '0')))
                        guesses = 2;
                } else if (id == sep[0]) {
                    ++n_comma;
                    n_digit = 0;
                    if (n_comma <= 3)
                        guesses = 1;
                } else
                    n_digit = 0;
            }
            if (!guesses || i + guesses + 1 >= limit) {
                evaluate(llama_batch_get_one(&id, 1));
                ++next_pos;
                ++extra[0];
                continue;
            }
            // Verify ", " or " " with the target model, never propose a numeric token.
            llama_token v[3] = {id, sep[2 - guesses], sep[1]};
            int8_t flags[3] = {1, 1, 1};
            auto batch = llama_batch_get_one(v, 1 + guesses);
            batch.logits = flags;
            evaluate(batch);
            ++extra[0];
            ++extra[1];
            extra[2] += guesses;
            int kept = 1;
            for (int j = 0; j <= guesses; j++) {
                auto scores = llama_get_logits_ith(ctx, j);
                if (!scores)
                    throw std::runtime_error("speculative logits");
                int greedy = std::max_element(scores, scores + llama_vocab_n_tokens(vocab)) - scores;
                if (j == guesses || greedy != v[j + 1]) {
                    pending = greedy;
                    break;
                }
                if (greedy == sep[0]) {
                    ++n_comma;
                    result += ",";
                } else
                    result += " ";
                n_digit = 0;
                ++kept;
                ++i;
                ++extra[3];
                stats[3] = i + 1;
            }
            next_pos += kept;
            if (kept < guesses + 1) {
                ++extra[4];
                if (!llama_memory_seq_rm(memory, 0, next_pos, -1))
                    throw std::runtime_error("cannot rewind rejected separators");
            }
        }
        stats[2] = elapsed(first);
        return result.c_str();
    } catch (const std::exception &e) {
        result = std::string("ERROR: ") + e.what();
        return result.c_str();
    }
}

extern "C" void extra_times(double *dst) { std::copy(extra, extra + 8, dst); }
