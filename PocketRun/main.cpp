// pocketrun: chat with a GGUF model. Usage: pocketrun model.gguf [context=4096] [--greedy] [--plain] [--threads N]
#include "draft.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// Every core except the slowest cluster: little cores stall the others at each sync.
static int fast_cores() {
    std::vector<long> mhz;
    for (unsigned i = 0; i < std::thread::hardware_concurrency(); i++) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq");
        long v; if (f >> v) mhz.push_back(v);
    }
    if (mhz.empty()) return std::max(1u, std::thread::hardware_concurrency());
    long slow = *std::min_element(mhz.begin(), mhz.end());
    int n = std::count_if(mhz.begin(), mhz.end(), [&](long v) { return v > slow; });
    return n ? n : (int)mhz.size();
}

static uint64_t free_ram() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit; uint64_t kb;
    while (f >> key >> kb >> unit) if (key == "MemAvailable:") return kb * 1024;
    return 0;
}

static uint64_t file_size(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f ? (uint64_t)f.tellg() : 0;
}

struct Msg { std::string role, text; };

static std::string render(const char *tmpl, const std::vector<Msg> &msgs, bool ask) {
    std::vector<llama_chat_message> m;
    size_t len = 256;
    for (auto &x : msgs) { m.push_back({x.role.c_str(), x.text.c_str()}); len += x.text.size() + 64; }
    std::string out(len * 2, 0);
    int n = llama_chat_apply_template(tmpl, m.data(), m.size(), ask, out.data(), out.size());
    if (n < 0) { tmpl = "chatml"; n = llama_chat_apply_template(tmpl, m.data(), m.size(), ask, out.data(), out.size()); }
    if (n > (int)out.size()) { out.resize(n); n = llama_chat_apply_template(tmpl, m.data(), m.size(), ask, out.data(), out.size()); }
    out.resize(std::max(n, 0));
    return out;
}

int main(int argc, char **argv) {
    int n_ctx = 4096, threads = 0; // 0 = pick automatically
    bool greedy = false, plain = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--greedy")) greedy = true;
        else if (!strcmp(argv[i], "--plain")) plain = true;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else n_ctx = atoi(argv[i]);
    }
    if (argc < 2 || n_ctx < 64) { std::cerr << "usage: pocketrun model.gguf [context>=64] [--greedy] [--plain] [--threads N]\n"; return 1; }
    llama_log_set([](ggml_log_level l, const char *s, void *) { if (l == GGML_LOG_LEVEL_ERROR) std::cerr << s; }, nullptr);
    llama_backend_init();

    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    // Repacking is faster but copies the weights into RAM. A model too big for that
    // stays file-backed, so Android can page it in from flash. (Split files: only part 1 is measured.)
    uint64_t ram = free_ram(); // 0 = unknown (not Linux/Android): assume it fits
    bool fits = !ram || file_size(argv[1]) < ram * 0.6;
    mp.use_extra_bufts = fits;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::cerr << "cannot load " << argv[1] << "\n"; return 1; }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = threads > 0 ? threads : fast_cores();
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // f16 cache is faster; q8_0 halves it, for when memory is what limits.
    cp.type_k = cp.type_v = fits ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx && !fits) { // some head sizes cannot be quantized: fall back to f16
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        ctx = llama_init_from_model(model, cp);
    }
    if (!ctx) { std::cerr << "cannot create context (try a smaller one)\n"; return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const char *tmpl = llama_model_chat_template(model, nullptr);

    llama_sampler *smp = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (greedy) llama_sampler_chain_add(smp, llama_sampler_init_greedy());
    else {
        llama_sampler_chain_add(smp, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(smp, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(smp, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    // Drafting rolls the KV cache back, which recurrent and hybrid models cannot do.
    plain = plain || llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
    Drafter drafter;
    if (!plain) drafter.calibrate(ctx, std::max(0, llama_vocab_bos(vocab)));
    llama_batch batch = llama_batch_init(16, 0, 1);
    std::vector<llama_token> seen; // exactly the tokens held in the KV cache
    std::cerr << cp.n_threads << " threads, " << (fits ? "RAM" : "paging from storage") << " mode\n";

    std::vector<Msg> history;
    size_t done = 0; // rendered characters already in the KV cache
    std::string line;
    while (std::cerr << "\n> ", std::getline(std::cin, line)) {
        if (line.empty()) continue;
        history.push_back({"user", line});
        std::string text = render(tmpl, history, true);
        text.erase(0, std::min(done, text.size()));
        std::vector<llama_token> tok(text.size() + 16);
        int n = llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), done == 0, true);
        if (n <= 0) { std::cerr << "cannot tokenize\n"; history.pop_back(); continue; }
        if ((int)seen.size() + n >= n_ctx) {
            std::cerr << "[context full: chat reset, send that again]\n";
            llama_memory_clear(llama_get_memory(ctx), true); history.clear(); seen.clear(); done = 0; continue;
        }

        bool ok = true;
        for (int i = 0; ok && i < n; i += 256)
            ok = llama_decode(ctx, llama_batch_get_one(&tok[i], std::min(256, n - i))) == 0;

        tok.resize(n);
        seen.insert(seen.end(), tok.begin(), tok.end());

        std::string reply;
        int count = 0;
        auto emit = [&](llama_token t) {
            char piece[256];
            int len = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, true);
            if (len > 0) { std::cout.write(piece, len).flush(); reply.append(piece, len); }
            count++;
        };
        auto start = std::chrono::steady_clock::now();
        llama_token next = ok ? llama_sampler_sample(smp, ctx, -1) : 0;
        while (ok && (int)seen.size() < n_ctx && !llama_vocab_is_eog(vocab, next)) {
            emit(next);
            seen.push_back(next);
            int match = 0;
            std::vector<llama_token> guess;
            if (!plain) guess = drafter.guess(seen, n_ctx - (int)seen.size(), match);
            int k = guess.size(), pos = seen.size() - 1, hits = 0;
            for (int i = 0; i <= k; i++) {
                batch.token[i] = i ? guess[i - 1] : next;
                batch.pos[i] = pos + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 1;
            }
            batch.n_tokens = k + 1;
            auto began = std::chrono::steady_clock::now();
            if (!(ok = llama_decode(ctx, batch) == 0)) break;
            llama_synchronize(ctx);
            drafter.timed(k + 1, std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
            // Sample position by position: a guess counts only if the sampler picks it itself.
            for (int i = 0; ; i++) {
                next = llama_sampler_sample(smp, ctx, i);
                if (i == k || next != guess[i] || llama_vocab_is_eog(vocab, next)) break;
                emit(next);
                seen.push_back(next);
                hits++;
            }
            drafter.learn(match, k, hits);
            if (hits < k) llama_memory_seq_rm(llama_get_memory(ctx), 0, seen.size(), -1);
        }
        if (!ok) { std::cerr << "\ndecode failed\n"; break; }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "\n[" << count << " tokens, " << (s > 0 ? count / s : 0) << " tok/s, " << drafter.accepted << "/" << drafter.drafted << " guesses hit]";
        history.push_back({"assistant", reply});
        done = text.size() + done + reply.size(); // end-of-turn marker is not in the KV yet
        std::cout << std::endl;
    }
    llama_batch_free(batch);
    llama_sampler_free(smp);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
