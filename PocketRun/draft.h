// Cost-aware drafting: guess the next tokens from text already seen, verify them in one pass.
// The draft length is picked from this machine's measured pass times and the observed hit rate.
#pragma once
#include "llama.h"
#include <chrono>
#include <vector>

struct Drafter {
    static constexpr int SIZES[5] = {1, 2, 4, 8, 16}; // tokens per pass (1 = no draft)
    double cost[5] = {};
    float hit[5] = {}, tried[5] = {}; // accepted / judged guesses, per matched suffix length 1..4
    int idle = 0, drafted = 0, accepted = 0;

    void calibrate(llama_context *ctx, llama_token any) {
        llama_token tok[16];
        for (auto &t : tok) t = any;
        for (int i = -1; i < 5; i++) { // -1 is warm-up
            auto a = std::chrono::steady_clock::now();
            llama_decode(ctx, llama_batch_get_one(tok, SIZES[i < 0 ? 0 : i]));
            llama_synchronize(ctx);
            if (i >= 0) cost[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            llama_memory_clear(llama_get_memory(ctx), true);
        }
    }

    // Guesses for what follows `seen`; match receives the suffix length used (0 = none).
    std::vector<llama_token> guess(const std::vector<llama_token> &seen, int room, int &match) {
        int n = seen.size();
        for (match = 4; match > 0; match--) {
            for (int end = n - 1; end >= match; end--) {
                int i = 0;
                while (i < match && seen[end - 1 - i] == seen[n - 1 - i]) i++;
                if (i < match) continue;
                float p = (hit[match] + 1) / (tried[match] + 2), q = 1, gain = 1;
                double best = 1 / cost[0];
                int len = 0, k = 0;
                for (int s = 1; s < 5 && SIZES[s] - 1 <= room; s++) {
                    while (k < SIZES[s] - 1) { q *= p; gain += q; k++; }
                    if (gain / cost[s] > best * (len ? 1 : 1.1)) { best = gain / cost[s]; len = k; } // drafting must win by 10%
                }
                if (!len && ++idle % 32 == 0 && room > 0) len = 1; // keep measuring the hit rate
                if (len > n - end) len = n - end;
                return {seen.begin() + end, seen.begin() + end + len};
            }
        }
        return {};
    }

    // Pass times drift as the conversation grows, so keep measuring during real passes.
    void timed(int tokens, double seconds) {
        for (int s = 0; s < 5; s++)
            if (SIZES[s] == tokens) cost[s] += 0.2 * (seconds - cost[s]);
    }

    void learn(int match, int guessed, int ok) {
        if (!guessed) return;
        drafted += guessed; accepted += ok;
        hit[match] += ok;
        tried[match] += ok + (ok < guessed); // tokens after the first miss were never judged
    }
};
