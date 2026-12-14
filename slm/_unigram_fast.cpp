// Fast zero-dependency C++17 Viterbi encoder & Kudo (2018) EM Unigram trainer for slm.
// Compiled on-demand with: g++ -O3 -shared -fPIC -std=c++17 slm/_unigram_fast.cpp -o <so>
// Bit-for-bit parity with the pure-Python fallback in slm/tok.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double UNK_BYTE_SCORE = -18.0;
constexpr double NEG_INF = -1e300;

// Exact match to slm.tok.SPACED
static bool SPACED_LUT[256];
static bool ASCII_ALPHA_LUT[256];
static bool SPACED_INIT = []() {
    std::memset(SPACED_LUT, 0, sizeof(SPACED_LUT));
    std::memset(ASCII_ALPHA_LUT, 0, sizeof(ASCII_ALPHA_LUT));
    const char* sp = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:)]}%";
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(sp); *p; ++p) {
        SPACED_LUT[*p] = true;
    }
    for (int c = 'a'; c <= 'z'; ++c) ASCII_ALPHA_LUT[c] = true;
    for (int c = 'A'; c <= 'Z'; ++c) ASCII_ALPHA_LUT[c] = true;
    return true;
}();

static inline bool is_latin1_letter_at(const uint8_t* data, size_t pos, size_t n) {
    if (pos + 1 >= n || data[pos] != 0xC3) return false;
    uint8_t b = data[pos + 1];
    return (b >= 0x80 && b <= 0x96) || (b >= 0x98 && b <= 0xB6) || (b >= 0xB8 && b <= 0xBF);
}

static inline int word_char_len(const uint8_t* data, size_t pos, size_t n) {
    if (pos >= n) return 0;
    if (ASCII_ALPHA_LUT[data[pos]]) return 1;
    if (is_latin1_letter_at(data, pos, n)) return 2;
    return 0;
}

static inline bool is_digit_byte(uint8_t b) {
    return b >= '0' && b <= '9';
}

static inline bool is_ws_byte(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

// Check if data[pos..] starts with a clitic: (' or U+2019) + (re|ve|ll|s|t|d|m) NOT followed by word byte.
// Returns clitic byte length (0 if not a clitic).
static inline size_t clitic_len_at(const uint8_t* data, size_t pos, size_t n) {
    size_t ap_len = 0;
    if (pos < n && data[pos] == 0x27) {
        ap_len = 1;
    } else if (pos + 2 < n && data[pos] == 0xE2 && data[pos + 1] == 0x80 && data[pos + 2] == 0x99) {
        ap_len = 3;
    } else {
        return 0;
    }
    size_t q = pos + ap_len;
    if (q >= n) return 0;
    // Two-letter clitics: re, ve, ll
    if (q + 1 < n) {
        uint8_t c0 = data[q], c1 = data[q + 1];
        if ((c0 == 'r' && c1 == 'e') || (c0 == 'v' && c1 == 'e') || (c0 == 'l' && c1 == 'l')) {
            if (word_char_len(data, q + 2, n) == 0) {
                return ap_len + 2;
            }
            return 0;
        }
    }
    // One-letter clitics: s, t, d, m
    uint8_t c0 = data[q];
    if (c0 == 's' || c0 == 't' || c0 == 'd' || c0 == 'm') {
        if (word_char_len(data, q + 1, n) == 0) {
            return ap_len + 1;
        }
    }
    return 0;
}

// Compact byte trie using flat sorted-edge array for cache-friendly lookups.
struct TrieNode {
    int32_t tok_id = -1;
    double score = NEG_INF;
    int32_t edge_start = 0;
    int32_t edge_count = 0;
};

struct TrieEdge {
    uint8_t ch;
    int32_t next;
};

struct ByteTrie {
    std::vector<TrieNode> nodes;
    std::vector<TrieEdge> edges;

    void build(const std::vector<std::pair<std::string, std::pair<int32_t, double>>>& items) {
        struct BuildNode {
            int32_t tok_id = -1;
            double score = NEG_INF;
            std::vector<std::pair<uint8_t, int32_t>> ch;
        };
        std::vector<BuildNode> bn(1);
        for (const auto& it : items) {
            int32_t cur = 0;
            for (unsigned char c : it.first) {
                int32_t nxt = -1;
                for (const auto& kv : bn[cur].ch) {
                    if (kv.first == c) {
                        nxt = kv.second;
                        break;
                    }
                }
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(bn.size());
                    bn[cur].ch.push_back({c, nxt});
                    bn.emplace_back();
                }
                cur = nxt;
            }
            bn[cur].tok_id = it.second.first;
            bn[cur].score = it.second.second;
        }
        nodes.resize(bn.size());
        edges.clear();
        for (size_t i = 0; i < bn.size(); ++i) {
            auto& ch = bn[i].ch;
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            nodes[i].tok_id = bn[i].tok_id;
            nodes[i].score = bn[i].score;
            nodes[i].edge_start = static_cast<int32_t>(edges.size());
            nodes[i].edge_count = static_cast<int32_t>(ch.size());
            for (const auto& kv : ch) {
                edges.push_back({kv.first, kv.second});
            }
        }
    }

    inline int32_t step(int32_t cur, uint8_t c) const {
        const TrieNode& nd = nodes[cur];
        int32_t lo = nd.edge_start;
        int32_t hi = lo + nd.edge_count;
        if (nd.edge_count <= 8) {
            for (int32_t i = lo; i < hi; ++i) {
                if (edges[i].ch == c) return edges[i].next;
            }
            return -1;
        }
        while (lo < hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            uint8_t mc = edges[mid].ch;
            if (mc == c) return edges[mid].next;
            if (mc < c) lo = mid + 1;
            else hi = mid;
        }
        return -1;
    }

    inline bool has_prefix_match(const uint8_t* data, size_t len) const {
        if (nodes.empty()) return false;
        int32_t cur = 0;
        for (size_t i = 0; i < len; ++i) {
            cur = step(cur, data[i]);
            if (cur < 0) return false;
            if (nodes[cur].tok_id >= 0) return true;
        }
        return false;
    }
};

struct UTokHandle {
    ByteTrie gap_trie;   // Band 0: [272 .. lex_min_id)
    ByteTrie cont_trie;  // Band 1: [lex_min_id .. word_min_id)
    ByteTrie word_trie;  // Band 2: [word_min_id .. 272 + W)
    int32_t vocab_base = 272;
    int32_t lex_min_id = 272;
    int32_t word_min_id = 272;

    // Reusable Viterbi scratch buffers per handle (thread-local not needed since each worker creates its own or locks;
    // wait: handle can be shared across threads in theory, so use local small stack/vector inside encode!)
};

static void viterbi_chunk(
    const uint8_t* buf,
    size_t len,
    const ByteTrie* first_trie,  // non-null for word-start mode (Band 2 at i==0)
    const ByteTrie& rest_trie,   // Band 1 for word/cont, Band 0 for gap
    std::vector<int32_t>& out,
    std::vector<double>& dp,
    std::vector<int32_t>& prev_pos,
    std::vector<int32_t>& prev_tok
) {
    dp.assign(len + 1, NEG_INF);
    prev_pos.assign(len + 1, -1);
    prev_tok.assign(len + 1, -1);
    dp[0] = 0.0;

    for (size_t i = 0; i < len; ++i) {
        double base = dp[i];
        if (base <= NEG_INF * 0.5) continue;

        if (i == 0 && first_trie != nullptr) {
            int32_t cur = 0;
            for (size_t j = 0; j < len; ++j) {
                cur = first_trie->step(cur, buf[j]);
                if (cur < 0) break;
                int32_t tid = first_trie->nodes[cur].tok_id;
                if (tid >= 0) {
                    double cand = base + first_trie->nodes[cur].score;
                    if (cand > dp[j + 1]) {
                        dp[j + 1] = cand;
                        prev_pos[j + 1] = 0;
                        prev_tok[j + 1] = tid;
                    }
                }
            }
        } else {
            // 1-byte raw fallback
            double fb = base + UNK_BYTE_SCORE;
            if (fb > dp[i + 1]) {
                dp[i + 1] = fb;
                prev_pos[i + 1] = static_cast<int32_t>(i);
                prev_tok[i + 1] = static_cast<int32_t>(buf[i]);
            }
            // Rest trie matches
            int32_t cur = 0;
            for (size_t j = i; j < len; ++j) {
                cur = rest_trie.step(cur, buf[j]);
                if (cur < 0) break;
                int32_t tid = rest_trie.nodes[cur].tok_id;
                if (tid >= 0) {
                    double cand = base + rest_trie.nodes[cur].score;
                    if (cand > dp[j + 1]) {
                        dp[j + 1] = cand;
                        prev_pos[j + 1] = static_cast<int32_t>(i);
                        prev_tok[j + 1] = tid;
                    }
                }
            }
        }
    }

    // Backtrack
    size_t rev_start = out.size();
    int32_t p = static_cast<int32_t>(len);
    while (p > 0) {
        out.push_back(prev_tok[p]);
        p = prev_pos[p];
    }
    std::reverse(out.begin() + rev_start, out.end());
}

static inline double logaddexp(double a, double b) {
    if (a <= NEG_INF * 0.5) return b;
    if (b <= NEG_INF * 0.5) return a;
    if (a < b) std::swap(a, b);
    double d = b - a;
    if (d < -40.0) return a;
    return a + std::log1p(std::exp(d));
}

static inline double digamma(double x) {
    if (x < 1e-12) x = 1e-12;
    double r = 0.0;
    while (x < 7.0) {
        r -= 1.0 / x;
        x += 1.0;
    }
    x -= 0.5;
    double xx = 1.0 / x;
    double xx2 = xx * xx;
    double xx4 = xx2 * xx2;
    r += std::log(x) + (1.0 / 24.0) * xx2 - (7.0 / 960.0) * xx4 + (31.0 / 8064.0) * xx4 * xx2;
    return r;
}

}  // namespace

extern "C" {

void* utok_create(
    int32_t n_pieces,
    const uint8_t* piece_bytes,
    const int32_t* piece_offs,  // length n_pieces + 1
    const double* scores,
    int32_t vocab_base,
    int32_t lex_min_id,
    int32_t word_min_id
) {
    auto* h = new UTokHandle();
    h->vocab_base = vocab_base;
    h->lex_min_id = lex_min_id;
    h->word_min_id = word_min_id;

    std::vector<std::pair<std::string, std::pair<int32_t, double>>> gap_items, cont_items, word_items;
    gap_items.reserve(std::max(0, lex_min_id - vocab_base));
    cont_items.reserve(std::max(0, word_min_id - lex_min_id));
    word_items.reserve(std::max(0, vocab_base + n_pieces - word_min_id));

    for (int32_t i = 0; i < n_pieces; ++i) {
        int32_t tid = vocab_base + i;
        std::string s(reinterpret_cast<const char*>(piece_bytes + piece_offs[i]),
                      static_cast<size_t>(piece_offs[i + 1] - piece_offs[i]));
        if (tid < lex_min_id) {
            gap_items.push_back({std::move(s), {tid, scores[i]}});
        } else if (tid < word_min_id) {
            cont_items.push_back({std::move(s), {tid, scores[i]}});
        } else {
            word_items.push_back({std::move(s), {tid, scores[i]}});
        }
    }
    h->gap_trie.build(gap_items);
    h->cont_trie.build(cont_items);
    h->word_trie.build(word_items);
    return static_cast<void*>(h);
}

void utok_free(void* handle) {
    delete static_cast<UTokHandle*>(handle);
}

// Encodes UTF-8 bytes into out_buf (capacity >= len). Returns number of tokens written (always <= len).
int32_t utok_encode(
    const void* handle,
    const uint8_t* data,
    int32_t len,
    int32_t* out_buf
) {
    const auto* h = static_cast<const UTokHandle*>(handle);
    const size_t n = static_cast<size_t>(len);
    std::vector<int32_t> out;
    out.reserve(n / 2 + 16);
    std::vector<double> dp;
    std::vector<int32_t> prev_pos, prev_tok;

    size_t pos = 0;
    while (pos < n) {
        int wcl = word_char_len(data, pos, n);
        if (wcl > 0) {
            size_t start = pos;
            pos += static_cast<size_t>(wcl);
            while (pos < n) {
                int step_l = word_char_len(data, pos, n);
                if (step_l == 0) break;
                pos += static_cast<size_t>(step_l);
            }
            size_t wlen = pos - start;
            bool has_b2 = h->word_trie.has_prefix_match(data + start, wlen);
            if (has_b2 && start >= 2 && data[start - 1] == 32 && SPACED_LUT[data[start - 2]]) {
                // Single space after SPACED byte is absorbed by Band 2 token!
                out.pop_back();
                viterbi_chunk(data + start, wlen, &h->word_trie, h->cont_trie, out, dp, prev_pos, prev_tok);
            } else if (has_b2 && (start == 0 || !SPACED_LUT[data[start - 1]])) {
                viterbi_chunk(data + start, wlen, &h->word_trie, h->cont_trie, out, dp, prev_pos, prev_tok);
            } else {
                viterbi_chunk(data + start, wlen, nullptr, h->cont_trie, out, dp, prev_pos, prev_tok);
            }
            continue;
        }

        uint8_t b = data[pos];
        if (is_digit_byte(b)) {
            out.push_back(static_cast<int32_t>(b));
            pos += 1;
            continue;
        }

        if (is_ws_byte(b)) {
            size_t start = pos;
            pos += 1;
            while (pos < n && is_ws_byte(data[pos])) pos += 1;
            size_t wlen = pos - start;
            if (wlen == 1) {
                out.push_back(static_cast<int32_t>(b));
            } else {
                viterbi_chunk(data + start, wlen, nullptr, h->gap_trie, out, dp, prev_pos, prev_tok);
            }
            continue;
        }

        size_t cl = clitic_len_at(data, pos, n);
        if (cl > 0) {
            viterbi_chunk(data + pos, cl, nullptr, h->gap_trie, out, dp, prev_pos, prev_tok);
            pos += cl;
            continue;
        }

        // Symbol / non-Latin UTF-8 run
        size_t start = pos;
        pos += 1;
        while (pos < n) {
            if (word_char_len(data, pos, n) > 0) break;
            if (is_digit_byte(data[pos]) || is_ws_byte(data[pos])) break;
            if (clitic_len_at(data, pos, n) > 0) break;
            pos += 1;
        }
        size_t slen = pos - start;
        if (slen == 1) {
            out.push_back(static_cast<int32_t>(data[start]));
        } else {
            viterbi_chunk(data + start, slen, nullptr, h->gap_trie, out, dp, prev_pos, prev_tok);
        }
    }

    if (!out.empty()) {
        std::memcpy(out_buf, out.data(), out.size() * sizeof(int32_t));
    }
    return static_cast<int32_t>(out.size());
}

// Kudo (2018) EM Unigram trainer with variational Bayes M-step and exact 2nd-best loss pruning.
// mode == 0: Gap band (all pieces usable at any i >= 0, raw byte fallback always available)
// mode == 1: Word band (piece_kind[p] == 1 -> Band 2 usable ONLY at i == 0; piece_kind[p] == 0 -> Band 1 usable at i > 0 + raw byte fallback at i > 0)
// Writes active mask (0/1) into out_active[n_pieces] and final log-probs into out_scores[n_pieces].
int32_t utok_train_em(
    int32_t mode,
    int32_t n_chunks,
    const uint8_t* chunk_bytes,
    const int32_t* chunk_offs,    // n_chunks + 1
    const double* chunk_freqs,    // n_chunks
    int32_t n_pieces,
    const uint8_t* piece_bytes,
    const int32_t* piece_offs,    // n_pieces + 1
    const uint8_t* piece_kind,    // 0 = cont/gap, 1 = word_start (Band 2)
    const uint8_t* piece_pinned,  // 1 = never prune
    double* scores,               // initial scores, updated in-place
    uint8_t* active,              // initialized to 1, updated in-place
    int32_t target_size,
    double shrink_factor,         // e.g. 0.78 per round
    int32_t em_sub_iters,         // e.g. 2 per round
    int32_t final_em_iters        // e.g. 4 after reaching target_size
) {
    auto rebuild_tries = [&](ByteTrie& t0, ByteTrie& t1) {
        std::vector<std::pair<std::string, std::pair<int32_t, double>>> it0, it1;
        for (int32_t p = 0; p < n_pieces; ++p) {
            if (!active[p]) continue;
            std::string s(reinterpret_cast<const char*>(piece_bytes + piece_offs[p]),
                          static_cast<size_t>(piece_offs[p + 1] - piece_offs[p]));
            if (mode == 1 && piece_kind[p] == 1) {
                it1.push_back({std::move(s), {p, scores[p]}});
            } else {
                it0.push_back({std::move(s), {p, scores[p]}});
            }
        }
        t0.build(it0);
        if (mode == 1) t1.build(it1);
    };

    std::vector<double> expected(n_pieces, 0.0);
    std::vector<double> vit_cnt(n_pieces, 0.0);
    std::vector<double> alpha, beta, dp;
    std::vector<int32_t> prev_pos, prev_tok;

    auto run_em_step = [&](const ByteTrie& t0, const ByteTrie& t1) {
        std::fill(expected.begin(), expected.end(), 0.0);
        for (int32_t c = 0; c < n_chunks; ++c) {
            const uint8_t* w = chunk_bytes + chunk_offs[c];
            size_t L = static_cast<size_t>(chunk_offs[c + 1] - chunk_offs[c]);
            double freq = chunk_freqs[c];
            if (L == 0 || freq <= 0.0) continue;

            alpha.assign(L + 1, NEG_INF);
            beta.assign(L + 1, NEG_INF);
            alpha[0] = 0.0;

            // Forward
            for (size_t i = 0; i < L; ++i) {
                double ai = alpha[i];
                if (ai <= NEG_INF * 0.5) continue;
                if (mode == 1 && i == 0) {
                    int32_t cur = 0;
                    for (size_t j = 0; j < L; ++j) {
                        cur = t1.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t1.nodes[cur].tok_id;
                        if (pid >= 0) {
                            alpha[j + 1] = logaddexp(alpha[j + 1], ai + scores[pid]);
                        }
                    }
                } else {
                    alpha[i + 1] = logaddexp(alpha[i + 1], ai + UNK_BYTE_SCORE);
                    int32_t cur = 0;
                    for (size_t j = i; j < L; ++j) {
                        cur = t0.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t0.nodes[cur].tok_id;
                        if (pid >= 0) {
                            alpha[j + 1] = logaddexp(alpha[j + 1], ai + scores[pid]);
                        }
                    }
                }
            }
            double Z = alpha[L];
            if (Z <= NEG_INF * 0.5) continue;

            // Backward + accumulate expected counts
            beta[L] = 0.0;
            for (int32_t ii = static_cast<int32_t>(L) - 1; ii >= 0; --ii) {
                size_t i = static_cast<size_t>(ii);
                double bi = NEG_INF;
                double ai = alpha[i];
                if (mode == 1 && i == 0) {
                    int32_t cur = 0;
                    for (size_t j = 0; j < L; ++j) {
                        cur = t1.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t1.nodes[cur].tok_id;
                        if (pid >= 0 && beta[j + 1] > NEG_INF * 0.5) {
                            double sc = scores[pid];
                            bi = logaddexp(bi, sc + beta[j + 1]);
                            if (ai > NEG_INF * 0.5) {
                                double log_p = ai + sc + beta[j + 1] - Z;
                                if (log_p > -40.0) expected[pid] += freq * std::exp(log_p);
                            }
                        }
                    }
                } else {
                    if (beta[i + 1] > NEG_INF * 0.5) {
                        bi = logaddexp(bi, UNK_BYTE_SCORE + beta[i + 1]);
                    }
                    int32_t cur = 0;
                    for (size_t j = i; j < L; ++j) {
                        cur = t0.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t0.nodes[cur].tok_id;
                        if (pid >= 0 && beta[j + 1] > NEG_INF * 0.5) {
                            double sc = scores[pid];
                            bi = logaddexp(bi, sc + beta[j + 1]);
                            if (ai > NEG_INF * 0.5) {
                                double log_p = ai + sc + beta[j + 1] - Z;
                                if (log_p > -40.0) expected[pid] += freq * std::exp(log_p);
                            }
                        }
                    }
                }
                beta[i] = bi;
            }
        }

        // M-step (Variational Bayes Digamma, matching SentencePiece Kudo 2018)
        double total_exp = 0.0;
        for (int32_t p = 0; p < n_pieces; ++p) {
            if (active[p] && expected[p] > 0.0) total_exp += expected[p];
        }
        if (total_exp <= 0.0) return;
        double log_sum = digamma(total_exp);
        for (int32_t p = 0; p < n_pieces; ++p) {
            if (!active[p]) continue;
            if (expected[p] >= 0.5) {
                scores[p] = digamma(expected[p]) - log_sum;
            } else {
                // Keep pinned pieces finite and slightly above UNK_BYTE_SCORE
                scores[p] = piece_pinned[p] ? -16.5 : -17.5;
            }
        }
    };

    auto viterbi_alt_score = [&](const ByteTrie& t0, const ByteTrie& t1, const uint8_t* buf, size_t L, int32_t forbid_pid, bool is_word_start) -> double {
        dp.assign(L + 1, NEG_INF);
        dp[0] = 0.0;
        for (size_t i = 0; i < L; ++i) {
            double base = dp[i];
            if (base <= NEG_INF * 0.5) continue;
            if (is_word_start && i == 0) {
                int32_t cur = 0;
                for (size_t j = 0; j < L; ++j) {
                    cur = t1.step(cur, buf[j]);
                    if (cur < 0) break;
                    int32_t pid = t1.nodes[cur].tok_id;
                    if (pid >= 0 && pid != forbid_pid) {
                        double cand = base + scores[pid];
                        if (cand > dp[j + 1]) dp[j + 1] = cand;
                    }
                }
            } else {
                double fb = base + UNK_BYTE_SCORE;
                if (fb > dp[i + 1]) dp[i + 1] = fb;
                int32_t cur = 0;
                for (size_t j = i; j < L; ++j) {
                    cur = t0.step(cur, buf[j]);
                    if (cur < 0) break;
                    int32_t pid = t0.nodes[cur].tok_id;
                    if (pid >= 0 && pid != forbid_pid) {
                        double cand = base + scores[pid];
                        if (cand > dp[j + 1]) dp[j + 1] = cand;
                    }
                }
            }
        }
        return dp[L];
    };

    auto count_active = [&]() {
        int32_t cnt = 0;
        for (int32_t p = 0; p < n_pieces; ++p) cnt += active[p];
        return cnt;
    };

    ByteTrie t0, t1;
    while (true) {
        int32_t cur_active = count_active();
        rebuild_tries(t0, t1);
        for (int32_t it = 0; it < em_sub_iters; ++it) {
            run_em_step(t0, t1);
        }
        if (cur_active <= target_size) break;

        // Viterbi pass to count exact usage
        std::fill(vit_cnt.begin(), vit_cnt.end(), 0.0);
        for (int32_t c = 0; c < n_chunks; ++c) {
            const uint8_t* w = chunk_bytes + chunk_offs[c];
            size_t L = static_cast<size_t>(chunk_offs[c + 1] - chunk_offs[c]);
            double freq = chunk_freqs[c];
            if (L == 0 || freq <= 0.0) continue;

            dp.assign(L + 1, NEG_INF);
            prev_pos.assign(L + 1, -1);
            prev_tok.assign(L + 1, -1);
            dp[0] = 0.0;
            for (size_t i = 0; i < L; ++i) {
                double base = dp[i];
                if (base <= NEG_INF * 0.5) continue;
                if (mode == 1 && i == 0) {
                    int32_t cur = 0;
                    for (size_t j = 0; j < L; ++j) {
                        cur = t1.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t1.nodes[cur].tok_id;
                        if (pid >= 0) {
                            double cand = base + scores[pid];
                            if (cand > dp[j + 1]) {
                                dp[j + 1] = cand;
                                prev_pos[j + 1] = 0;
                                prev_tok[j + 1] = pid;
                            }
                        }
                    }
                } else {
                    double fb = base + UNK_BYTE_SCORE;
                    if (fb > dp[i + 1]) {
                        dp[i + 1] = fb;
                        prev_pos[i + 1] = static_cast<int32_t>(i);
                        prev_tok[i + 1] = -1;
                    }
                    int32_t cur = 0;
                    for (size_t j = i; j < L; ++j) {
                        cur = t0.step(cur, w[j]);
                        if (cur < 0) break;
                        int32_t pid = t0.nodes[cur].tok_id;
                        if (pid >= 0) {
                            double cand = base + scores[pid];
                            if (cand > dp[j + 1]) {
                                dp[j + 1] = cand;
                                prev_pos[j + 1] = static_cast<int32_t>(i);
                                prev_tok[j + 1] = pid;
                            }
                        }
                    }
                }
            }
            if (dp[L] <= NEG_INF * 0.5) continue;
            int32_t p = static_cast<int32_t>(L);
            while (p > 0) {
                int32_t tid = prev_tok[p];
                if (tid >= 0) vit_cnt[tid] += freq;
                p = prev_pos[p];
            }
        }

        // Compute pruning loss for every active non-pinned piece
        std::vector<std::pair<double, int32_t>> cand_prune;
        cand_prune.reserve(cur_active);
        int32_t n_pinned = 0;
        for (int32_t p = 0; p < n_pieces; ++p) {
            if (!active[p]) continue;
            if (piece_pinned[p]) {
                n_pinned += 1;
                continue;
            }
            double vc = vit_cnt[p];
            if (vc <= 0.0) {
                cand_prune.push_back({-1.0, p});
                continue;
            }
            const uint8_t* pb = piece_bytes + piece_offs[p];
            size_t pL = static_cast<size_t>(piece_offs[p + 1] - piece_offs[p]);
            bool is_ws = (mode == 1 && piece_kind[p] == 1);
            double alt = viterbi_alt_score(t0, t1, pb, pL, p, is_ws);
            if (alt <= NEG_INF * 0.5) {
                // Only happens if an accented word-start has no single-char Band 2 fallback: approximate via raw bytes
                alt = static_cast<double>(pL) * UNK_BYTE_SCORE;
            }
            double loss = vc * (scores[p] - alt);
            cand_prune.push_back({loss, p});
        }

        int32_t next_target = std::max(target_size, static_cast<int32_t>(cur_active * shrink_factor));
        if (next_target < n_pinned) next_target = n_pinned;
        int32_t to_drop = cur_active - next_target;
        if (to_drop <= 0 || cand_prune.empty()) break;

        // Drop lowest-loss pieces (including all zero-usage pieces up to to_drop)
        std::sort(cand_prune.begin(), cand_prune.end());
        int32_t dropped = 0;
        for (const auto& kv : cand_prune) {
            if (dropped >= to_drop) break;
            active[kv.second] = 0;
            dropped += 1;
        }
        if (dropped == 0) break;
    }

    // Final EM polish on the surviving vocabulary
    rebuild_tries(t0, t1);
    for (int32_t it = 0; it < final_em_iters; ++it) {
        run_em_step(t0, t1);
    }
    return count_active();
}

}  // extern "C"
