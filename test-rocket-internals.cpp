// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 The ggml-rocket authors
/*
 * test-rocket-internals.cpp — host-only gate for the backend's internal contracts that no
 * device run can see: the FA dump's file handling, the MB-budget parser, the weight cache's
 * identity, the MoE residency ledger across two live backends, the resident-weight budget
 * each residency variable sets at init, the H60 table's one-time
 * build under concurrent first use, and the device-route circuit breaker.
 *
 * It includes ggml-rocket.cpp directly, so every `static` helper is in reach without a test
 * seam in the shipped backend, and links ggml, ggml-cpu and rocketnpu in place of the
 * ggml-rocket library. Nothing here opens the NPU, so it runs on any host, CI included.
 */
#include "ggml-rocket.cpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <fcntl.h>

static int g_fails = 0;
#define CHECK(cond, what) do {                                              \
        const bool ok_ = (cond);                                            \
        printf("  [%s] %s\n", ok_ ? "PASS" : "FAIL", what);                 \
        if (!ok_) g_fails++;                                                \
    } while (0)

// ---------------------------------------------------------------------------
// FA dump: a planted symlink at the next name is refused, and its target is untouched.
static void test_fadump(void) {
    printf("-- FA dump file handling\n");
    char tmpl[] = "/tmp/rk_fadump_test_XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (!dir) { CHECK(false, "mkdtemp"); return; }
    const std::string victim = std::string(dir) + "/victim";
    { FILE * f = fopen(victim.c_str(), "w"); fputs("keep", f); fclose(f); }

    const long op = 7;
    char name[128];
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_q.f16", dir, op, (int)getpid());
    CHECK(symlink(victim.c_str(), name) == 0, "plant a symlink at the dump's next name");

    const int dfd = rocket_fadump_open_dir(dir);
    CHECK(dfd >= 0, "open the dump directory");
    const char payload[16] = "model-data-here";
    CHECK(!rocket_fadump_write(dfd, dir, op, "q", payload, sizeof payload),
          "a write to the planted name is refused");
    struct stat st;
    CHECK(stat(victim.c_str(), &st) == 0 && st.st_size == 4, "the symlink's target is untouched");
    CHECK(rocket_fadump_write(dfd, dir, op, "k", payload, sizeof payload), "a fresh name is written");
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_k.f16", dir, op, (int)getpid());
    CHECK(stat(name, &st) == 0 && (st.st_mode & 0777) == 0600 && st.st_size == (off_t)sizeof payload,
          "the dump is a mode-0600 regular file of the full size");
    CHECK(!rocket_fadump_write(dfd, dir, op, "k", payload, sizeof payload),
          "an existing dump is never replaced");
    close(dfd);

    // The directory itself may not be a planted link.
    const std::string dlink = std::string(dir) + "/dirlink";
    CHECK(symlink(dir, dlink.c_str()) == 0, "plant a symlink to a directory");
    const int bad = rocket_fadump_open_dir(dlink.c_str());
    CHECK(bad < 0, "a symlinked dump directory is refused");
    if (bad >= 0) close(bad);

    unlink(dlink.c_str());
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_q.f16", dir, op, (int)getpid()); unlink(name);
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_k.f16", dir, op, (int)getpid()); unlink(name);
    unlink(victim.c_str());
    rmdir(dir);
}

// ---------------------------------------------------------------------------
// The MB parser: whole numbers only, auto is the caller's, the cap holds.
static void test_parser(void) {
    printf("-- MB budget parser\n");
    size_t b = 12345;
    struct { const char * in; bool ok; size_t want; } cases[] = {
        { "0",      true,  0 },
        { "1",      true,  (size_t)1 << 20 },
        { " 128 ",  true,  (size_t)128 << 20 },
        { "",       false, 0 },
        { "   ",    false, 0 },
        { "-1",     false, 0 },
        { "128junk",false, 0 },
        { "1e3",    false, 0 },
        { "auto",   false, 0 },
        { " auto ", false, 0 },
        { "99999999999999999999999", false, 0 },   // past strtoll: ERANGE
    };
    for (const auto & c : cases) {
        b = 12345;
        const bool ok = rocket_parse_mb_budget("TEST_KNOB", c.in, &b);
        char what[96];
        snprintf(what, sizeof what, "\"%s\" -> %s", c.in, c.ok ? "accepted" : "refused, default kept");
        CHECK(ok == c.ok && (ok ? b == c.want : b == 12345), what);
    }
    b = 0;
    CHECK(rocket_parse_mb_budget("TEST_KNOB", "9223372036854775807", &b) && b == ((size_t)(1ULL << 40) << 20),
          "the largest strtoll value is capped, not wrapped");
}

// ---------------------------------------------------------------------------
// Weight identity: the scheduler-copy grammar, duplicate names, changed contents.
static void test_weight_key(void) {
    printf("-- weight cache identity\n");
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 8 * 4096 * 4, NULL, false };
    ggml_context * ctx = ggml_init(ip);
    auto mk = [&](const char * name, float fill) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_set_name(t, name);
        float * d = (float *)t->data;
        for (int i = 0; i < 64 * 16; i++) d[i] = fill + 0.001f * (float)i;
        return t;
    };
    ggml_tensor * a = mk("a#shared#0", 1.0f);
    ggml_tensor * b = mk("b#shared#1", 1.0f);
    CHECK(rocket_weight_key(a) != rocket_weight_key(b),
          "a model's own '#' names are not stripped: a#shared#0 and b#shared#1 stay two weights");
    CHECK(rocket_weight_key(a).rfind("a#shared#0@", 0) == 0, "a model name keeps every '#'");

    ggml_tensor * orig = mk("blk.0.attn_q.weight", 2.0f);
    ggml_tensor * copy = mk("ROCKET#blk.0.attn_q.weight#0", 2.0f);
    CHECK(rocket_weight_key(orig) == rocket_weight_key(copy),
          "a scheduler copy of identical bytes maps to its original's key");
    ggml_tensor * trunc = mk("ROCKET#blk.0.attn_q.weight", 2.0f);   // suffix lost to GGML_MAX_NAME
    CHECK(rocket_weight_key(trunc) == rocket_weight_key(orig), "a copy name truncated before its index");

    ggml_tensor * same = mk("blk.0.attn_q.weight", 3.0f);
    CHECK(rocket_weight_key(same) != rocket_weight_key(orig),
          "same name, same shape, different bytes -> two keys (a reload, a second model)");
    const std::string before = rocket_weight_key(orig);
    CHECK(rocket_weight_key(orig) == before, "an unchanged weight keeps its key across calls");
    ((float *)orig->data)[0] += 1.0f;
    CHECK(rocket_weight_key(orig) != before, "a leaf whose contents change gets a new key");

    ggml_tensor * leaf = mk("leaf_12", 1.0f);
    CHECK(rocket_weight_key(leaf).empty(), "a ggml auto-name stays uncacheable");
    ggml_free(ctx);

    ggml_init_params np = { 4 * ggml_tensor_overhead(), NULL, true };
    ggml_context * nctx = ggml_init(np);
    ggml_tensor * nd = ggml_new_tensor_2d(nctx, GGML_TYPE_F32, 64, 16);
    ggml_set_name(nd, "blk.3.ffn_up.weight");
    CHECK(rocket_weight_key(nd) == "blk.3.ffn_up.weight", "a tensor with no data keys on its name");
    ggml_free(nctx);
}

// ---------------------------------------------------------------------------
// The MoE ledger across two live backends. Runs in a child: the ledger's budget is frozen
// for the life of the process at its first admission.
static int test_moe_ledger_child(void) {
    printf("-- MoE residency ledger, two live backends\n");
    // One big stack's copy (codes+scales ~34.6 MB, source ~35.7 MB) fits 80 MB; two do not.
    setenv("ROCKET_MOE_CACHE_MB", "80", 1);
    const int64_t BK = 2048, BN = 2048, BE = 8, G = 128;
    const size_t  bsrc = (size_t)BN * BK * 34 / 32;              // one Q8_0 expert's bytes
    const size_t  bcodes = (size_t)BE * ((size_t)BN * BK + (size_t)BN * (BK / G) * sizeof(float));
    // A small stack, ~8.8 MB a copy, for the different-key case.
    const int64_t SK = 1024, SN = 1024, SE = 4;
    const size_t  ssrc = (size_t)SN * SK * 34 / 32;
    const size_t  scodes = (size_t)SE * ((size_t)SN * SK + (size_t)SN * (SK / G) * sizeof(float));

    rk_moe_preflight_open(5);                    // backend A
    rk_moe_preflight_open(5);                    // backend B
    std::unordered_map<std::string, int> claims_a, claims_b;

    CHECK(rk_moe_preflight_admit("big", BK, BN, BE, (int)G, bsrc, nullptr, 0),
          "the pre-flight admits one copy of the big stack");
    const size_t ram0 = g_moe_pf.ram_used, src0 = g_moe_pf.src_used;
    CHECK(ram0 == bcodes && src0 == (size_t)BE * bsrc, "the first copy is charged codes and source");

    claims_a["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_a["big"] == RK_MOE_CLAIMED && g_moe_pf.ram_used == ram0,
          "backend A takes the pre-flight's copy without a second charge");
    claims_b["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_b["big"] == RK_MOE_REFUSED && g_moe_pf.ram_used == ram0,
          "backend B's second copy does not fit and is refused, not admitted past the budget");

    // Different keys: B places the small stack while A is live.
    CHECK(rk_moe_preflight_admit("small", SK, SN, SE, (int)G, ssrc, nullptr, 0),
          "the pre-flight admits the small stack");
    claims_b["small"] = rk_moe_preflight_claim("small");
    CHECK(claims_b["small"] == RK_MOE_CLAIMED, "backend B claims the small stack");
    const size_t ram1 = g_moe_pf.ram_used, src1 = g_moe_pf.src_used;
    CHECK(ram1 == bcodes + scodes && src1 == (size_t)BE * bsrc + (size_t)SE * ssrc,
          "both stacks are charged once");

    // A is freed while B lives: A's copy of the big stack goes back to the ledger.
    rk_moe_preflight_close(claims_a);
    CHECK(g_moe_pf.ram_used == scodes && g_moe_pf.src_used == (size_t)SE * ssrc,
          "freeing backend A returns its copy while backend B is still live");
    CHECK(g_moe_pf.live == 1, "one backend remains live");

    // A third backend on the same model now finds the big stack's copy free and re-charges it.
    rk_moe_preflight_open(5);
    std::unordered_map<std::string, int> claims_c;
    claims_c["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_c["big"] == RK_MOE_CLAIMED && g_moe_pf.ram_used == scodes + bcodes
              && g_moe_pf.src_used == (size_t)SE * ssrc + (size_t)BE * bsrc,
          "a later backend's copy is charged again, codes and source");
    bool admitted = false;
    CHECK(rk_moe_preflight_decided("big", &admitted) && admitted,
          "the placement decision itself is unchanged by claims and releases");

    rk_moe_preflight_close(claims_b);
    rk_moe_preflight_close(claims_c);
    CHECK(g_moe_pf.ram_used == 0 && g_moe_pf.src_used == 0 && g_moe_pf.iova_used == 0
              && g_moe_pf.live == 0,
          "every claimed copy is returned when the last backend is freed");
    return g_fails;
}

static void test_moe_ledger(void) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { const int f = test_moe_ledger_child(); fflush(stdout); _exit(f ? 1 : 0); }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        printf("  [FAIL] the MoE ledger child failed\n");
        g_fails++;
    }
}

// ---------------------------------------------------------------------------
// The resident-weight budget at init: the variable that turned residency on sizes it, and only
// an accepted ROCKET_CACHE_MB overrides it. One child per case, because the on/off readers
// cache the environment for the life of the process.
static const size_t BUDGET_AUTO = SIZE_MAX;   // want_mb marker: the auto branch ran
struct budget_case { const char * cache_mb, * f16, * quant; size_t want_mb; const char * what; };

static int test_init_budget_child(const budget_case & c) {
    const char * names[] = { "ROCKET_CACHE_MB", "ROCKET_F16_RESIDENT", "ROCKET_QUANT_RESIDENT",
                             "ROCKET_QUANT_RESIDENT_RESERVE_MB" };
    for (const char * n : names) unsetenv(n);
    if (c.cache_mb) setenv("ROCKET_CACHE_MB", c.cache_mb, 1);
    if (c.f16)      setenv("ROCKET_F16_RESIDENT", c.f16, 1);
    if (c.quant)    setenv("ROCKET_QUANT_RESIDENT", c.quant, 1);
    ggml_backend_t be = ggml_backend_rocket_init();
    const auto * ctx = (const ggml_backend_rocket_context *)be->context;
    if (c.want_mb == BUDGET_AUTO)
        CHECK(ctx->resident_floor_bytes == rocket_auto_budget_reserve(), c.what);
    else
        CHECK(ctx->cache_budget == c.want_mb << 20, c.what);
    ggml_backend_free(be);
    return g_fails;
}

static void test_init_budget(void) {
    printf("-- resident-weight budget at init\n");
    const budget_case cases[] = {
        { nullptr, nullptr, nullptr, 2048, "with nothing set the budget is the 2 GB default" },
        { nullptr, "1",     nullptr, 2048, "ROCKET_F16_RESIDENT=1 keeps the default budget" },
        { nullptr, "",      "3000",  3000, "an empty ROCKET_F16_RESIDENT leaves ROCKET_QUANT_RESIDENT's budget" },
        { nullptr, "0",     "3000",  3000, "ROCKET_F16_RESIDENT=0 leaves ROCKET_QUANT_RESIDENT's budget" },
        { nullptr, "",      "auto",  BUDGET_AUTO,
          "an empty ROCKET_F16_RESIDENT leaves ROCKET_QUANT_RESIDENT=auto's budget and floor" },
        { nullptr, "3000",  "5000",  3000, "ROCKET_F16_RESIDENT's budget wins when both are on" },
        { "",      "3000",  nullptr, 3000, "an empty ROCKET_CACHE_MB does not override the residency budget" },
        { "abc",   "3000",  nullptr, 3000, "a refused ROCKET_CACHE_MB does not override the residency budget" },
        { "4096",  "3000",  nullptr, 4096, "an accepted ROCKET_CACHE_MB overrides the residency budget" },
    };
    for (const auto & c : cases) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) { const int f = test_init_budget_child(c); fflush(stdout); _exit(f ? 1 : 0); }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) g_fails++;
    }
}

// ---------------------------------------------------------------------------
// H60: concurrent first callers all see the finished table.
static void test_h60(void) {
    printf("-- H60 one-time build under concurrent first use\n");
    std::vector<std::thread> th;
    for (int i = 0; i < 8; i++) th.emplace_back([] { rk_build_H60(); });
    for (auto & t : th) t.join();
    bool hadamard = true;
    for (int i = 0; i < 60 && hadamard; i++)
        for (int j = 0; j < 60; j++) {
            double d = 0.0;
            for (int k = 0; k < 60; k++) d += (double)g_H60[i][k] * (double)g_H60[j][k];
            if (fabs(d - (i == j ? 60.0 : 0.0)) > 1e-9) { hadamard = false; break; }
        }
    CHECK(hadamard, "H60 * H60^T == 60 I after eight concurrent first calls");
}

// ---------------------------------------------------------------------------
// The circuit breaker: transient failures cost a retry, persistent ones are bypassed.
static void test_breaker(void) {
    printf("-- device-route circuit breaker\n");
    rk_breaker b;
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    CHECK(rk_breaker_allow(b), "two failures leave the route in use");
    rk_breaker_note(b, 0, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    CHECK(rk_breaker_allow(b), "a success in between resets the count");
    rk_breaker_note(b, ROCKET_E_TILING, "test");
    rk_breaker_note(b, ROCKET_E_UNSUPPORTED, "test");
    rk_breaker_note(b, ROCKET_E_RANGE, "test");
    CHECK(rk_breaker_allow(b), "structural declines and range verdicts do not count");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");       // third consecutive device failure
    int skipped = 0;
    while (!rk_breaker_allow(b)) skipped++;
    CHECK(skipped == 64, "three consecutive failures bypass the route for 64 calls, then probe");
    rk_breaker_note(b, -1, "test");                    // the probe fails
    skipped = 0;
    while (!rk_breaker_allow(b)) skipped++;
    CHECK(skipped == 128, "a failed probe reopens for twice as long");
    rk_breaker_note(b, 0, "test");                     // the probe succeeds
    CHECK(rk_breaker_allow(b) && rk_breaker_allow(b), "a successful probe closes the breaker");
}

// A whole MUL_MAT_ID through the handler under ROCKET_MOE_SPLIT=1: the warm-up op and the op
// after it. Neither puts an expert on the NPU -- the first because it is counting, the second
// because no expert this small clears the default work floor -- so every row comes from the
// cold pool, three workers wide, and must match the reference row for row. In a child,
// because the knobs are read once per process.
static int test_moe_split_child(int ne11) {
    setenv("ROCKET_MOE_SPLIT", "1", 1);
    setenv("ROCKET_MOE_SPLIT_THREADS", "3", 1);
    setenv("ROCKET_MOE_SPLIT_WARMUP", "1", 1);
    unsetenv("ROCKET_MOE_MIN_WORK");
    ggml_cpu_init();
    const int64_t K = 256, N = 64, E = 8, U = 2, T = 40;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * 1024 * 1024, NULL, false };
    ggml_context * g = ggml_init(ip);
    ggml_tensor * as  = ggml_new_tensor_3d(g, GGML_TYPE_Q4_K, K, N, E);
    ggml_tensor * b   = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, ne11, T);
    ggml_tensor * ids = ggml_new_tensor_2d(g, GGML_TYPE_I32, U, T);
    ggml_set_name(as, "blk.0.ffn_up_exps.weight");
    ggml_tensor * dst = ggml_mul_mat_id(g, as, b, ids);
    uint32_t seed = 777;
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f; };
    std::vector<float> W((size_t)N * K * E);
    for (auto & v : W) v = rnd();
    ggml_quantize_chunk(GGML_TYPE_Q4_K, W.data(), as->data, 0, N * E, K, nullptr);
    for (int64_t i = 0; i < ggml_nelements(b); i++) ((float *)b->data)[i] = rnd();
    for (int64_t t = 0; t < T; t++) {            // two distinct experts a token, skewed to 0..3
        const int32_t x0 = (int32_t)(t % 4), x1 = (int32_t)(4 + (t * 7) % 4);
        ((int32_t *)ids->data)[t * U + 0] = x0;
        ((int32_t *)ids->data)[t * U + 1] = x1;
    }
    std::vector<float> ref((size_t)N * U * T);
    for (int64_t t = 0; t < T; t++)
        for (int64_t u = 0; u < U; u++) {
            const int32_t x = ((int32_t *)ids->data)[t * U + u];
            const float * brow = (const float *)((const char *)b->data + t * b->nb[2] + (u % ne11) * b->nb[1]);
            rocket_cpu_matmul_slice(brow, (const char *)as->data + x * as->nb[2], GGML_TYPE_Q4_K,
                                    ref.data() + ((size_t)t * U + u) * N, 1, N, K);
        }
    ggml_backend_t be = ggml_backend_rocket_init();
    auto * ctx = (ggml_backend_rocket_context *)be->context;
    for (int pass = 0; pass < 2; pass++) {
        for (int64_t i = 0; i < ggml_nelements(dst); i++) ((float *)dst->data)[i] = NAN;
        const int rc = ggml_backend_rocket_mul_mat_id(ctx, dst);
        bool all = true;
        for (int64_t i = 0; i < ggml_nelements(dst); i++) all = all && std::isfinite(((float *)dst->data)[i]);
        const double c = rocket_cosine_f32((const float *)dst->data, ref.data(), ref.size());
        char what[128];
        snprintf(what, sizeof what, "ne11=%d op %d: every dst row written by the cold pool, cos %.5f vs the reference",
                 ne11, pass + 1, c);
        CHECK(rc == 0 && all && c > 0.999, what);
    }
    const auto & st = ctx->moe_split[rocket_weight_key(as)];
    CHECK(st.ranked && st.calls == 2 && st.rows[0] == 20 && st.n_hot == 0,
          "the stack is counted and ranked, and no expert under the work floor went hot");
    CHECK(ctx->moe_split_npu_experts == 0 && ctx->moe_split_cpu_experts == 16
          && ctx->moe_split_cpu_rows == 2 * U * T && ctx->moe_n_resident == 0,
          "nothing was ingested or dispatched to the NPU");
    ggml_backend_free(be);
    ggml_free(g);
    return g_fails;
}

// ROCKET_MOE_TIER over a real file mapping: a stack mmapped from a file at an unaligned offset,
// a 1 MB RAM tier that holds one of its eight experts, a prefill op that counts (every expert
// read from the file), a prefill op after the ranking (one from RAM, the rest from the file),
// and a decode op the tier must also claim. Every op must match the reference.
static int test_moe_tier_child(void) {
    setenv("ROCKET_MOE_TIER", "1", 1);
    setenv("ROCKET_MOE_RAM_MB", "1", 1);
    setenv("ROCKET_MOE_SPLIT_THREADS", "3", 1);
    unsetenv("ROCKET_MOE_SPLIT");
    unsetenv("ROCKET_MOE_CACHE_MB");
    ggml_cpu_init();
    const int64_t K = 2048, N = 512, E = 8, U = 2;
    const size_t row = ggml_row_size(GGML_TYPE_Q4_K, K), per = row * (size_t)N;
    std::vector<float> W((size_t)N * K * E);
    uint32_t seed = 4242;
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f; };
    for (auto & v : W) v = rnd();
    std::vector<uint8_t> Wq(per * (size_t)E);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, W.data(), Wq.data(), 0, N * E, K, nullptr);

    char path[] = "/tmp/rk_moe_tier_XXXXXX";
    const int wfd = mkstemp(path);
    if (wfd < 0) { CHECK(false, "mkstemp"); return g_fails; }
    const size_t HDR = 1000;                         // not page-aligned: the pread widens
    std::vector<uint8_t> hdr(HDR, 0x5a);
    CHECK(write(wfd, hdr.data(), HDR) == (ssize_t)HDR && write(wfd, Wq.data(), Wq.size()) == (ssize_t)Wq.size(),
          "write the expert file");
    close(wfd);
    const int rfd = open(path, O_RDONLY);
    const size_t flen = HDR + Wq.size();
    uint8_t * map = (uint8_t *)mmap(nullptr, flen, PROT_READ, MAP_PRIVATE, rfd, 0);
    close(rfd);
    if (map == MAP_FAILED) { CHECK(false, "mmap"); unlink(path); return g_fails; }

    std::string where;
    off_t foff = -1;
    CHECK(rk_file_extent(map + HDR, &where, &foff) && where == path && foff == (off_t)HDR,
          "the mapping is traced back to its file and offset");
    std::vector<float> anon(16);
    CHECK(!rk_file_extent(anon.data(), &where, &foff), "anonymous memory has no file");

    ggml_init_params np = { 4 * ggml_tensor_overhead(), NULL, true };
    ggml_context * wctx = ggml_init(np);
    ggml_tensor * as = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, K, N, E);
    ggml_set_name(as, "blk.0.ffn_down_exps.weight");
    as->data = map + HDR;

    ggml_backend_t be = ggml_backend_rocket_init();
    auto * ctx = (ggml_backend_rocket_context *)be->context;
    const int64_t Ts[3] = { 40, 40, 1 };
    for (int pass = 0; pass < 3; pass++) {
        const int64_t T = Ts[pass];
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + 2 * 1024 * 1024, NULL, false };
        ggml_context * g = ggml_init(ip);
        ggml_tensor * b   = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * ids = ggml_new_tensor_2d(g, GGML_TYPE_I32, U, T);
        ggml_tensor * dst = ggml_mul_mat_id(g, as, b, ids);
        for (int64_t i = 0; i < ggml_nelements(b); i++) ((float *)b->data)[i] = rnd();
        for (int64_t t = 0; t < T; t++) {           // expert 0 the most routed
            ((int32_t *)ids->data)[t * U + 0] = 0;
            ((int32_t *)ids->data)[t * U + 1] = (int32_t)(1 + (t + pass) % (E - 1));
        }
        if (pass == 2)
            CHECK(ggml_backend_rocket_device_supports_op_impl(nullptr, dst),
                  "the tier claims a one-token decode op");
        std::vector<float> ref((size_t)N * U * T);
        for (int64_t t = 0; t < T; t++)
            for (int64_t u = 0; u < U; u++) {
                const int32_t x = ((int32_t *)ids->data)[t * U + u];
                rocket_cpu_matmul_slice((const float *)((const char *)b->data + t * b->nb[2]),
                                        Wq.data() + (size_t)x * per, GGML_TYPE_Q4_K,
                                        ref.data() + ((size_t)t * U + u) * N, 1, N, K);
            }
        for (int64_t i = 0; i < ggml_nelements(dst); i++) ((float *)dst->data)[i] = NAN;
        const long long r0 = ctx->moe_tier_reads.load(), h0 = ctx->moe_tier_ram_hits.load();
        const int rc = ggml_backend_rocket_mul_mat_id(ctx, dst);
        bool all = true;
        for (int64_t i = 0; i < ggml_nelements(dst); i++) all = all && std::isfinite(((float *)dst->data)[i]);
        const double c = rocket_cosine_f32((const float *)dst->data, ref.data(), ref.size());
        const long long reads = ctx->moe_tier_reads.load() - r0, hits = ctx->moe_tier_ram_hits.load() - h0;
        char what[160];
        snprintf(what, sizeof what, "tier op %d (T=%lld): %lld from RAM, %lld read from the file, cos %.5f",
                 pass + 1, (long long)T, hits, reads, c);
        const bool route_ok = pass == 0 ? (hits == 0 && reads == E) : (hits == 1 && reads >= 1);
        CHECK(rc == 0 && all && c > 0.999 && route_ok, what);
        ggml_free(g);
    }
    const auto & st = ctx->moe_split[rocket_weight_key(as)];
    CHECK(st.fd >= 0 && st.n_ram_hot == 1 && st.ram_hot[0] && st.n_hot == 0,
          "the most-routed expert is the RAM tier, and nothing is NPU-resident without ROCKET_MOE_CACHE_MB");
    CHECK(ctx->moe_tier_read_bytes.load() == ctx->moe_tier_reads.load() * (long long)per,
          "each disk read is exactly one expert's payload");
    ggml_backend_free(be);
    munmap(map, flen);
    ggml_free(wctx);
    unlink(path);
    return g_fails;
}

// ---------------------------------------------------------------------------
// ROCKET_MOE_SPLIT: the hot-set ranking, the budget quota, the CPU side's numerics against the
// fp64 reference, and a whole warm-up op through the handler -- which runs every expert on
// the CPU pool, so it needs no NPU.
static void test_moe_split(void) {
    printf("-- MoE split-expert route\n");
    CHECK(rk_moe_split_quota(0.5, 128) == 64, "half the budget's share makes half the experts eligible");
    CHECK(rk_moe_split_quota(1.7, 128) == 128, "a budget over the demand caps at every expert");
    CHECK(rk_moe_split_quota(0.0, 128) == 0 && rk_moe_split_quota(0.004, 128) == 0,
          "no budget, no hot experts (floor, so quotas sum under the budget)");

    // 6 experts of [K=64, N=64] (4096 MACs a row), counted over 2 ops, floor 2.5 rows a op.
    const std::vector<uint64_t> rows = { 10, 0, 40, 4, 40, 7 };
    long n_hot = -1;
    std::vector<uint8_t> hot = rk_moe_split_rank(rows, 2, 64, 64, 3, (int64_t)(2.5 * 4096), &n_hot);
    CHECK(n_hot == 3 && hot[2] && hot[4] && hot[0] && !hot[5] && !hot[3] && !hot[1],
          "the quota goes to the most-routed experts, ties in index order");
    hot = rk_moe_split_rank(rows, 2, 64, 64, 6, (int64_t)(2.5 * 4096), &n_hot);
    CHECK(n_hot == 4 && !hot[3] && !hot[1],
          "an expert whose mean rows miss the work floor is never hot, whatever the quota");

    // The CPU side against the fp64 dequant reference, on the types the target MoEs ship in.
    const int64_t K = 512, N = 96, M = 7;
    std::vector<float> W((size_t)N * K), A((size_t)M * K), C((size_t)M * N), R((size_t)M * N);
    uint32_t seed = 12345;
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f; };
    for (auto & v : W) v = rnd();
    for (auto & v : A) v = rnd();
    ggml_cpu_init();
    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0 };
    for (ggml_type t : types) {
        const size_t row = ggml_row_size(t, K);
        std::vector<uint8_t> Wq(row * (size_t)N), q;
        ggml_quantize_chunk(t, W.data(), Wq.data(), 0, N, K, nullptr);
        const bool ok = rk_moe_cpu_type_ok(t)
                    && rk_moe_cpu_expert(Wq.data(), row, t, K, N, A.data(), M, C.data(), q);
        rocket_cpu_matmul_slice(A.data(), Wq.data(), t, R.data(), M, N, K);
        const double c = rocket_cosine_f32(C.data(), R.data(), C.size());
        char what[96];
        snprintf(what, sizeof what, "%s: the CPU side matches the fp64 reference (cos %.5f)",
                 ggml_type_name(t), c);
        CHECK(ok && c > 0.999, what);
    }
    for (int ne11 = 1; ne11 <= 2; ne11++) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) { const int f = test_moe_split_child(ne11); fflush(stdout); _exit(f ? 1 : 0); }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            printf("  [FAIL] the split-route handler child (ne11=%d) failed\n", ne11);
            g_fails++;
        }
    }
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { const int f = test_moe_tier_child(); fflush(stdout); _exit(f ? 1 : 0); }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        printf("  [FAIL] the NVMe-tier child failed\n");
        g_fails++;
    }
}

int main(void) {
    test_fadump();
    test_parser();
    test_weight_key();
    test_moe_ledger();
    test_init_budget();
    test_h60();
    test_breaker();
    test_moe_split();
    printf("%s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
