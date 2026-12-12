/* The NEON activation quantizer must give the scalar reference's exact bytes.
 *   cc -O3 -mcpu=apple-m1 -I../../c qact_test.c -o qact_test && ./qact_test
 * Exits 1 on any mismatch. Also prints the speed of both. */
#include <stdio.h>
#include <time.h>
#include "ggml_quants.h"
#define N (4 * 8192)
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int8_t q1[N], q2[N]; static float d1[N / 32], d2[N / 32]; static int32_t s1[N / 16], s2[N / 16]; static float x[N];
int main(void) {
    unsigned bad = 0; srand(1);
    for (int trial = 0; trial < 2000; trial++) {
        for (int i = 0; i < N; i++) x[i] = (rand() / (float)RAND_MAX - 0.5f) * powf(10.f, (float)(rand() % 9 - 4));
        if (trial % 7 == 0) for (int i = 0; i < 64; i++) x[rand() % N] = 0.f;   /* scattered zeros */
        if (trial % 11 == 0) for (int i = 0; i < 32; i++) x[i] = 0.f;          /* an all-zero block */
        if (trial % 13 == 0) for (int i = 32; i < 64; i++) x[i] = (float)(i - 48) * 0.5f; /* exact .5 ties */
        gq_quant_act_ref(x, N, q1, d1, s1); gq_quant_act(x, N, q2, d2, s2);
        if (memcmp(q1, q2, N) || memcmp(d1, d2, sizeof d1) || memcmp(s1, s2, sizeof s1)) bad++;
    }
    double t = now_us(); for (int r = 0; r < 200; r++) gq_quant_act_ref(x, N, q1, d1, s1); double tr = (now_us() - t) / 200;
    t = now_us(); for (int r = 0; r < 200; r++) gq_quant_act(x, N, q2, d2, s2); double tn = (now_us() - t) / 200;
    printf("%s: %u of 2000 trials differ | reference %.1f us, fast path %.1f us (4 x 8192)\n", bad ? "FAIL" : "ok", bad, tr, tn);
    return bad != 0;
}
