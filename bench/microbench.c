/* bench/microbench.c — time one matmul call per shape
 * build: make bench-micro  (runs ./bench/bench-micro), or:
 *   gcc -O3 -march=native -fopenmp -Iinclude -o bench/bench-micro
 *       bench/microbench.c src/model.c -lm
 * run: ./bench/bench-micro model.bin
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/types.h>
#include "model.h"

double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void matmul(float* xout, float* x, float* w, int n, int d);

static void bench(const char* name, int n, int d) {
    float* x = calloc(n, sizeof(float));
    float* y = calloc(d, sizeof(float));
    float* w = calloc((size_t)n * d, sizeof(float));
    if (!x || !y || !w) {
        printf("%-7s out of memory\n", name);
        free(x); free(y); free(w);
        return;
    }

    matmul(y, x, w, n, d); // warmup

    int reps = 10;
    double t0 = now_s();
    for (int i = 0; i < reps; i++) matmul(y, x, w, n, d);
    double sec = (now_s() - t0) / reps;

    printf("%-7s n=%d d=%d: %6.2f ms  %6.1f GFLOPS  %6.1f GB/s\n",
           name, n, d, sec * 1e3,
           2.0 * n * d / sec / 1e9,
           ((double)n * d + n + d) * sizeof(float) / sec / 1e9);

    free(x); free(y); free(w);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s model.bin\n", argv[0]);
        return 1;
    }
    FILE* f = fopen(argv[1], "rb");
    if (!f) return 1;
    Config p;
    if (fread(&p, sizeof(Config), 1, f) != 1) return 1;
    fclose(f);
    p.vocab_size = abs(p.vocab_size);

    int kv_dim = p.dim * p.n_kv_heads / p.n_heads;
    bench("q/o",    p.dim, p.dim);
    bench("k/v",    p.dim, kv_dim);
    bench("gateup", p.dim, p.hidden_dim);
    bench("down",   p.hidden_dim, p.dim);
    bench("cls",    p.dim, p.vocab_size);
    return 0;
}
