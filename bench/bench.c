/* bench/bench.c — minimal end-to-end benchmark
 * build: make bench   (runs ./bench/bench)
 * run:   OMP_NUM_THREADS=8 ./bench/bench model.bin tokenizer.bin "prompt" 64
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/types.h>
#include "model.h"
#include "sample.h"
#include "tokenizer.h"

double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void build_transformer(Transformer* t, char* path);
void free_transformer(Transformer* t);
void build_tokenizer(Tokenizer* t, char* path, int vocab_size);
void encode(Tokenizer* t, char* text, int8_t bos, int8_t eos, int* tokens, int* n_tokens);
void build_sampler(Sampler* s, int vocab, float temp, float topp, unsigned long long seed);
int sample(Sampler* s, float* logits);
void free_sampler(Sampler* s);

int main(int argc, char** argv) {
    if (argc < 5) {
        printf("usage: %s model.bin tokenizer.bin \"prompt\" n_gen\n", argv[0]);
        return 1;
    }
    int n_gen = atoi(argv[4]);
    if (n_gen < 2) return 1;

    Transformer t;
    build_transformer(&t, argv[1]);

    Tokenizer tok;
    build_tokenizer(&tok, argv[2], t.config.vocab_size);

    Sampler s;
    build_sampler(&s, t.config.vocab_size, 0.0f, 1.0f, 42); // greedy

    int* ptok = malloc((strlen(argv[3]) + 8) * sizeof(int));
    int n_prompt = 0;
    encode(&tok, argv[3], 1, 0, ptok, &n_prompt);

    // warmup (ignore timing)
    int next = 0;
    for (int i = 0; i < n_prompt; i++) forward(&t, ptok[i], i, NULL);
    next = sample(&s, t.state.logits);
    for (int g = 1; g < n_gen; g++) {
        forward(&t, next, n_prompt + g - 1, NULL);
        next = sample(&s, t.state.logits);
    }

    // timed run
#ifdef PROFILE
    ForwardProfile prof;
    reset_forward_profile(&prof);
    ForwardProfile *fprof = &prof;
#else
    ForwardProfile *fprof = NULL;
#endif
    double t0 = now_s();
    for (int i = 0; i < n_prompt; i++) forward(&t, ptok[i], i, fprof);
    double t1 = now_s();
    next = sample(&s, t.state.logits);
    double t2 = now_s();
    for (int g = 1; g < n_gen; g++) {
        forward(&t, next, n_prompt + g - 1, fprof);
        next = sample(&s, t.state.logits);
    }
    double t3 = now_s();

    printf("prompt_tokens = %d\n", n_prompt);
    printf("TTFT          = %.2f ms\n", (t2 - t0) * 1000);
    printf("prefill       = %.1f tok/s\n", n_prompt / (t1 - t0));
    printf("decode        = %.1f tok/s\n", (n_gen - 1) / (t3 - t2));
    printf("TPOT          = %.2f ms/token\n", (t3 - t2) * 1000 / (n_gen - 1));
    printf("e2e           = %.2f ms\n", (t3 - t0) * 1e3);
    printf("output tok/s  = %.1f tok/s\n", n_gen / (t3 - t0));
    printf("total tok/s   = %.1f tok/s\n", (n_prompt + n_gen) / (t3 - t0));
#ifdef PROFILE
    print_forward_profile(&prof, n_prompt + n_gen - 1);
#endif

    free(ptok);
    free_sampler(&s);
    free_transformer(&t);
    return 0;
}
