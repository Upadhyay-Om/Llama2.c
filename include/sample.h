#ifndef SAMPLE_H
#define SAMPLE_H

typedef struct {
    float prob;
    int index;
} ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex* probindex;
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float *probabilities, int n);
int sample_mult(float *probabilities, int n, float coin);
int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin);
void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed);
void free_sampler(Sampler *sampler);
int sample(Sampler *sampler, float *logits);
unsigned int random_u32(unsigned long long *state);
float random_f32(unsigned long long *state);

#endif
