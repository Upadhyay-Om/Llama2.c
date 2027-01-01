#ifndef MODEL_H
#define MODEL_H

#include <sys/types.h>

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} Config;

typedef struct {
    float* token_embedding_table; // (V,D)
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
   // dim(D) == n_heads * head_size
    float* wq; // (L, D, D)
    float* wk; // (L, D, Dkv)
    float* wv; // (L, D, Dkv)
    float* wo; // (L, D, D)
    // swiglu 
    float* w1; // (L,hidden_dim,D)
    float* w2; // (L,D,hidden_din)
    float* w3; // (L,hidden_dim,D)
    float* rms_final_weight; // (D)
    float* wcls;
} TransformerWeights;


typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
    // precomputed RoPE cos/sin: (seq_len, head_size / 2)
    float* rope_cos;
    float* rope_sin;
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

typedef struct
{
    double norm_s;
    double qkv_s;
    double rope_s;
    double attention_s;
    double wo_s;
    double ffn_s;
    double final_s;
} ForwardProfile;

#ifdef PROFILE
void reset_forward_profile(ForwardProfile *p);
void print_forward_profile(const ForwardProfile *p, int n_forwards);
#endif

void build_transformer(Transformer *t, char *checkpoint_path);
void free_transformer(Transformer *t);
float* forward(Transformer *transformer, int token, int pos, ForwardProfile *f);
void rmsnorm(float *o, float *x, float *weight, int size);
void softmax(float *x, int size);
void matmul(float *xout, float *x, float *w, int n, int d);

#endif
