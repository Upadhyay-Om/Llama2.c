#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <sys/mman.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include "../include/model.h"

#ifdef PROFILE
double now_ms(void);

void reset_forward_profile(ForwardProfile *p) {
    if (p) {
        memset(p, 0, sizeof(*p));
    }
}

void print_forward_profile(const ForwardProfile *p, int n_forwards) {
    if (!p || n_forwards <= 0) {
        printf("forward profile: no data\n");
        return;
    }

    double total = p->norm_s + p->qkv_s + p->rope_s + p->attention_s
                 + p->wo_s + p->ffn_s + p->final_s;
    double scale_ms = 1000.0 / (double)n_forwards;
    double scale_pct = total > 0.0 ? 100.0 / total : 0.0;

    printf("forward profile (%d forwards):\n", n_forwards);
    printf("  %-10s %10s %8s\n", "stage", "ms/fwd", "% total");
    printf("  %-10s %10.4f %7.1f%%\n", "norm",      p->norm_s      * scale_ms, p->norm_s      * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "qkv",       p->qkv_s       * scale_ms, p->qkv_s       * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "rope",      p->rope_s      * scale_ms, p->rope_s      * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "attention", p->attention_s * scale_ms, p->attention_s * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "wo",        p->wo_s        * scale_ms, p->wo_s        * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "ffn",       p->ffn_s       * scale_ms, p->ffn_s       * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "final",     p->final_s     * scale_ms, p->final_s     * scale_pct);
    printf("  %-10s %10.4f %7.1f%%\n", "total",     total          * scale_ms, total > 0.0 ? 100.0 : 0.0);
}
#endif

// Precompute RoPE cos/sin for each (position, pair-in-head) once at model load.
// For pair k in a head: angle = pos * 10000^(-2k / head_size).
static void build_rope_cache(RunState* s, const Config* p) {
    int head_size = p->dim / p->n_heads;
    int half = head_size / 2;

    for (int pos = 0; pos < p->seq_len; pos++) {
        for (int k = 0; k < half; k++) {
            float freq = 1.0f / powf(10000.0f, (2.0f * k) / (float)head_size);
            float angle = (float)pos * freq;
            s->rope_cos[(size_t)pos * half + k] = cosf(angle);
            s->rope_sin[(size_t)pos * half + k] = sinf(angle);
        }
    }
}

void malloc_run_state(RunState* s,Config* p){
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int rope_half = (p->dim / p->n_heads) / 2;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));

    s->q = calloc(p->dim, sizeof(float));
    s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->rope_cos = calloc((size_t)p->seq_len * rope_half, sizeof(float));
    s->rope_sin = calloc((size_t)p->seq_len * rope_half, sizeof(float));
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->key_cache || !s->value_cache || !s->att || !s->logits
     || !s->rope_cos || !s->rope_sin) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
    build_rope_cache(s, p);
}

void free_run_state(RunState* s){
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
    free(s->rope_cos);
    free(s->rope_sin);
}

void memory_map_weights(TransformerWeights* t,Config* p,float* ptr,size_t shared_weights){
    int head_size = p->dim/p->n_heads;
    unsigned long long n_layers = p->n_layers;

    t->token_embedding_table = ptr; 
    ptr+= p->vocab_size*p->dim;

    t->rms_att_weight = ptr;
    ptr+= n_layers*p->dim;

    t->wq=ptr;
    ptr+=n_layers*  p->dim *  p->dim;

    t->wk=ptr;
    ptr+= n_layers * p->dim * (p->n_kv_heads * head_size);

    t->wv =ptr;
    ptr+= n_layers * p->dim * (p->n_kv_heads * head_size);

    t->wo=ptr;
    ptr+=n_layers * p->dim * p->dim;

    t->rms_ffn_weight=ptr;
    ptr+= n_layers * p->dim;

    t->w1 = ptr;
    ptr+= p->hidden_dim * n_layers * p->dim;

   t->w2=ptr;
   ptr+= p->hidden_dim * n_layers * p->dim;

   t->w3=ptr;
   ptr+= p->hidden_dim * n_layers * p->dim;

    t->rms_final_weight = ptr;
    ptr+= p->dim;

    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    t->wcls = shared_weights ? t->token_embedding_table : ptr;
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config)/sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer* t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
    free_run_state(&t->state);
}


void rmsnorm(float *o,float* x,float* weight,int size){
    float ss = 0.00f;
    
    for(int j=0;j<size;j++){
        ss += x[j] * x[j];
    }

    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);

    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float *x,int size){
    float  max_val = x[0];
    for(int i=0;i<size;i++){
        if(x[i]>max_val){
            max_val = x[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // normalize3
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void matmul(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        #pragma omp simd reduction(+:val)
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

float *forward(Transformer *transformer, int token, int pos, ForwardProfile *f)
{
#ifdef PROFILE
    double t = 0.0;
#else
    (void)f;
#endif

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    float* content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, dim*sizeof(*x));

    // RoPE cos/sin for this position, precomputed per pair within a head
    int rope_half = head_size / 2;
    const float* rope_cos = s->rope_cos + (size_t)pos * rope_half;
    const float* rope_sin = s->rope_sin + (size_t)pos * rope_half;

    // forward all the layers
    for(unsigned long long l = 0; l < (unsigned long long)p->n_layers; l++) {

#ifdef PROFILE
        if (f) t = now_ms();
#endif
        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);
#ifdef PROFILE
        if (f) { double now = now_ms(); f->norm_s += now - t; t = now; }
#endif

        // key and value point to the kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        matmul(s->q, s->xb, w->wq + l*dim*dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l*dim*kv_dim, dim, kv_dim);
#ifdef PROFILE
        if (f) { double now = now_ms(); f->qkv_s += now - t; t = now; }
#endif

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        for (int i = 0; i < dim; i+=2) {
            int pair = (i % head_size) / 2;
            float fcr = rope_cos[pair];
            float fci = rope_sin[pair];
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }
#ifdef PROFILE
        if (f) { double now = now_ms(); f->rope_s += now - t; t = now; }
#endif

        // multihead attention. iterate over all heads
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            // get the query vector for this head
            float* q = s->q + h * head_size;
            // attention scores for this head
            float* att = s->att + h * p->seq_len;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
#ifdef PROFILE
        if (f) { double now = now_ms(); f->attention_s += now - t; t = now; }
#endif

        // final matmul to get the output of the attention
        matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);

        // residual connection back into x
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }
#ifdef PROFILE
        if (f) { double now = now_ms(); f->wo_s += now - t; t = now; }
#endif

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        matmul(s->hb, s->xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        // final matmul to get the output of the ffn
        matmul(s->xb, s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);

        // residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
#ifdef PROFILE
        if (f) { double now = now_ms(); f->ffn_s += now - t; t = now; }
#endif
    }

#ifdef PROFILE
    if (f) t = now_ms();
#endif
    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
#ifdef PROFILE
    if (f) { double now = now_ms(); f->final_s += now - t; }
#endif
    return s->logits;
}
