#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "def.h"
#include "utils.h"
#include "mm.h"
#include "core.h"
#include "graph.h"
#include "slog.h"

typedef struct {
    EngineOptons engine;
    int   ctx_size;
    u32   n_ubatch;
    u32   n_tokens;
    int   nthread;
    int   n_gpu_layers;
    const char *system;
    const char *input;
    const char *ids;
    bool  no_think;
    bool  dump_tokens;
    bool  dump_logits;
    bool  dump_text;
    bool  ignore_eos;
    u32   logits_top;
} TestOptions;

typedef struct { u32 id; float val; } LogitPair;

static void usage(FILE *file, int code) {
    fprintf(file, "Usage:   test [options]\n");
    fprintf(file, "Test inference entry: deterministic greedy generation and\n");
    fprintf(file, "optional token/logit dumps for golden and regression tests.\n");
    fprintf(file, "Options:\n");
    fprintf(file, "  -m  | --model           <string>  Model GGUF path (required)\n");
    fprintf(file, "  -i  | --input           <string>  Input prompt (chat template)\n");
    fprintf(file, "      | --ids             <list>    Explicit prompt token ids, comma/space separated\n");
    fprintf(file, "  -s  | --system          <string>  System prompt\n");
    fprintf(file, "  -c  | --ctx             <int>     Context size (default: auto)\n");
    fprintf(file, "  -ub | --ubatch          <int>     Max tokens per forward pass (default 512)\n");
    fprintf(file, "  -n  | --tokens          <int>     Greedy tokens to generate (default 16)\n");
    fprintf(file, "  -T  | --threads         <int>     Thread count (default CPU cores)\n");
    fprintf(file, "  -ngl| --n-gpu-layers    <int>     GPU layers (-1=auto, 0=CPU)\n");
    fprintf(file, "  -nt | --no-thinking               Disable thinking prompt block\n");
    fprintf(file, "      | --ignore-eos                Do not stop generation at EOS\n");
    fprintf(file, "      | --dump-tokens               Print prompt and generated token ids\n");
    fprintf(file, "      | --dump-logits               Print top logits from the final prompt position\n");
    fprintf(file, "      | --logits-top      <int>     Number of logits to print (default 10, 0=all)\n");
    fprintf(file, "      | --dump-text                 Print decoded generated text\n");
    fprintf(file, "  -h  | --help                      Show this help\n");
    exit(code);
}

static char *need_arg(int argc, char **argv, int *i, const char *opt) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "Missing value for %s\n", opt);
        usage(stderr, 2);
    }
    return argv[++(*i)];
}

static TestOptions parse_options(int argc, char **argv) {
    TestOptions o;
    memset(&o, 0, sizeof(o));
    o.ctx_size = 0;
    o.n_ubatch = DEFAULT_N_UBATCH;
    o.n_tokens = 16;
    o.nthread = -1;
    o.n_gpu_layers = -1;
    o.logits_top = 10;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) usage(stdout, 0);
        else if (!strcmp(a, "-m") || !strcmp(a, "--model"))
            o.engine.model_path = need_arg(argc, argv, &i, a);
        else if (!strcmp(a, "-i") || !strcmp(a, "--input"))
            o.input = need_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--ids"))
            o.ids = need_arg(argc, argv, &i, a);
        else if (!strcmp(a, "-s") || !strcmp(a, "--system"))
            o.system = need_arg(argc, argv, &i, a);
        else if (!strcmp(a, "-c") || !strcmp(a, "--ctx"))
            o.ctx_size = parse_int(need_arg(argc, argv, &i, a));
        else if (!strcmp(a, "-ub") || !strcmp(a, "--ubatch"))
            o.n_ubatch = (u32)parse_int(need_arg(argc, argv, &i, a));
        else if (!strcmp(a, "-n") || !strcmp(a, "--tokens"))
            o.n_tokens = (u32)parse_int(need_arg(argc, argv, &i, a));
        else if (!strcmp(a, "-T") || !strcmp(a, "--threads"))
            o.nthread = parse_int(need_arg(argc, argv, &i, a));
        else if (!strcmp(a, "-ngl") || !strcmp(a, "--n-gpu-layers"))
            o.n_gpu_layers = parse_int(need_arg(argc, argv, &i, a));
        else if (!strcmp(a, "-nt") || !strcmp(a, "--no-thinking"))
            o.no_think = true;
        else if (!strcmp(a, "--ignore-eos"))
            o.ignore_eos = true;
        else if (!strcmp(a, "--dump-tokens"))
            o.dump_tokens = true;
        else if (!strcmp(a, "--dump-logits"))
            o.dump_logits = true;
        else if (!strcmp(a, "--dump-text"))
            o.dump_text = true;
        else if (!strcmp(a, "--logits-top"))
            o.logits_top = (u32)parse_int(need_arg(argc, argv, &i, a));
        else {
            fprintf(stderr, "Unknown option: %s\n", a);
            usage(stderr, 2);
        }
    }

    if (o.nthread <= 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        o.nthread = (int)(n > 0 ? n : 1);
    }
    if (!o.engine.model_path) {
        fprintf(stderr, "Model path is required (-m / --model)\n");
        usage(stderr, 2);
    }
    if (!o.input && !o.ids) {
        fprintf(stderr, "Prompt input is required (-i / --input or --ids)\n");
        usage(stderr, 2);
    }
    if (o.ids && o.input) {
        fprintf(stderr, "Use either --input or --ids, not both\n");
        usage(stderr, 2);
    }
    if (o.n_tokens == 0 && !o.dump_tokens && !o.dump_logits && !o.dump_text)
        o.dump_tokens = true;
    if (!o.dump_tokens && !o.dump_logits && !o.dump_text)
        o.dump_text = true;
    return o;
}

static u32 argmax_logit(const float *logits, u32 n) {
    u32 best = 0;
    float bv = logits[0];
    for (u32 i = 1; i < n; i++) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

static int cmp_logit(const void *pa, const void *pb) {
    const LogitPair *a = pa, *b = pb;
    if (a->val < b->val) return 1;
    if (a->val > b->val) return -1;
    return (a->id > b->id) - (a->id < b->id);
}

static int decode_token(const Session *s, const Vocab *v, u32 id,
                        char *buf, int max_len) {
    if (!s || !v || id >= (u32)v->n_vocab) return 0;
    Key *tk = &v->token[id];
    if (!tk->content) return 0;
    if (s->ops.decode)
        return s->ops.decode((const u8 *)tk->content, (int)tk->len, buf, max_len);
    return 0;
}

static u32 *parse_ids(const char *text, u32 n_vocab, u32 *n_out) {
    u32 *ids = smalloc((u64)strlen(text) * sizeof(u32) + 1);
    if (!ids) return NULL;
    u32 n = 0;
    const char *p = text;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long long v = strtoull(p, &end, 10);
        if (end == p || v >= n_vocab) {
            sfree(ids);
            return NULL;
        }
        ids[n++] = (u32)v;
        p = end;
    }
    if (n == 0) {
        sfree(ids);
        return NULL;
    }
    *n_out = n;
    return ids;
}

int main(int argc, char **argv) {
    slog_set_level(WARN);
    if (argc < 2) usage(stderr, 2);
    TestOptions o = parse_options(argc, argv);

    Engine *en = engine_open(&o.engine);
    if (!en) {
        fprintf(stderr, "Failed to load model\n");
        return 3;
    }

    if (o.ctx_size <= 0)
        o.ctx_size = (int)engine_auto_ctx_size(en, o.n_ubatch,
                                               o.n_gpu_layers, 1);
    Session *s = session_create(en, (u32)o.ctx_size, o.n_ubatch,
                                o.nthread, o.n_gpu_layers, 1);
    if (!s) {
        fprintf(stderr, "Failed to create session\n");
        engine_close(en);
        return 3;
    }
    s->no_think = o.no_think;
    s->max_tokens = o.n_tokens;

    Vocab *v = en->vocab;
    u32 n_vocab = (u32)s->cfg.n_vocab;
    u32 *prompt = NULL;
    u32 n_prompt = 0;

    if (o.ids) {
        prompt = parse_ids(o.ids, n_vocab, &n_prompt);
        if (!prompt) {
            fprintf(stderr, "Invalid --ids token list\n");
            goto fail;
        }
    } else {
        prompt = smalloc((u64)s->ctx_size * sizeof(u32));
        if (!prompt) goto fail;
        int n = s->ops.chat_prompt
              ? s->ops.chat_prompt(s, o.input, o.system, prompt,
                                   (int)s->ctx_size)
              : 0;
        if (n <= 0) {
            fprintf(stderr, "No valid prompt tokens\n");
            goto fail;
        }
        n_prompt = (u32)n;
    }

    if (!graph_execute(s, prompt, n_prompt, s->logits)) {
        fprintf(stderr, "Forward pass failed\n");
        goto fail;
    }

    if (o.dump_tokens) {
        printf("prompt_tokens:");
        for (u32 i = 0; i < n_prompt; i++) printf(" %u", prompt[i]);
        printf("\n");
    }
    if (o.dump_logits) {
        LogitPair *arr = smalloc((u64)n_vocab * sizeof(LogitPair));
        if (!arr) goto fail;
        for (u32 i = 0; i < n_vocab; i++)
            arr[i] = (LogitPair){ i, s->logits[i] };
        qsort(arr, n_vocab, sizeof(LogitPair), cmp_logit);
        u32 nprint = o.logits_top ? o.logits_top : n_vocab;
        if (nprint > n_vocab) nprint = n_vocab;
        for (u32 i = 0; i < nprint; i++)
            printf("logit %u %u %.9g\n", i, arr[i].id, (double)arr[i].val);
        sfree(arr);
    }

    u32 *gen = NULL;
    u32 n_gen = 0;
    if (o.n_tokens > 0) {
        gen = smalloc((u64)o.n_tokens * sizeof(u32));
        if (!gen) goto fail;
        i32 eos = v ? v->eos_id : -1;
        for (u32 i = 0; i < o.n_tokens; i++) {
            if (s->n_tokens >= s->ctx_size) break;
            u32 tok = argmax_logit(s->logits, n_vocab);
            gen[n_gen++] = tok;
            if (!o.ignore_eos && eos >= 0 && tok == (u32)eos) break;
            if (i + 1 < o.n_tokens && s->n_tokens < s->ctx_size) {
                if (!graph_execute(s, &tok, 1, s->logits)) {
                    fprintf(stderr, "Forward pass failed\n");
                    sfree(gen);
                    goto fail;
                }
            }
        }
    }

    if (o.dump_tokens) {
        printf("generated_tokens:");
        for (u32 i = 0; i < n_gen; i++) printf(" %u", gen[i]);
        printf("\n");
    }
    if (o.dump_text) {
        char buf[512];
        printf("text: ");
        for (u32 i = 0; i < n_gen; i++) {
            int n = decode_token(s, v, gen[i], buf, (int)sizeof(buf) - 1);
            if (n > 0) fwrite(buf, 1, (size_t)n, stdout);
        }
        printf("\n");
    }

    sfree(gen);
    sfree(prompt);
    graph_free(s->graph);
    session_free(s);
    engine_close(en);
    return 0;

fail:
    sfree(prompt);
    graph_free(s->graph);
    session_free(s);
    engine_close(en);
    return 3;
}
