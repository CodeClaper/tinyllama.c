#include "../core.h"
#include "../tokenizer.h"
#include "../tool.h"
#include <time.h>


static bool qwen4exp_init(Session *s) {
    return false;
}



static void qwen4exp_reset(Session *s) {

}


static void qwen4exp_free(Session *s) {

}


static int qwen4exp_decode(const u8 *raw, int raw_len, char *out, int max_len) {
    return 0;
}


static Graph *qwen4exp_graph_build(Session *s, u32 n_tokens) {
    return NULL;
}


const ArchOps qwen4exp_ops = {
    .init              = qwen4exp_init,
    .free              = qwen4exp_free,
    .reset             = qwen4exp_reset,
    .decode            = qwen4exp_decode,
    .graph_build       = qwen4exp_graph_build,
    .chat_prompt       = chatml_prompt,
    .chat_continuation = chatml_continuation,
    .chat_conversation = chatml_conversation,
    .tools             = &qwen35_tool_ops,
};

