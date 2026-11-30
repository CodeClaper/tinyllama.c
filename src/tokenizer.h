#ifndef __TOKENIZER_H__
#define __TOKENIZER_H__

#include "def.h"

/* Chat prompt builders, referenced from each arch's ArchOps.  A family
 * shares one pair: ChatML (Qwen), Gemma (<start_of_turn>), and
 * Llama 3 (<|start_header_id|>). */
int chatml_prompt(Session *s, const char *user_msg, const char *sys_msg, u32 *tokens, int max_tokens);
int chatml_continuation(Session *s, const char *user_msg, u32 *tokens, int max_tokens);
int chatml_conversation(Session *s, const ChatMessage *msgs, int n_msgs, u32 *tokens, int max_tokens);
int gemma_chat_prompt(Session *s, const char *user_msg, const char *sys_msg, u32 *tokens, int max_tokens);
int gemma_chat_continuation(Session *s, const char *user_msg, u32 *tokens, int max_tokens);
int gemma_conversation(Session *s, const ChatMessage *msgs, int n_msgs, u32 *tokens, int max_tokens);
int llama3_chat_prompt(Session *s, const char *user_msg, const char *sys_msg, u32 *tokens, int max_tokens);
int llama3_chat_continuation(Session *s, const char *user_msg, u32 *tokens, int max_tokens);
int llama3_conversation(Session *s, const ChatMessage *msgs, int n_msgs, u32 *tokens, int max_tokens);

/* Inkling 2 message-token template. */
int inkling_chat_prompt(Session *s, const char *user_msg, const char *sys_msg, u32 *tokens, int max_tokens);
int inkling_chat_continuation(Session *s, const char *user_msg, u32 *tokens, int max_tokens);
int inkling_conversation(Session *s, const ChatMessage *msgs, int n_msgs, u32 *tokens, int max_tokens);

#endif
