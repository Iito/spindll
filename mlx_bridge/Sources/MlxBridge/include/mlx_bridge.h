#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle returned by mlx_model_load.
typedef struct MlxModelHandle MlxModelHandle;

// Load a model from a local MLX-format directory (safetensors + config.json).
// Returns NULL on failure. Caller must free with mlx_model_free.
MlxModelHandle* mlx_model_load(const char* model_path);

// Free a model handle and release all associated resources.
void mlx_model_free(MlxModelHandle* handle);

// Token callback: called once per decoded text chunk.
// Return 1 to continue generation, 0 to stop early.
typedef int (*MlxTokenCallback)(const char* token, void* user_data);

// Run synchronous (blocking) generation, calling `callback` for each token chunk.
// Params are passed individually to avoid C struct ABI issues across @_cdecl.
// Returns the number of completion tokens generated, or -1 on error.
// `prompt_tokens`, when not NULL, receives the prompt's token count.
int32_t mlx_generate(
    MlxModelHandle*  handle,
    const char*      prompt,
    uint32_t         max_tokens,
    float            temperature,
    float            top_p,
    uint32_t         seed,
    MlxTokenCallback callback,
    void*            user_data,
    uint32_t*        prompt_tokens
);

// Reply-done callback: called once when a chat's reply is complete, with the
// number of completion tokens generated, the prompt's token count and how many
// of those the prompt cache supplied, before mlx_chat_generate saves the chat
// to its prompt cache.
typedef void (*MlxReplyDoneCallback)(int32_t generated, uint32_t prompt_tokens,
                                     uint32_t cached_tokens, void* user_data);

// Render `messages_json` (as for mlx_apply_chat_template, with `tools_json`
// or NULL) through the model's chat template and generate from the token ids,
// reusing a cached prefix when the prompt cache holds one.
// Returns the number of completion tokens generated, or -1 on error, once the
// chat is saved to the prompt cache. `reply_done`, when not NULL, gets the
// counts earlier, as soon as the reply is complete.
// `prompt_tokens`, when not NULL, receives the rendered prompt's token count.
int32_t mlx_chat_generate(
    MlxModelHandle*      handle,
    const char*          messages_json,
    const char*          tools_json,
    uint32_t             max_tokens,
    float                temperature,
    float                top_p,
    uint32_t             seed,
    MlxTokenCallback     callback,
    void*                user_data,
    uint32_t*            prompt_tokens,
    MlxReplyDoneCallback reply_done
);

// Render a chat template using the model's tokenizer.
// `messages_json` is a UTF-8 JSON array: [{"role":"user","content":"..."}, ...].
// `tools_json` is a UTF-8 JSON array of OpenAI tool specs
// ([{"type":"function","function":{...}}, ...]) bound to the template's `tools`
// variable, or NULL for no tools.
// On success, returns a newly allocated NUL-terminated UTF-8 string that the
// caller MUST release with mlx_free_string. Returns NULL on failure (model
// has no template, JSON malformed, or tokenizer error).
const char* mlx_apply_chat_template(
    MlxModelHandle* handle,
    const char*     messages_json,
    const char*     tools_json
);

// Chat generation with image input for VLM models.
// `messages_json` is a UTF-8 JSON array: [{"role":"user","content":"..."}, ...].
// `image_path` is a NUL-terminated file path to an image (JPEG/PNG/etc),
// or NULL for text-only requests with a VLM model.
// Returns the number of completion tokens generated, or -1 on error.
// `prompt_tokens`, when not NULL, receives the prepared input's token count,
// the image's tokens included.
int32_t mlx_chat_generate_vision(
    MlxModelHandle*  handle,
    const char*      messages_json,
    const char*      image_path,
    uint32_t         max_tokens,
    float            temperature,
    float            top_p,
    uint32_t         seed,
    MlxTokenCallback callback,
    void*            user_data,
    uint32_t*        prompt_tokens
);

// Returns 1 if the model was loaded as a VLM (supports vision), 0 otherwise.
int32_t mlx_model_is_vlm(MlxModelHandle* handle);

// Release a string previously returned by mlx_apply_chat_template.
// Safe to call with NULL.
void mlx_free_string(const char* s);

// Compute an embedding vector for a text string.
// On success, *out_data points to a newly allocated float array of length
// *out_len. Caller MUST release with mlx_free_floats.
// Returns the number of prompt tokens on success, or -1 on error.
int32_t mlx_embed(
    MlxModelHandle* handle,
    const char*     text,
    float**         out_data,
    int32_t*        out_len
);

// Release a float array returned by mlx_embed.
// Safe to call with NULL.
void mlx_free_floats(float* data);

#ifdef __cplusplus
}
#endif
