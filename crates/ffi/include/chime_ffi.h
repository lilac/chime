#ifndef CHIME_FFI_H
#define CHIME_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ChimeEngineHandle ChimeEngineHandle;
typedef struct ChimeVoiceHandle ChimeVoiceHandle;
typedef struct ChimeInProcessVoiceHandle ChimeInProcessVoiceHandle;

ChimeEngineHandle *chime_engine_new(void);
ChimeEngineHandle *chime_engine_new_with_dirs(
    const char *app_support_dir,
    const char *bundle_resources_dir
);
void chime_engine_free(ChimeEngineHandle *engine);

uint64_t chime_session_create(ChimeEngineHandle *engine, const char *app_bundle_id);
void chime_session_destroy(ChimeEngineHandle *engine, uint64_t session_id);
void chime_reset_session(ChimeEngineHandle *engine, uint64_t session_id);
char *chime_commit_composition(ChimeEngineHandle *engine, uint64_t session_id);
void chime_sync_context(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *surrounding_left
);
void chime_sync_context_ex(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *surrounding_left,
    const char *surrounding_right
);

typedef void (*ChimeAsyncWakeCallbackFn)(void *ctx);
void chime_register_async_wake_callback(
    ChimeEngineHandle *engine,
    void *ctx,
    ChimeAsyncWakeCallbackFn cb
);

char *chime_toggle_english(ChimeEngineHandle *engine, uint64_t session_id);
char *chime_toggle_punctuation(ChimeEngineHandle *engine, uint64_t session_id);
char *chime_toggle_pangu_spacing(ChimeEngineHandle *engine, uint64_t session_id);
char *chime_toggle_grid(ChimeEngineHandle *engine, uint64_t session_id);
char *chime_process_key(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    uint8_t ascii_char,
    uint16_t key_code,
    bool shift,
    bool has_command_or_ctrl,
    bool secure_input
);
char *chime_engine_key_with_neighbors_json(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    uint8_t ascii_char,
    uint16_t key_code,
    bool shift,
    bool has_command_or_ctrl,
    bool secure_input,
    const char *neighbors_json
);
void chime_engine_memory_warning(ChimeEngineHandle *engine);
char *chime_select_candidate(ChimeEngineHandle *engine, uint64_t session_id, size_t index);
char *chime_select_candidate_global(ChimeEngineHandle *engine, uint64_t session_id, size_t global_index);
char *chime_candidates_slice(ChimeEngineHandle *engine, uint64_t session_id, size_t offset, size_t limit);
char *chime_demote_candidate_global(ChimeEngineHandle *engine, uint64_t session_id, size_t global_index);
char *chime_edit_preedit_raw(ChimeEngineHandle *engine, uint64_t session_id, const char *raw_utf8);
char *chime_poll_async_rerank(ChimeEngineHandle *engine, uint64_t session_id);

typedef bool (*ChimeExternalBatchScorerFn)(
    void *ctx,
    const char *left_context,
    const char *const *candidates,
    size_t candidate_count,
    float *out_scores
);

char *chime_session_rescore_guided(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    uint64_t generation_id,
    void *scorer_ctx,
    ChimeExternalBatchScorerFn scorer_fn
);

int64_t chime_import_asset(ChimeEngineHandle *engine, const char *asset_path);
bool chime_remove_pack(ChimeEngineHandle *engine, const char *pack_id);
void chime_reload_assets(ChimeEngineHandle *engine);
void chime_clear_user_habits(ChimeEngineHandle *engine);
char *chime_export_user_sync_json(ChimeEngineHandle *engine);
char *chime_import_user_sync_json(ChimeEngineHandle *engine, const char *sync_json);
bool chime_reload_user_habits(ChimeEngineHandle *engine);
char *chime_get_config_json(ChimeEngineHandle *engine);
bool chime_set_config_json(ChimeEngineHandle *engine, const char *config_json);
char *chime_get_status_json(ChimeEngineHandle *engine);
size_t chime_ingest_live_context_text(ChimeEngineHandle *engine, const char *text);
void chime_clear_live_context(ChimeEngineHandle *engine);
char *chime_voice_bias_prompt(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *surrounding_text
);
char *chime_voice_polish_transcript(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *transcript,
    bool native_written
);
void chime_voice_record_commit(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *committed
);
void chime_voice_record_correction(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *old_text,
    const char *new_text
);
void chime_voice_record_debug_event(
    ChimeEngineHandle *engine,
    uint64_t session_id,
    const char *payload_json
);

int32_t chime_voice_worker_main(uint64_t idle_timeout_secs);
ChimeVoiceHandle *chime_voice_new(void);
void chime_voice_free(ChimeVoiceHandle *voice);
char *chime_voice_start(
    ChimeVoiceHandle *voice,
    const char *executable_path,
    const char *model_dir,
    const char *system_prompt,
    const char *prev_commit,
    bool live_preview,
    uint64_t max_record_secs,
    const char *output_style
);
void chime_voice_push_pcm(ChimeVoiceHandle *voice, const float *samples, size_t len);
void chime_voice_stop(ChimeVoiceHandle *voice);
void chime_voice_cancel(ChimeVoiceHandle *voice);
void chime_voice_end(ChimeVoiceHandle *voice);
void chime_voice_set_idle_timeout(ChimeVoiceHandle *voice, uint64_t idle_timeout_secs);
void chime_voice_shutdown_worker(ChimeVoiceHandle *voice);
char *chime_voice_snapshot(ChimeVoiceHandle *voice);

ChimeInProcessVoiceHandle *chime_voice_inprocess_create(const char *model_dir);
char *chime_voice_inprocess_last_error(void);
void chime_voice_inprocess_push_pcm(
    ChimeInProcessVoiceHandle *handle,
    const float *samples,
    size_t len
);
void chime_voice_inprocess_reset(ChimeInProcessVoiceHandle *handle);
char *chime_voice_inprocess_flush(
    ChimeInProcessVoiceHandle *handle,
    const char *system_prompt,
    const char *output_style
);
bool chime_voice_inprocess_set_cpu_mode(bool use_cpu);
void chime_voice_inprocess_destroy(ChimeInProcessVoiceHandle *handle);

uint32_t chime_engine_valid_next_pinyin_keys(ChimeEngineHandle *engine, uint64_t session_id);
int32_t chime_rewrite_worker_main(void);
int32_t chime_rewrite_worker_main_with_timeout(uint64_t idle_timeout_secs);
int32_t chime_classify_selection_intent(
    const char *selected_text,
    const char *spoken_utterance,
    bool explicit_rewrite
);
char *chime_voice_polish_text(
    const char *raw_text,
    const char *output_style,
    bool pangu_spacing
);
char *chime_runtime_counters_json(ChimeEngineHandle *engine);
bool chime_has_pending_async_work(ChimeEngineHandle *engine, uint64_t session_id);

void chime_string_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* CHIME_FFI_H */
