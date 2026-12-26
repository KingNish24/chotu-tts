#include "ctts_engine.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define CTTS_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#elif defined(_WIN32)
#define CTTS_EXPORT extern "C" __declspec(dllexport)
#else
#define CTTS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct CttsHandle {
    ctts::Engine engine;
    ctts::StreamState stream;
    std::vector<float> audio;
    std::string last_err;
};

static CttsHandle g_default;

CTTS_EXPORT CttsHandle* ctts_create() {
    return new CttsHandle();
}

CTTS_EXPORT void ctts_destroy(CttsHandle* h) {
    delete h;
}

CTTS_EXPORT const char* ctts_h_last_error(const CttsHandle* h) {
    return h ? h->last_err.c_str() : "null handle";
}

CTTS_EXPORT int ctts_h_load_model(CttsHandle* h, const uint8_t* buf, size_t size) {
    if (!h) return 0;
    h->last_err.clear();
    return h->engine.load_model_memory(buf, size, &h->last_err) ? 1 : 0;
}

CTTS_EXPORT int ctts_h_load_voice(CttsHandle* h, const uint8_t* buf, size_t size) {
    if (!h) return 0;
    h->last_err.clear();
    return h->engine.load_voice_memory(buf, size, &h->last_err) ? 1 : 0;
}

CTTS_EXPORT void ctts_h_set_windows(CttsHandle* h, int enc_window, int dec_window) {
    if (h) h->engine.set_windows(enc_window, dec_window);
}

CTTS_EXPORT void ctts_h_set_threads(CttsHandle* h, int n_threads) {
    if (h) h->engine.set_threads(n_threads);
}

CTTS_EXPORT int ctts_h_synthesize(CttsHandle* h, const int32_t* ids, int len) {
    if (!h) return 0;
    if (!ids || len <= 0) {
        h->audio.clear();
        return 0;
    }
    std::vector<int> v(ids, ids + len);
    h->audio = h->engine.synthesize_ids(v, nullptr);
    return static_cast<int>(h->audio.size());
}

CTTS_EXPORT void ctts_h_stream_init(CttsHandle* h) {
    if (!h) return;
    h->engine.init_stream(h->stream);
    h->audio.clear();
}

CTTS_EXPORT int ctts_h_stream_step(CttsHandle* h, const int32_t* chunk_ids, int chunk_len, int commit_len) {
    if (!h) return 0;
    if (!chunk_ids || chunk_len <= 0 || commit_len <= 0) {
        h->audio.clear();
        return 0;
    }
    std::vector<int> v(chunk_ids, chunk_ids + chunk_len);
    h->audio = h->engine.stream_step(h->stream, v.data(), chunk_len, commit_len);
    return static_cast<int>(h->audio.size());
}

CTTS_EXPORT const float* ctts_h_get_audio_ptr(const CttsHandle* h) {
    return (!h || h->audio.empty()) ? nullptr : h->audio.data();
}

CTTS_EXPORT int ctts_h_get_audio_len(const CttsHandle* h) {
    return h ? static_cast<int>(h->audio.size()) : 0;
}

// --- Legacy single-instance C ABI (kept for backwards compatibility) ---

CTTS_EXPORT uint8_t* ctts_alloc(size_t n) {
    return static_cast<uint8_t*>(std::malloc(n ? n : 1));
}

CTTS_EXPORT void ctts_free(void* p) {
    std::free(p);
}

CTTS_EXPORT const char* ctts_last_error() {
    return ctts_h_last_error(&g_default);
}

CTTS_EXPORT int ctts_load_model(const uint8_t* buf, size_t size) {
    return ctts_h_load_model(&g_default, buf, size);
}

CTTS_EXPORT int ctts_load_voice(const uint8_t* buf, size_t size) {
    return ctts_h_load_voice(&g_default, buf, size);
}

CTTS_EXPORT void ctts_set_windows(int enc_window, int dec_window) {
    ctts_h_set_windows(&g_default, enc_window, dec_window);
}

CTTS_EXPORT void ctts_set_threads(int n_threads) {
    ctts_h_set_threads(&g_default, n_threads);
}

CTTS_EXPORT int ctts_synthesize(const int32_t* ids, int len) {
    return ctts_h_synthesize(&g_default, ids, len);
}

CTTS_EXPORT void ctts_stream_init() {
    ctts_h_stream_init(&g_default);
}

CTTS_EXPORT int ctts_stream_step(const int32_t* chunk_ids, int chunk_len, int commit_len) {
    return ctts_h_stream_step(&g_default, chunk_ids, chunk_len, commit_len);
}

CTTS_EXPORT const float* ctts_get_audio_ptr() {
    return ctts_h_get_audio_ptr(&g_default);
}

CTTS_EXPORT int ctts_get_audio_len() {
    return ctts_h_get_audio_len(&g_default);
}

CTTS_EXPORT int ctts_sample_rate() {
    return ctts::FS;
}
