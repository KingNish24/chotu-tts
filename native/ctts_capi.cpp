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

static ctts::Engine g_engine;
static ctts::StreamState g_stream;
static std::vector<float> g_audio;
static std::string g_last_err;

CTTS_EXPORT uint8_t* ctts_alloc(size_t n) {
    return static_cast<uint8_t*>(std::malloc(n ? n : 1));
}

CTTS_EXPORT void ctts_free(void* p) {
    std::free(p);
}

CTTS_EXPORT const char* ctts_last_error() {
    return g_last_err.c_str();
}

CTTS_EXPORT int ctts_load_model(const uint8_t* buf, size_t size) {
    g_last_err.clear();
    if (!g_engine.load_model_memory(buf, size, &g_last_err)) return 0;
    return 1;
}

CTTS_EXPORT int ctts_load_voice(const uint8_t* buf, size_t size) {
    g_last_err.clear();
    if (!g_engine.load_voice_memory(buf, size, &g_last_err)) return 0;
    return 1;
}

CTTS_EXPORT void ctts_set_windows(int enc_window, int dec_window) {
    g_engine.set_windows(enc_window, dec_window);
}

CTTS_EXPORT void ctts_set_threads(int n_threads) {
    g_engine.set_threads(n_threads);
}

CTTS_EXPORT int ctts_synthesize(const int32_t* ids, int len) {
    if (!ids || len <= 0) {
        g_audio.clear();
        return 0;
    }
    std::vector<int> v(ids, ids + len);
    g_audio = g_engine.synthesize_ids(v, nullptr);
    return static_cast<int>(g_audio.size());
}

CTTS_EXPORT void ctts_stream_init() {
    g_engine.init_stream(g_stream);
    g_audio.clear();
}

CTTS_EXPORT int ctts_stream_step(const int32_t* chunk_ids, int chunk_len, int commit_len) {
    if (!chunk_ids || chunk_len <= 0 || commit_len <= 0) {
        g_audio.clear();
        return 0;
    }
    std::vector<int> v(chunk_ids, chunk_ids + chunk_len);
    g_audio = g_engine.stream_step(g_stream, v.data(), chunk_len, commit_len);
    return static_cast<int>(g_audio.size());
}

CTTS_EXPORT const float* ctts_get_audio_ptr() {
    return g_audio.empty() ? nullptr : g_audio.data();
}

CTTS_EXPORT int ctts_get_audio_len() {
    return static_cast<int>(g_audio.size());
}

CTTS_EXPORT int ctts_sample_rate() {
    return ctts::FS;
}
