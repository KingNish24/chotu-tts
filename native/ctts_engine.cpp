#include "ctts_engine.hpp"

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__)
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#define CTTS_ENABLE_MT 1
#else
#define CTTS_ENABLE_MT 0
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

// _mm_pause() (used by cpu_pause below) needs immintrin on every x86
// target, not only AVX2 ones — e.g. plain Linux g++ without -mavx2.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define CTTS_AVX2 1
#else
#define CTTS_AVX2 0
#endif

// Wasm SIMD128 kernels live only in the non-AVX2 branches below; native
// AVX2 code above/beside them is unchanged.
#if defined(__wasm_simd128__) && !CTTS_AVX2
#include <wasm_simd128.h>
#define CTTS_WASM_SIMD 1
#else
#define CTTS_WASM_SIMD 0
#endif

namespace ctts {

namespace {

#if CTTS_ENABLE_MT
static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#endif
}

// Lightweight persistent barrier ThreadPool (zero DLL deps, pure C++20).
// Calling thread executes chunk 0; workers execute chunks 1..n_threads-1.
// Uses brief spin before sleeping on condvar for low barrier latency.
class ThreadPool {
public:
    ~ThreadPool() { stop(); }

    void set_threads(int n) {
        n = std::max(1, n);
        if (n == n_threads_) return;
        stop();
        n_threads_ = n;
        if (n_threads_ <= 1) return;
        stop_flag_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        workers_.reserve(n_threads_ - 1);
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    int num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(int n_items, const Fn& fn) {
        if (n_threads_ <= 1 || n_items <= 1) {
            fn(0, n_items);
            return;
        }
        int nt = std::min(n_threads_, n_items);
        if (nt <= 1) {
            fn(0, n_items);
            return;
        }
        // Store task closure (safe: calling thread waits for all workers before returning)
        std::function<void(int)> task = [&](int tid) {
            int chunk = (n_items + nt - 1) / nt;
            int s = tid * chunk;
            int e = std::min(n_items, s + chunk);
            if (s < e) fn(s, e);
        };
        cur_task_ = &task;
        active_workers_ = nt - 1;
        done_.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();

        // Main thread runs chunk 0
        task(0);

        // Wait for workers (brief spin then yield)
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < active_workers_) {
            if (spins < 4096) {
                cpu_pause();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
        cur_task_ = nullptr;
    }

private:
    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        n_threads_ = 1;
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                // Brief spin before sleeping so back-to-back layers wake in ~1us
                int spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen && spins < 2000) {
                    cpu_pause();
                    ++spins;
                }
                if (g == seen) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != seen || stop_flag_.load(std::memory_order_acquire); });
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (stop_flag_.load(std::memory_order_acquire)) return;
            seen = g;
            if (tid <= active_workers_ && cur_task_) {
                (*cur_task_)(tid);
                done_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_flag_{false};
    int active_workers_ = 0;
    std::function<void(int)>* cur_task_ = nullptr;
};

static ThreadPool g_pool;
#else
class ThreadPool {
public:
    void set_threads(int) {}
    int num_threads() const { return 1; }
    template <typename Fn>
    void parallel_for(int n_items, const Fn& fn) { fn(0, n_items); }
};
static ThreadPool g_pool;
#endif

static constexpr double PI = 3.14159265358979323846;
static constexpr double TWO_PI = 6.28318530717958647692;

inline double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 3.4e38f;
    const float log2e = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float fx = x * log2e;
    int k = static_cast<int>(fx + (fx >= 0.0f ? 0.5f : -0.5f));
    float r = x - static_cast<float>(k) * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    union { uint32_t u; float f; } scale;
    scale.u = static_cast<uint32_t>(k + 127) << 23;
    return p * scale.f;
}

#if CTTS_AVX2
inline __m256 fast_expf_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256 c3 = _mm256_set1_ps(0.16666667f);
    const __m256 c4 = _mm256_set1_ps(0.041666668f);
    __m256 fx = _mm256_mul_ps(x, log2e);
    __m256 fk = _mm256_round_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fk, ln2, x);
    __m256 p = _mm256_fmadd_ps(r, c4, c3);
    p = _mm256_fmadd_ps(r, p, c2);
    p = _mm256_fmadd_ps(r, p, c0);
    p = _mm256_fmadd_ps(r, p, c0);
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(fk), _mm256_set1_epi32(127));
    __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, scale);
}

inline void sincos_avx2(__m256 x, __m256& s, __m256& c) {
    // MXCSR-independent rounding (host process may set non-default mode).
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.6366197723675813f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i k = _mm256_cvttps_epi32(kf);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.5707963267948966f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(4.371139000670287e-08f), r);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_set1_ps(-7.647163731819816e-13f);
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(1.6059043836821613e-10f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-2.5050760252e-08f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(2.7557313700e-06f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.9841269826e-04f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.3333332995e-03f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666666529e-01f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(1.0f));
    s = _mm256_mul_ps(r, sp);
    __m256 cp = _mm256_set1_ps(-1.1470745597729725e-11f);
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(2.08767569878681e-09f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-2.7557313700e-07f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(2.4801587302e-05f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.3888888889e-03f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.1666666667e-02f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-0.5f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(1.0f));
    c = cp;
    __m256i odd = _mm256_cmpeq_epi32(_mm256_and_si256(k, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
    __m256i two = _mm256_cmpeq_epi32(_mm256_and_si256(k, _mm256_set1_epi32(2)), _mm256_set1_epi32(2));
    __m256 s_abs = _mm256_blendv_ps(s, c, _mm256_castsi256_ps(odd));
    __m256 c_abs = _mm256_blendv_ps(c, s, _mm256_castsi256_ps(odd));
    const __m256 sign = _mm256_set1_ps(-0.0f);
    s = _mm256_blendv_ps(s_abs, _mm256_xor_ps(s_abs, sign), _mm256_castsi256_ps(two));
    c = _mm256_blendv_ps(c_abs, _mm256_xor_ps(c_abs, sign), _mm256_castsi256_ps(_mm256_xor_si256(odd, two)));
}
#endif

#if CTTS_WASM_SIMD
inline v128_t fast_expf_wasm(v128_t x) {
    x = wasm_f32x4_min(wasm_f32x4_max(x, wasm_f32x4_splat(-88.0f)), wasm_f32x4_splat(88.0f));
    const v128_t log2e = wasm_f32x4_splat(1.4426950408889634f);
    const v128_t ln2 = wasm_f32x4_splat(0.6931471805599453f);
    const v128_t c0 = wasm_f32x4_splat(1.0f);
    const v128_t c2 = wasm_f32x4_splat(0.5f);
    const v128_t c3 = wasm_f32x4_splat(0.16666667f);
    const v128_t c4 = wasm_f32x4_splat(0.041666668f);
    v128_t fx = wasm_f32x4_mul(x, log2e);
    v128_t fk = wasm_f32x4_nearest(fx);
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(fk, ln2));
    v128_t p = wasm_f32x4_add(wasm_f32x4_mul(r, c4), c3);
    p = wasm_f32x4_add(wasm_f32x4_mul(r, p), c2);
    p = wasm_f32x4_add(wasm_f32x4_mul(r, p), c0);
    p = wasm_f32x4_add(wasm_f32x4_mul(r, p), c0);
    v128_t ki = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(fk), wasm_i32x4_splat(127));
    float sf[4];
    wasm_v128_store(sf, wasm_i32x4_shl(ki, 23));
    return wasm_f32x4_mul(p, wasm_v128_load(sf));
}

// sin/cos via range reduction to [-pi/4, pi/4] + Taylor Horner + quadrant
// blend. Replaces 2 libm calls per bin in the DSP spectrum loop.
inline void sincos_wasm(v128_t x, v128_t& s, v128_t& c) {
    v128_t kr = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(0.6366197723675813f)));
    v128_t ki = wasm_i32x4_trunc_sat_f32x4(kr);
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(kr, wasm_f32x4_splat(1.5707963267948966f)));
    r = wasm_f32x4_sub(r, wasm_f32x4_mul(kr, wasm_f32x4_splat(4.371139000670287e-08f)));
    v128_t r2 = wasm_f32x4_mul(r, r);
    v128_t sp = wasm_f32x4_splat(-7.647163731819816e-13f);
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(1.6059043836821613e-10f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(-2.5050760252e-08f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(2.7557313700e-06f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(-1.9841269826e-04f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(8.3333332995e-03f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(-1.6666666529e-01f));
    sp = wasm_f32x4_add(wasm_f32x4_mul(sp, r2), wasm_f32x4_splat(1.0f));
    s = wasm_f32x4_mul(r, sp);
    v128_t cp = wasm_f32x4_splat(-1.1470745597729725e-11f);
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(2.08767569878681e-09f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(-2.7557313700e-07f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(2.4801587302e-05f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(-1.3888888889e-03f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(4.1666666667e-02f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(-0.5f));
    cp = wasm_f32x4_add(wasm_f32x4_mul(cp, r2), wasm_f32x4_splat(1.0f));
    c = cp;
    v128_t odd = wasm_i32x4_eq(wasm_v128_and(ki, wasm_i32x4_splat(1)), wasm_i32x4_splat(1));
    v128_t two = wasm_i32x4_eq(wasm_v128_and(ki, wasm_i32x4_splat(2)), wasm_i32x4_splat(2));
    v128_t s_abs = wasm_v128_bitselect(c, s, odd);
    v128_t c_abs = wasm_v128_bitselect(s, c, odd);
    v128_t neg1 = wasm_f32x4_splat(-1.0f);
    s = wasm_v128_bitselect(wasm_f32x4_mul(s_abs, neg1), s_abs, two);
    c = wasm_v128_bitselect(wasm_f32x4_mul(c_abs, neg1), c_abs, wasm_v128_xor(odd, two));
}

inline float hsum128(v128_t v) {
    float s[4];
    wasm_v128_store(s, v);
    return (s[0] + s[1]) + (s[2] + s[3]);
}
#endif

inline void silu_vec(float* x, int n) {
#if CTTS_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = fast_expf_avx2(_mm256_sub_ps(zero, v));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
    for (; i < n; ++i) x[i] = silu(x[i]);
#elif CTTS_WASM_SIMD
    const v128_t one = wasm_f32x4_splat(1.0f);
    const v128_t zero = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        v128_t e = fast_expf_wasm(wasm_f32x4_sub(zero, v));
        wasm_v128_store(x + i, wasm_f32x4_div(v, wasm_f32x4_add(one, e)));
    }
    for (; i < n; ++i) x[i] = silu(x[i]);
#else
    for (int i = 0; i < n; ++i) x[i] = silu(x[i]);
#endif
}

inline void swiglu_vec(float* dst, const float* row, int ff) {
#if CTTS_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= ff; d += 8) {
        __m256 g = _mm256_loadu_ps(row + d);
        __m256 u = _mm256_loadu_ps(row + ff + d);
        __m256 e = fast_expf_avx2(_mm256_sub_ps(zero, g));
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(s, u));
    }
    for (; d < ff; ++d) dst[d] = silu(row[d]) * row[d + ff];
#elif CTTS_WASM_SIMD
    const v128_t one = wasm_f32x4_splat(1.0f);
    const v128_t zero = wasm_f32x4_splat(0.0f);
    int d = 0;
    for (; d + 4 <= ff; d += 4) {
        v128_t g = wasm_v128_load(row + d);
        v128_t u = wasm_v128_load(row + ff + d);
        v128_t e = fast_expf_wasm(wasm_f32x4_sub(zero, g));
        v128_t s = wasm_f32x4_div(g, wasm_f32x4_add(one, e));
        wasm_v128_store(dst + d, wasm_f32x4_mul(s, u));
    }
    for (; d < ff; ++d) dst[d] = silu(row[d]) * row[d + ff];
#else
    for (int d = 0; d < ff; ++d) dst[d] = silu(row[d]) * row[d + ff];
#endif
}

#if CTTS_AVX2
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

inline float dot_f32(const float* a, const float* b, int n) {
#if CTTS_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif CTTS_WASM_SIMD
    v128_t acc0 = wasm_f32x4_splat(0.0f), acc1 = wasm_f32x4_splat(0.0f);
    v128_t acc2 = wasm_f32x4_splat(0.0f), acc3 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
        acc2 = wasm_f32x4_add(acc2, wasm_f32x4_mul(wasm_v128_load(a + i + 8), wasm_v128_load(b + i + 8)));
        acc3 = wasm_f32x4_add(acc3, wasm_f32x4_mul(wasm_v128_load(a + i + 12), wasm_v128_load(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    float sum = hsum128(wasm_f32x4_add(wasm_f32x4_add(acc0, acc1), wasm_f32x4_add(acc2, acc3)));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

// In-place softmax exp: scores[i] = exp(scores[i] - max_s); returns sum.
inline float softmax_exp(float* scores, int n, float max_s) {
#if CTTS_AVX2
    const __m256 vmax = _mm256_set1_ps(max_s);
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = fast_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + i), vmax));
        _mm256_storeu_ps(scores + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = hsum256(vsum);
    for (; i < n; ++i) { float e = fast_expf(scores[i] - max_s); scores[i] = e; sum += e; }
    return sum;
#elif CTTS_WASM_SIMD
    const v128_t vmax = wasm_f32x4_splat(max_s);
    v128_t vsum = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t e = fast_expf_wasm(wasm_f32x4_sub(wasm_v128_load(scores + i), vmax));
        wasm_v128_store(scores + i, e);
        vsum = wasm_f32x4_add(vsum, e);
    }
    float sum = hsum128(vsum);
    for (; i < n; ++i) { float e = fast_expf(scores[i] - max_s); scores[i] = e; sum += e; }
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { float e = fast_expf(scores[i] - max_s); scores[i] = e; sum += e; }
    return sum;
#endif
}

// y[d] += a * v[d]
inline void axpy_row(float* y, const float* v, float a, int n) {
#if CTTS_AVX2
    const __m256 va = _mm256_set1_ps(a);
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(y + d, _mm256_fmadd_ps(va, _mm256_loadu_ps(v + d), _mm256_loadu_ps(y + d)));
    }
    for (; d < n; ++d) y[d] += a * v[d];
#elif CTTS_WASM_SIMD
    const v128_t va = wasm_f32x4_splat(a);
    int d = 0;
    for (; d + 4 <= n; d += 4) {
        wasm_v128_store(y + d, wasm_f32x4_add(wasm_v128_load(y + d),
            wasm_f32x4_mul(va, wasm_v128_load(v + d))));
    }
    for (; d < n; ++d) y[d] += a * v[d];
#else
    for (int d = 0; d < n; ++d) y[d] += a * v[d];
#endif
}

// dst[d] = src[d] + a * v[d]
inline void proj_row(float* dst, const float* src, const float* v, float a, int n) {
#if CTTS_AVX2
    const __m256 va = _mm256_set1_ps(a);
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(va, _mm256_loadu_ps(v + d), _mm256_loadu_ps(src + d)));
    }
    for (; d < n; ++d) dst[d] = src[d] + a * v[d];
#elif CTTS_WASM_SIMD
    const v128_t va = wasm_f32x4_splat(a);
    int d = 0;
    for (; d + 4 <= n; d += 4) {
        wasm_v128_store(dst + d, wasm_f32x4_add(wasm_v128_load(src + d),
            wasm_f32x4_mul(va, wasm_v128_load(v + d))));
    }
    for (; d < n; ++d) dst[d] = src[d] + a * v[d];
#else
    for (int d = 0; d < n; ++d) dst[d] = src[d] + a * v[d];
#endif
}

// 64-bit AVX2/FMA 4x3 register-blocked SGEMM (uses 12 acc YMM + 4 temp = all 16 YMM!)
// y[T, out_dim] = x[T, in_dim] @ W[out_dim, in_dim]^T + b[out_dim]
inline void linear_f32(const float* x, int T, int in_dim,
                       const float* w, const float* b, int out_dim,
                       float* y) {
#if CTTS_AVX2 && (defined(__x86_64__) || defined(_M_X64))
    // Outer loop over output tiles (keeps weight slice hot in L1 across all T frames!)
    const int O_BLK = 24;
    for (int ob = 0; ob < out_dim; ob += O_BLK) {
        int o_end = std::min(out_dim, ob + O_BLK);
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float* x0 = x + (t + 0) * in_dim;
            const float* x1 = x + (t + 1) * in_dim;
            const float* x2 = x + (t + 2) * in_dim;
            const float* x3 = x + (t + 3) * in_dim;
            float* y0 = y + (t + 0) * out_dim;
            float* y1 = y + (t + 1) * out_dim;
            float* y2 = y + (t + 2) * out_dim;
            float* y3 = y + (t + 3) * out_dim;
            int o = ob;
            for (; o + 3 <= o_end; o += 3) {
                const float* w0 = w + (o + 0) * in_dim;
                const float* w1 = w + (o + 1) * in_dim;
                const float* w2 = w + (o + 2) * in_dim;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= in_dim; k += 8) {
                    __m256 vw0 = _mm256_loadu_ps(w0 + k);
                    __m256 vw1 = _mm256_loadu_ps(w1 + k);
                    __m256 vw2 = _mm256_loadu_ps(w2 + k);
                    __m256 vx = _mm256_loadu_ps(x0 + k);
                    a00 = _mm256_fmadd_ps(vx, vw0, a00);
                    a01 = _mm256_fmadd_ps(vx, vw1, a01);
                    a02 = _mm256_fmadd_ps(vx, vw2, a02);
                    vx = _mm256_loadu_ps(x1 + k);
                    a10 = _mm256_fmadd_ps(vx, vw0, a10);
                    a11 = _mm256_fmadd_ps(vx, vw1, a11);
                    a12 = _mm256_fmadd_ps(vx, vw2, a12);
                    vx = _mm256_loadu_ps(x2 + k);
                    a20 = _mm256_fmadd_ps(vx, vw0, a20);
                    a21 = _mm256_fmadd_ps(vx, vw1, a21);
                    a22 = _mm256_fmadd_ps(vx, vw2, a22);
                    vx = _mm256_loadu_ps(x3 + k);
                    a30 = _mm256_fmadd_ps(vx, vw0, a30);
                    a31 = _mm256_fmadd_ps(vx, vw1, a31);
                    a32 = _mm256_fmadd_ps(vx, vw2, a32);
                }
                float b0 = b ? b[o + 0] : 0.0f;
                float b1 = b ? b[o + 1] : 0.0f;
                float b2 = b ? b[o + 2] : 0.0f;
                float s00 = hsum256(a00) + b0, s01 = hsum256(a01) + b1, s02 = hsum256(a02) + b2;
                float s10 = hsum256(a10) + b0, s11 = hsum256(a11) + b1, s12 = hsum256(a12) + b2;
                float s20 = hsum256(a20) + b0, s21 = hsum256(a21) + b1, s22 = hsum256(a22) + b2;
                float s30 = hsum256(a30) + b0, s31 = hsum256(a31) + b1, s32 = hsum256(a32) + b2;
                for (; k < in_dim; ++k) {
                    float vw0 = w0[k], vw1 = w1[k], vw2 = w2[k];
                    s00 += x0[k] * vw0; s01 += x0[k] * vw1; s02 += x0[k] * vw2;
                    s10 += x1[k] * vw0; s11 += x1[k] * vw1; s12 += x1[k] * vw2;
                    s20 += x2[k] * vw0; s21 += x2[k] * vw1; s22 += x2[k] * vw2;
                    s30 += x3[k] * vw0; s31 += x3[k] * vw1; s32 += x3[k] * vw2;
                }
                y0[o + 0] = s00; y0[o + 1] = s01; y0[o + 2] = s02;
                y1[o + 0] = s10; y1[o + 1] = s11; y1[o + 2] = s12;
                y2[o + 0] = s20; y2[o + 1] = s21; y2[o + 2] = s22;
                y3[o + 0] = s30; y3[o + 1] = s31; y3[o + 2] = s32;
            }
            for (; o < o_end; ++o) {
                const float* wo = w + o * in_dim;
                float bv = b ? b[o] : 0.0f;
                y0[o] = bv + dot_f32(x0, wo, in_dim);
                y1[o] = bv + dot_f32(x1, wo, in_dim);
                y2[o] = bv + dot_f32(x2, wo, in_dim);
                y3[o] = bv + dot_f32(x3, wo, in_dim);
            }
        }
        for (; t < T; ++t) {
            const float* xt = x + t * in_dim;
            float* yt = y + t * out_dim;
            for (int o = ob; o < o_end; ++o) {
                yt[o] = (b ? b[o] : 0.0f) + dot_f32(xt, w + o * in_dim, in_dim);
            }
        }
    }
#elif CTTS_WASM_SIMD
    // 4x4 register-blocked SGEMM over SIMD128 (x8 loads feed 16 accumulators).
    const int O_BLK = 16;
    const v128_t zero = wasm_f32x4_splat(0.0f);
    for (int ob = 0; ob < out_dim; ob += O_BLK) {
        const int o_end = std::min(out_dim, ob + O_BLK);
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float* x0 = x + (t + 0) * in_dim;
            const float* x1 = x + (t + 1) * in_dim;
            const float* x2 = x + (t + 2) * in_dim;
            const float* x3 = x + (t + 3) * in_dim;
            float* y0 = y + (t + 0) * out_dim;
            float* y1 = y + (t + 1) * out_dim;
            float* y2 = y + (t + 2) * out_dim;
            float* y3 = y + (t + 3) * out_dim;
            int o = ob;
            for (; o + 4 <= o_end; o += 4) {
                const float* w0 = w + (o + 0) * in_dim;
                const float* w1 = w + (o + 1) * in_dim;
                const float* w2 = w + (o + 2) * in_dim;
                const float* w3 = w + (o + 3) * in_dim;
                v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero;
                v128_t a10 = zero, a11 = zero, a12 = zero, a13 = zero;
                v128_t a20 = zero, a21 = zero, a22 = zero, a23 = zero;
                v128_t a30 = zero, a31 = zero, a32 = zero, a33 = zero;
                int k = 0;
                for (; k + 4 <= in_dim; k += 4) {
                    v128_t vx0 = wasm_v128_load(x0 + k);
                    v128_t vx1 = wasm_v128_load(x1 + k);
                    v128_t vx2 = wasm_v128_load(x2 + k);
                    v128_t vx3 = wasm_v128_load(x3 + k);
                    v128_t vw0 = wasm_v128_load(w0 + k);
                    v128_t vw1 = wasm_v128_load(w1 + k);
                    v128_t vw2 = wasm_v128_load(w2 + k);
                    v128_t vw3 = wasm_v128_load(w3 + k);
                    a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(vx0, vw0));
                    a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(vx0, vw1));
                    a02 = wasm_f32x4_add(a02, wasm_f32x4_mul(vx0, vw2));
                    a03 = wasm_f32x4_add(a03, wasm_f32x4_mul(vx0, vw3));
                    a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(vx1, vw0));
                    a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(vx1, vw1));
                    a12 = wasm_f32x4_add(a12, wasm_f32x4_mul(vx1, vw2));
                    a13 = wasm_f32x4_add(a13, wasm_f32x4_mul(vx1, vw3));
                    a20 = wasm_f32x4_add(a20, wasm_f32x4_mul(vx2, vw0));
                    a21 = wasm_f32x4_add(a21, wasm_f32x4_mul(vx2, vw1));
                    a22 = wasm_f32x4_add(a22, wasm_f32x4_mul(vx2, vw2));
                    a23 = wasm_f32x4_add(a23, wasm_f32x4_mul(vx2, vw3));
                    a30 = wasm_f32x4_add(a30, wasm_f32x4_mul(vx3, vw0));
                    a31 = wasm_f32x4_add(a31, wasm_f32x4_mul(vx3, vw1));
                    a32 = wasm_f32x4_add(a32, wasm_f32x4_mul(vx3, vw2));
                    a33 = wasm_f32x4_add(a33, wasm_f32x4_mul(vx3, vw3));
                }
                float b0 = b ? b[o + 0] : 0.0f, b1 = b ? b[o + 1] : 0.0f;
                float b2 = b ? b[o + 2] : 0.0f, b3 = b ? b[o + 3] : 0.0f;
                float s00 = hsum128(a00) + b0, s01 = hsum128(a01) + b1;
                float s02 = hsum128(a02) + b2, s03 = hsum128(a03) + b3;
                float s10 = hsum128(a10) + b0, s11 = hsum128(a11) + b1;
                float s12 = hsum128(a12) + b2, s13 = hsum128(a13) + b3;
                float s20 = hsum128(a20) + b0, s21 = hsum128(a21) + b1;
                float s22 = hsum128(a22) + b2, s23 = hsum128(a23) + b3;
                float s30 = hsum128(a30) + b0, s31 = hsum128(a31) + b1;
                float s32 = hsum128(a32) + b2, s33 = hsum128(a33) + b3;
                for (; k < in_dim; ++k) {
                    float vw0 = w0[k], vw1 = w1[k], vw2 = w2[k], vw3 = w3[k];
                    s00 += x0[k] * vw0; s01 += x0[k] * vw1; s02 += x0[k] * vw2; s03 += x0[k] * vw3;
                    s10 += x1[k] * vw0; s11 += x1[k] * vw1; s12 += x1[k] * vw2; s13 += x1[k] * vw3;
                    s20 += x2[k] * vw0; s21 += x2[k] * vw1; s22 += x2[k] * vw2; s23 += x2[k] * vw3;
                    s30 += x3[k] * vw0; s31 += x3[k] * vw1; s32 += x3[k] * vw2; s33 += x3[k] * vw3;
                }
                y0[o + 0] = s00; y0[o + 1] = s01; y0[o + 2] = s02; y0[o + 3] = s03;
                y1[o + 0] = s10; y1[o + 1] = s11; y1[o + 2] = s12; y1[o + 3] = s13;
                y2[o + 0] = s20; y2[o + 1] = s21; y2[o + 2] = s22; y2[o + 3] = s23;
                y3[o + 0] = s30; y3[o + 1] = s31; y3[o + 2] = s32; y3[o + 3] = s33;
            }
            for (; o < o_end; ++o) {
                const float* wo = w + o * in_dim;
                float bv = b ? b[o] : 0.0f;
                y0[o] = bv + dot_f32(x0, wo, in_dim);
                y1[o] = bv + dot_f32(x1, wo, in_dim);
                y2[o] = bv + dot_f32(x2, wo, in_dim);
                y3[o] = bv + dot_f32(x3, wo, in_dim);
            }
        }
        for (; t < T; ++t) {
            const float* xt = x + t * in_dim;
            float* yt = y + t * out_dim;
            for (int o = ob; o < o_end; ++o) {
                yt[o] = (b ? b[o] : 0.0f) + dot_f32(xt, w + o * in_dim, in_dim);
            }
        }
    }
#else
    for (int t = 0; t < T; ++t) {
        const float* xt = x + t * in_dim;
        float* yt = y + t * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            yt[o] = (b ? b[o] : 0.0f) + dot_f32(xt, w + o * in_dim, in_dim);
        }
    }
#endif
}

// Zero-alloc reusable horizontal sum for __m256i (8 x int32 -> int32)
#if CTTS_AVX2
inline int32_t hsum256_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}
#endif

// True INT8xINT8 AVX2 GEMM using _mm256_maddubs_epi16 + _mm256_madd_epi16!
// Quantizes each activation row X[t] dynamically to uint8 = round(x / x_sc) + 128.
// Exact identity: sum(x_u8 * w_i8) - 128*sum(w_i8) == sum(x_i8 * w_i8).
inline void linear_tensor_slice(const float* x, int T, int in_dim,
                                const Tensor& W, const float* b, int out_dim,
                                float* y) {
#if !CTTS_AVX2 && !CTTS_WASM_SIMD
    if (W.dtype == 1 && !W.data.empty()) {  // dequantized at load; skip dead quantize loop below
        linear_f32(x, T, in_dim, W.data.data(), b, out_dim, y);
        return;
    }
#endif
    if (W.dtype == 1 && !W.qdata.empty() && in_dim >= 32) {
        // Dynamic per-row activation quantization into a zero-alloc scratch buffer!
        static thread_local std::vector<uint8_t> x_u8;
        static thread_local std::vector<float> x_sc;
        const int pad_k = (in_dim + 31) & ~31;
        x_u8.resize(static_cast<size_t>(T) * pad_k);
        x_sc.resize(T);

        for (int t = 0; t < T; ++t) {
            const float* xt = x + t * in_dim;
            float max_abs = 0.0f;
#if CTTS_AVX2
            __m256 vmax = _mm256_setzero_ps();
            const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            int k = 0;
            for (; k + 8 <= in_dim; k += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(xt + k), absmask));
            }
            float tmp[8];
            _mm256_storeu_ps(tmp, vmax);
            for (int i = 0; i < 8; ++i) if (tmp[i] > max_abs) max_abs = tmp[i];
            for (; k < in_dim; ++k) { float a = std::fabs(xt[k]); if (a > max_abs) max_abs = a; }
#else
            for (int k = 0; k < in_dim; ++k) { float a = std::fabs(xt[k]); if (a > max_abs) max_abs = a; }
#endif
            float sc = std::max(max_abs / 127.0f, 1e-8f);
            float inv_sc = 1.0f / sc;
            x_sc[t] = sc;
            uint8_t* dst = x_u8.data() + static_cast<size_t>(t) * pad_k;
#if CTTS_AVX2
            {   // Vectorized round-to-nearest quantize (cvtps matches lrintf
                // MXCSR rounding); offset by 128, packus saturates to [0,255].
                const __m256 vinv = _mm256_set1_ps(inv_sc);
                const __m256i v128 = _mm256_set1_epi32(128);
                int k = 0;
                for (; k + 8 <= in_dim; k += 8) {
                    __m256i q = _mm256_add_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xt + k), vinv)), v128);
                    __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + k), _mm_packus_epi16(p16, p16));
                }
                for (; k < in_dim; ++k) {
                    int q = static_cast<int>(std::lrintf(xt[k] * inv_sc)) + 128;
                    dst[k] = static_cast<uint8_t>(q < 1 ? 1 : (q > 255 ? 255 : q));
                }
            }
#else
            for (int k = 0; k < in_dim; ++k) {
                int q = static_cast<int>(std::lrintf(xt[k] * inv_sc)) + 128;
                dst[k] = static_cast<uint8_t>(q < 1 ? 1 : (q > 255 ? 255 : q));
            }
#endif
            for (int k = in_dim; k < pad_k; ++k) dst[k] = 128;
        }

#if CTTS_WASM_SIMD
        // Wasm int8 GEMM: same identity as the AVX2 maddubs path, via
        // widening u8/i8 to i16x8 + i32x4 dot (16 MACs per dot).
        {
            auto dot16 = [](const uint8_t* xp, const int8_t* wp, v128_t acc) -> v128_t {
                v128_t xv = wasm_v128_load(xp);
                v128_t wv = wasm_v128_load(wp);
                v128_t lo = wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(xv), wasm_i16x8_extend_low_i8x16(wv));
                v128_t hi = wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(xv), wasm_i16x8_extend_high_i8x16(wv));
                return wasm_i32x4_add(acc, wasm_i32x4_add(lo, hi));
            };
            auto hsum_i32 = [](v128_t v) {
                int32_t s[4];
                wasm_v128_store(s, v);
                return (s[0] + s[1]) + (s[2] + s[3]);
            };
            const int w_stride = static_cast<int>(W.pad_cols);
            const int O_BLK = 16;
            const v128_t izero = wasm_i32x4_splat(0);
            for (int ob = 0; ob < out_dim; ob += O_BLK) {
                int o_end = std::min(out_dim, ob + O_BLK);
                int t = 0;
                for (; t + 4 <= T; t += 4) {
                    const uint8_t* x0 = x_u8.data() + (t + 0) * pad_k;
                    const uint8_t* x1 = x_u8.data() + (t + 1) * pad_k;
                    const uint8_t* x2 = x_u8.data() + (t + 2) * pad_k;
                    const uint8_t* x3 = x_u8.data() + (t + 3) * pad_k;
                    float s0 = x_sc[t + 0], s1 = x_sc[t + 1], s2 = x_sc[t + 2], s3 = x_sc[t + 3];
                    float* y0 = y + (t + 0) * out_dim;
                    float* y1 = y + (t + 1) * out_dim;
                    float* y2 = y + (t + 2) * out_dim;
                    float* y3 = y + (t + 3) * out_dim;
                    int o = ob;
                    for (; o + 2 <= o_end; o += 2) {
                        const int8_t* w0 = W.qdata.data() + (o + 0) * w_stride;
                        const int8_t* w1 = W.qdata.data() + (o + 1) * w_stride;
                        v128_t a00 = izero, a01 = izero, a10 = izero, a11 = izero;
                        v128_t a20 = izero, a21 = izero, a30 = izero, a31 = izero;
                        for (int k = 0; k < pad_k; k += 16) {
                            a00 = dot16(x0 + k, w0 + k, a00);
                            a01 = dot16(x0 + k, w1 + k, a01);
                            a10 = dot16(x1 + k, w0 + k, a10);
                            a11 = dot16(x1 + k, w1 + k, a11);
                            a20 = dot16(x2 + k, w0 + k, a20);
                            a21 = dot16(x2 + k, w1 + k, a21);
                            a30 = dot16(x3 + k, w0 + k, a30);
                            a31 = dot16(x3 + k, w1 + k, a31);
                        }
                        float ws0 = W.qscales[o + 0], ws1 = W.qscales[o + 1];
                        float b0 = b ? b[o + 0] : 0.0f, b1 = b ? b[o + 1] : 0.0f;
                        y0[o + 0] = b0 + (hsum_i32(a00) - W.qrow_sum[o + 0]) * s0 * ws0;
                        y0[o + 1] = b1 + (hsum_i32(a01) - W.qrow_sum[o + 1]) * s0 * ws1;
                        y1[o + 0] = b0 + (hsum_i32(a10) - W.qrow_sum[o + 0]) * s1 * ws0;
                        y1[o + 1] = b1 + (hsum_i32(a11) - W.qrow_sum[o + 1]) * s1 * ws1;
                        y2[o + 0] = b0 + (hsum_i32(a20) - W.qrow_sum[o + 0]) * s2 * ws0;
                        y2[o + 1] = b1 + (hsum_i32(a21) - W.qrow_sum[o + 1]) * s2 * ws1;
                        y3[o + 0] = b0 + (hsum_i32(a30) - W.qrow_sum[o + 0]) * s3 * ws0;
                        y3[o + 1] = b1 + (hsum_i32(a31) - W.qrow_sum[o + 1]) * s3 * ws1;
                    }
                    for (; o < o_end; ++o) {
                        const int8_t* wo = W.qdata.data() + o * w_stride;
                        v128_t a0 = izero, a1 = izero, a2 = izero, a3 = izero;
                        for (int k = 0; k < pad_k; k += 16) {
                            a0 = dot16(x0 + k, wo + k, a0);
                            a1 = dot16(x1 + k, wo + k, a1);
                            a2 = dot16(x2 + k, wo + k, a2);
                            a3 = dot16(x3 + k, wo + k, a3);
                        }
                        float ws = W.qscales[o], bv = b ? b[o] : 0.0f;
                        y0[o] = bv + (hsum_i32(a0) - W.qrow_sum[o]) * s0 * ws;
                        y1[o] = bv + (hsum_i32(a1) - W.qrow_sum[o]) * s1 * ws;
                        y2[o] = bv + (hsum_i32(a2) - W.qrow_sum[o]) * s2 * ws;
                        y3[o] = bv + (hsum_i32(a3) - W.qrow_sum[o]) * s3 * ws;
                    }
                }
                for (; t < T; ++t) {
                    const uint8_t* xt = x_u8.data() + t * pad_k;
                    float ts = x_sc[t];
                    float* yt = y + t * out_dim;
                    for (int o = ob; o < o_end; ++o) {
                        const int8_t* wo = W.qdata.data() + o * w_stride;
                        v128_t acc = izero;
                        for (int k = 0; k < pad_k; k += 16) acc = dot16(xt + k, wo + k, acc);
                        yt[o] = (b ? b[o] : 0.0f) + (hsum_i32(acc) - W.qrow_sum[o]) * ts * W.qscales[o];
                    }
                }
            }
            return;
        }
#endif

#if CTTS_AVX2 && (defined(__x86_64__) || defined(_M_X64))
        // W.qdata is [out_dim, pad_k] zero-padded to 32-byte rows; x_u8 is padded with 128.
        // Zero scalar tail loop inside inner vpmaddubsw kernel!
        const __m256i ones16 = _mm256_set1_epi16(1);
        const int w_stride = static_cast<int>(W.pad_cols);
        const int O_BLK = 16;
        for (int ob = 0; ob < out_dim; ob += O_BLK) {
            int o_end = std::min(out_dim, ob + O_BLK);
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                const uint8_t* x0 = x_u8.data() + static_cast<size_t>(t + 0) * pad_k;
                const uint8_t* x1 = x_u8.data() + static_cast<size_t>(t + 1) * pad_k;
                const uint8_t* x2 = x_u8.data() + static_cast<size_t>(t + 2) * pad_k;
                const uint8_t* x3 = x_u8.data() + static_cast<size_t>(t + 3) * pad_k;
                float s0 = x_sc[t + 0], s1 = x_sc[t + 1], s2 = x_sc[t + 2], s3 = x_sc[t + 3];
                float* y0 = y + (t + 0) * out_dim;
                float* y1 = y + (t + 1) * out_dim;
                float* y2 = y + (t + 2) * out_dim;
                float* y3 = y + (t + 3) * out_dim;
                int o = ob;
                for (; o + 2 <= o_end; o += 2) {
                    const int8_t* w0 = W.qdata.data() + static_cast<size_t>(o + 0) * w_stride;
                    const int8_t* w1 = W.qdata.data() + static_cast<size_t>(o + 1) * w_stride;
                    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
                    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
                    __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
                    __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
                    for (int k = 0; k < pad_k; k += 32) {
                        __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k));
                        __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k));
                        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k));
                        a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw0), ones16));
                        a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw1), ones16));
                        vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + k));
                        a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw0), ones16));
                        a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw1), ones16));
                        vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + k));
                        a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw0), ones16));
                        a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw1), ones16));
                        vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + k));
                        a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw0), ones16));
                        a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw1), ones16));
                    }
                    int32_t i00 = hsum256_i32(a00) - W.qrow_sum[o + 0];
                    int32_t i01 = hsum256_i32(a01) - W.qrow_sum[o + 1];
                    int32_t i10 = hsum256_i32(a10) - W.qrow_sum[o + 0];
                    int32_t i11 = hsum256_i32(a11) - W.qrow_sum[o + 1];
                    int32_t i20 = hsum256_i32(a20) - W.qrow_sum[o + 0];
                    int32_t i21 = hsum256_i32(a21) - W.qrow_sum[o + 1];
                    int32_t i30 = hsum256_i32(a30) - W.qrow_sum[o + 0];
                    int32_t i31 = hsum256_i32(a31) - W.qrow_sum[o + 1];
                    float ws0 = W.qscales[o + 0], ws1 = W.qscales[o + 1];
                    float b0 = b ? b[o + 0] : 0.0f, b1 = b ? b[o + 1] : 0.0f;
                    y0[o + 0] = b0 + i00 * s0 * ws0; y0[o + 1] = b1 + i01 * s0 * ws1;
                    y1[o + 0] = b0 + i10 * s1 * ws0; y1[o + 1] = b1 + i11 * s1 * ws1;
                    y2[o + 0] = b0 + i20 * s2 * ws0; y2[o + 1] = b1 + i21 * s2 * ws1;
                    y3[o + 0] = b0 + i30 * s3 * ws0; y3[o + 1] = b1 + i31 * s3 * ws1;
                }
                for (; o < o_end; ++o) {
                    const int8_t* wo = W.qdata.data() + static_cast<size_t>(o) * w_stride;
                    float ws = W.qscales[o], bv = b ? b[o] : 0.0f;
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                    for (int k = 0; k < pad_k; k += 32) {
                        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wo + k));
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k)), vw), ones16));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + k)), vw), ones16));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + k)), vw), ones16));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + k)), vw), ones16));
                    }
                    y0[o] = bv + (hsum256_i32(a0) - W.qrow_sum[o]) * s0 * ws;
                    y1[o] = bv + (hsum256_i32(a1) - W.qrow_sum[o]) * s1 * ws;
                    y2[o] = bv + (hsum256_i32(a2) - W.qrow_sum[o]) * s2 * ws;
                    y3[o] = bv + (hsum256_i32(a3) - W.qrow_sum[o]) * s3 * ws;
                }
            }
            for (; t < T; ++t) {
                const uint8_t* xt = x_u8.data() + static_cast<size_t>(t) * pad_k;
                float ts = x_sc[t];
                float* yt = y + t * out_dim;
                for (int o = ob; o < o_end; ++o) {
                    const int8_t* wo = W.qdata.data() + static_cast<size_t>(o) * w_stride;
                    __m256i acc = _mm256_setzero_si256();
                    for (int k = 0; k < pad_k; k += 32) {
                        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + k));
                        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wo + k));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw), ones16));
                    }
                    yt[o] = (b ? b[o] : 0.0f) + (hsum256_i32(acc) - W.qrow_sum[o]) * ts * W.qscales[o];
                }
            }
        }
        return;
#endif
    }
    linear_f32(x, T, in_dim, W.data.data(), b, out_dim, y);
}

inline void linear_tensor(const float* x, int T, int in_dim,
                          const Tensor& W, const float* b, int out_dim,
                          float* y) {
    const int64_t ops = static_cast<int64_t>(T) * out_dim * in_dim;
    if (g_pool.num_threads() > 1 && T >= 32 && ops >= 2000000) {
        g_pool.parallel_for(T, [&](int t0, int t1) {
            linear_tensor_slice(x + static_cast<size_t>(t0) * in_dim,
                                t1 - t0, in_dim, W, b, out_dim,
                                y + static_cast<size_t>(t0) * out_dim);
        });
        return;
    }
    linear_tensor_slice(x, T, in_dim, W, b, out_dim, y);
}

inline void layernorm_f32(const float* x, int T, int dim,
                          const float* w, const float* b, float eps,
                          float* y) {
    const float inv = 1.0f / static_cast<float>(dim);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + t * dim;
        float* yt = y + t * dim;
#if CTTS_AVX2
        __m256 vsum = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= dim; d += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(xt + d));
        float mean = hsum256(vsum);
        for (; d < dim; ++d) mean += xt[d];
        mean *= inv;
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 c = _mm256_sub_ps(_mm256_loadu_ps(xt + d), vmean);
            vvar = _mm256_fmadd_ps(c, c, vvar);
        }
        float var = hsum256(vvar);
        for (; d < dim; ++d) { float c = xt[d] - mean; var += c * c; }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        __m256 vrstd = _mm256_set1_ps(rstd);
        d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xt + d), vmean), vrstd);
            _mm256_storeu_ps(yt + d, _mm256_fmadd_ps(xn, _mm256_loadu_ps(w + d), _mm256_loadu_ps(b + d)));
        }
        for (; d < dim; ++d) yt[d] = (xt[d] - mean) * rstd * w[d] + b[d];
#elif CTTS_WASM_SIMD
        v128_t vsum = wasm_f32x4_splat(0.0f);
        int d = 0;
        for (; d + 4 <= dim; d += 4) vsum = wasm_f32x4_add(vsum, wasm_v128_load(xt + d));
        float mean = hsum128(vsum);
        for (; d < dim; ++d) mean += xt[d];
        mean *= inv;
        v128_t vmean = wasm_f32x4_splat(mean);
        v128_t vvar = wasm_f32x4_splat(0.0f);
        d = 0;
        for (; d + 4 <= dim; d += 4) {
            v128_t c = wasm_f32x4_sub(wasm_v128_load(xt + d), vmean);
            vvar = wasm_f32x4_add(vvar, wasm_f32x4_mul(c, c));
        }
        float var = hsum128(vvar);
        for (; d < dim; ++d) { float c = xt[d] - mean; var += c * c; }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        v128_t vrstd = wasm_f32x4_splat(rstd);
        d = 0;
        for (; d + 4 <= dim; d += 4) {
            v128_t xn = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(xt + d), vmean), vrstd);
            wasm_v128_store(yt + d, wasm_f32x4_add(wasm_f32x4_mul(xn, wasm_v128_load(w + d)), wasm_v128_load(b + d)));
        }
        for (; d < dim; ++d) yt[d] = (xt[d] - mean) * rstd * w[d] + b[d];
#else
        float mean = 0.0f;
        for (int d = 0; d < dim; ++d) mean += xt[d];
        mean *= inv;
        float var = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float c = xt[d] - mean;
            var += c * c;
        }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        for (int d = 0; d < dim; ++d) {
            yt[d] = (xt[d] - mean) * rstd * w[d] + b[d];
        }
#endif
    }
}

// Fused: y = layernorm(x + loop_emb) * (1 + sc) + sh  (saves 2 full T*dim passes + h_tmp buffer)
inline void add_layernorm_film_f32(const float* x, const float* loop_emb, int T, int dim,
                                   const float* w, const float* b,
                                   const float* sc, const float* sh,
                                   float eps, float* y) {
    float eff_w[256], eff_b[256], row_tmp[256];
    const bool use_fold = (dim <= 256);
    if (use_fold && sc && sh) {
        for (int d = 0; d < dim; ++d) {
            float g = 1.0f + sc[d];
            eff_w[d] = w[d] * g;
            eff_b[d] = b[d] * g + sh[d];
        }
    }
    const float* fw = (use_fold && sc && sh) ? eff_w : w;
    const float* fb = (use_fold && sc && sh) ? eff_b : b;
    const float inv = 1.0f / static_cast<float>(dim);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + t * dim;
        float* yt = y + t * dim;
        float* rt = use_fold ? row_tmp : yt;
#if CTTS_AVX2
        __m256 vsum = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 s = _mm256_add_ps(_mm256_loadu_ps(xt + d), _mm256_loadu_ps(loop_emb + d));
            _mm256_storeu_ps(rt + d, s);
            vsum = _mm256_add_ps(vsum, s);
        }
        float mean = hsum256(vsum);
        for (; d < dim; ++d) { float s = xt[d] + loop_emb[d]; rt[d] = s; mean += s; }
        mean *= inv;
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 c = _mm256_sub_ps(_mm256_loadu_ps(rt + d), vmean);
            vvar = _mm256_fmadd_ps(c, c, vvar);
        }
        float var = hsum256(vvar);
        for (; d < dim; ++d) { float c = rt[d] - mean; var += c * c; }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        __m256 vrstd = _mm256_set1_ps(rstd);
        d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(rt + d), vmean), vrstd);
            _mm256_storeu_ps(yt + d, _mm256_fmadd_ps(xn, _mm256_loadu_ps(fw + d), _mm256_loadu_ps(fb + d)));
        }
        for (; d < dim; ++d) yt[d] = (rt[d] - mean) * rstd * fw[d] + fb[d];
#elif CTTS_WASM_SIMD
        v128_t vsum = wasm_f32x4_splat(0.0f);
        int d = 0;
        for (; d + 4 <= dim; d += 4) {
            v128_t s = wasm_f32x4_add(wasm_v128_load(xt + d), wasm_v128_load(loop_emb + d));
            wasm_v128_store(rt + d, s);
            vsum = wasm_f32x4_add(vsum, s);
        }
        float mean = hsum128(vsum);
        for (; d < dim; ++d) { float s = xt[d] + loop_emb[d]; rt[d] = s; mean += s; }
        mean *= inv;
        v128_t vmean = wasm_f32x4_splat(mean);
        v128_t vvar = wasm_f32x4_splat(0.0f);
        d = 0;
        for (; d + 4 <= dim; d += 4) {
            v128_t c = wasm_f32x4_sub(wasm_v128_load(rt + d), vmean);
            vvar = wasm_f32x4_add(vvar, wasm_f32x4_mul(c, c));
        }
        float var = hsum128(vvar);
        for (; d < dim; ++d) { float c = rt[d] - mean; var += c * c; }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        v128_t vrstd = wasm_f32x4_splat(rstd);
        d = 0;
        for (; d + 4 <= dim; d += 4) {
            v128_t xn = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(rt + d), vmean), vrstd);
            wasm_v128_store(yt + d, wasm_f32x4_add(wasm_f32x4_mul(xn, wasm_v128_load(fw + d)), wasm_v128_load(fb + d)));
        }
        for (; d < dim; ++d) yt[d] = (rt[d] - mean) * rstd * fw[d] + fb[d];
#else
        float mean = 0.0f;
        for (int d = 0; d < dim; ++d) { float s = xt[d] + loop_emb[d]; rt[d] = s; mean += s; }
        mean *= inv;
        float var = 0.0f;
        for (int d = 0; d < dim; ++d) { float c = rt[d] - mean; var += c * c; }
        float rstd = 1.0f / std::sqrt(var * inv + eps);
        for (int d = 0; d < dim; ++d) yt[d] = (rt[d] - mean) * rstd * fw[d] + fb[d];
#endif
        if (!use_fold && sc && sh) {
            for (int d = 0; d < dim; ++d) yt[d] = yt[d] * (1.0f + sc[d]) + sh[d];
        }
    }
}

struct FFT512 {
    static constexpr int N = 512;
    int bitrev[N];
    float cos_fwd[9][N / 2];
    float sin_fwd[9][N / 2];

    FFT512() {
        for (int i = 0; i < N; ++i) {
            int r = 0, x = i;
            for (int b = 0; b < 9; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r;
        }
        for (int stage = 0; stage < 9; ++stage) {
            int half = 1 << stage;
            int step = half << 1;
            for (int k = 0; k < half; ++k) {
                double ang = -TWO_PI * static_cast<double>(k) / static_cast<double>(step);
                cos_fwd[stage][k] = static_cast<float>(std::cos(ang));
                sin_fwd[stage][k] = static_cast<float>(std::sin(ang));
            }
        }
    }

    void transform(float* re, float* im, bool inverse) const {
        for (int i = 0; i < N; ++i) {
            int j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        float sign = inverse ? -1.0f : 1.0f;
        for (int stage = 0; stage < 9; ++stage) {
            int half = 1 << stage;
            int step = half << 1;
            for (int base = 0; base < N; base += step) {
                for (int k = 0; k < half; ++k) {
                    float wr = cos_fwd[stage][k];
                    float wi = sin_fwd[stage][k] * sign;
                    int i0 = base + k;
                    int i1 = i0 + half;
                    float tr = wr * re[i1] - wi * im[i1];
                    float ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
            }
        }
        if (inverse) {
            const float inv = 1.0f / static_cast<float>(N);
            for (int i = 0; i < N; ++i) {
                re[i] *= inv;
                im[i] *= inv;
            }
        }
    }

    void rfft(const float* x, float* out_re, float* out_im) const {
        float re[N], im[N];
        for (int i = 0; i < N; ++i) { re[i] = x[i]; im[i] = 0.0f; }
        transform(re, im, false);
        for (int k = 0; k < N_BINS; ++k) { out_re[k] = re[k]; out_im[k] = im[k]; }
    }

    void irfft(const float* in_re, const float* in_im, float* out_x) const {
        float re[N], im[N];
        for (int k = 0; k < N_BINS; ++k) { re[k] = in_re[k]; im[k] = in_im[k]; }
        for (int k = 1; k < N_BINS - 1; ++k) { re[N - k] = in_re[k]; im[N - k] = -in_im[k]; }
        transform(re, im, true);
        for (int i = 0; i < N; ++i) out_x[i] = re[i];
    }
};

static const FFT512 g_fft512;

}  // namespace

const Tensor* Engine::get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool Engine::load_model(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Failed to open model file: " + path;
        return false;
    }
    std::streamsize sz = f.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(Header))) {
        if (err) *err = "Model file too small: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (err) *err = "Failed to read model file: " + path;
        return false;
    }
    return load_model_memory(buf.data(), buf.size(), err);
}

bool Engine::load_model_memory(const uint8_t* buf, size_t size, std::string* err) {
    double t0 = now_ms();
    if (!buf || size < sizeof(Header)) {
        if (err) *err = "Invalid model buffer";
        return false;
    }
    std::memcpy(&hdr_, buf, sizeof(Header));
    if (std::memcmp(hdr_.magic, "CTTS", 4) != 0 || hdr_.version != 1) {
        if (err) *err = "Invalid .ctts header";
        return false;
    }
    size_t pos = sizeof(Header);
    auto read_bytes = [&](void* dst, size_t n) -> bool {
        if (pos + n > size) return false;
        std::memcpy(dst, buf + pos, n);
        pos += n;
        return true;
    };

    struct DirEntry {
        std::string name;
        uint8_t dtype;
        std::vector<uint32_t> dims;
        uint64_t offset;
        uint64_t bytes;
    };
    std::vector<DirEntry> entries;
    entries.reserve(hdr_.num_tensors);
    for (uint32_t i = 0; i < hdr_.num_tensors; ++i) {
        DirEntry e;
        uint32_t nlen = 0;
        if (!read_bytes(&nlen, 4)) { if (err) *err = "Truncated directory"; return false; }
        e.name.resize(nlen);
        if (!read_bytes(&e.name[0], nlen)) { if (err) *err = "Truncated tensor name"; return false; }
        uint8_t ndim = 0;
        uint16_t resv = 0;
        if (!read_bytes(&e.dtype, 1) || !read_bytes(&ndim, 1) || !read_bytes(&resv, 2)) {
            if (err) *err = "Truncated tensor meta";
            return false;
        }
        e.dims.resize(ndim);
        for (uint8_t d = 0; d < ndim; ++d) {
            if (!read_bytes(&e.dims[d], 4)) { if (err) *err = "Truncated dims"; return false; }
        }
        if (!read_bytes(&e.offset, 8) || !read_bytes(&e.bytes, 8)) {
            if (err) *err = "Truncated offset/bytes";
            return false;
        }
        entries.push_back(std::move(e));
    }

    tensors_.clear();
    for (const auto& e : entries) {
        Tensor t;
        t.name = e.name;
        t.dtype = e.dtype;
        t.dims = e.dims;
        size_t numel = 1;
        for (uint32_t d : e.dims) numel *= d;

        if (e.offset + e.bytes > size) {
            if (err) *err = "Tensor payload out of bounds: " + e.name;
            return false;
        }
        const uint8_t* ptr = buf + e.offset;
        if (e.dtype == 0) {
            t.data.resize(numel);
            std::memcpy(t.data.data(), ptr, numel * sizeof(float));
        } else if (e.dtype == 1) {
            uint32_t rows = e.dims[0];
            size_t cols = numel / rows;
            uint32_t pad_cols = static_cast<uint32_t>((cols + 31) & ~static_cast<size_t>(31));
            t.pad_cols = pad_cols;
            t.qscales.resize(rows);
            t.qdata.assign(static_cast<size_t>(rows) * pad_cols, 0);
            t.qrow_sum.resize(rows);
            std::memcpy(t.qscales.data(), ptr, rows * sizeof(float));
            const int8_t* src_q = reinterpret_cast<const int8_t*>(ptr + rows * sizeof(float));
            // Without AVX2 (Wasm/ARM) there is no int8 GEMM kernel, so dequantize
            // into W.data here or linear_f32 would read an empty tensor.
            const bool need_f32 = (cols < 32) || (e.name == "voc.tilt_head.weight") || !CTTS_AVX2;
            if (need_f32) t.data.resize(numel);
            for (uint32_t r = 0; r < rows; ++r) {
                const int8_t* qr = src_q + r * cols;
                int8_t* dst_q = t.qdata.data() + static_cast<size_t>(r) * pad_cols;
                std::memcpy(dst_q, qr, cols);
                int32_t rsum = 0;
                if (need_f32) {
                    float sc = t.qscales[r];
                    float* dr = t.data.data() + r * cols;
                    for (size_t c = 0; c < cols; ++c) {
                        rsum += static_cast<int32_t>(qr[c]);
                        dr[c] = static_cast<float>(qr[c]) * sc;
                    }
                } else {
                    for (size_t c = 0; c < cols; ++c) rsum += static_cast<int32_t>(qr[c]);
                }
                t.qrow_sum[r] = 128 * rsum;
            }
        } else if (e.dtype == 2) {
            t.data.resize(numel);
            const uint16_t* raw_f16 = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < numel; ++i) t.data[i] = fp16_to_fp32(raw_f16[i]);
        } else {
            if (err) *err = "Unsupported tensor dtype";
            return false;
        }
        tensors_[t.name] = std::move(t);
    }

    const Tensor* sw = get("voc.stem.0.weight");
    if (!sw) {
        if (err) *err = "Missing voc.stem.0.weight";
        return false;
    }
    int vdim = static_cast<int>(hdr_.voc_dim);
    int in_dim = static_cast<int>(1 + 1 + hdr_.n_mcep + hdr_.n_bap + hdr_.n_latent + 1);
    if (sw->dims.size() == 3) {
        stem_w_unfold_.resize(static_cast<size_t>(vdim) * 5 * in_dim);
        for (int o = 0; o < vdim; ++o) {
            for (int k = 0; k < 5; ++k) {
                for (int c = 0; c < in_dim; ++c) {
                    stem_w_unfold_[(o * 5 + k) * in_dim + c] = sw->data[(o * in_dim + c) * 5 + k];
                }
            }
        }
    } else {
        stem_w_unfold_.clear();
    }

    int enc_hd = static_cast<int>(hdr_.enc_dim / hdr_.enc_heads);
    int dec_hd = static_cast<int>(hdr_.dec_dim / hdr_.dec_heads);
    enc_inv_freq_.resize(enc_hd / 2);
    dec_inv_freq_.resize(dec_hd / 2);
    for (int i = 0; i < enc_hd / 2; ++i)
        enc_inv_freq_[i] = static_cast<float>(1.0 / std::pow(10000.0, (2.0 * i) / enc_hd));
    for (int i = 0; i < dec_hd / 2; ++i)
        dec_inv_freq_[i] = static_cast<float>(1.0 / std::pow(10000.0, (2.0 * i) / dec_hd));

    init_dsp_buffers();
    load_ms_ = now_ms() - t0;
    return true;
}

void Engine::init_dsp_buffers() {
#if CTTS_WASM_SIMD || CTTS_AVX2
    {   // Transpose dwconv [vd][7] -> [block][7][vd] so the inner loop over
        // channels is contiguous on both sides (was stride-7 weight loads).
        const int vd = static_cast<int>(hdr_.voc_dim);
        dwconv_t_.assign(static_cast<size_t>(4 * 7 * vd), 0.0f);
        for (int bi = 0; bi < 4; ++bi) {
            const Tensor* dw = get("voc.blocks." + std::to_string(bi) + ".dwconv.weight");
            if (!dw) continue;
            for (int c = 0; c < vd; ++c)
                for (int k = 0; k < 7; ++k)
                    dwconv_t_[(bi * 7 + k) * vd + c] = dw->data[c * 7 + k];
        }
    }
#endif
    w_sqrt_.assign(WIN_OUT, 1.0f);
    for (int i = 0; i < OLA_TAIL; ++i) {
        float ramp = 0.5f * (1.0f - std::cos(static_cast<float>(PI) * (i + 0.5f) / OLA_TAIL));
        w_sqrt_[i] = ramp;
        w_sqrt_[WIN_OUT - 1 - i] = ramp;
    }
    for (int i = 0; i < WIN_OUT; ++i) w_sqrt_[i] = std::sqrt(w_sqrt_[i]);

    const int nm = static_cast<int>(hdr_.n_mcep);
    std::vector<double> phi_syn(nm * N_BINS, 0.0);
    double mel_max = 2595.0 * std::log10(1.0 + (FS * 0.5) / 700.0);
    for (int b = 0; b < N_BINS; ++b) {
        double hz = (FS * 0.5) * b / (N_BINS - 1);
        double u = (2595.0 * std::log10(1.0 + hz / 700.0)) / mel_max;
        for (int m = 0; m < nm; ++m) phi_syn[m * N_BINS + b] = std::cos(PI * m * u);
    }
    std::vector<double> phi_min_mat(N_BINS * N_BINS, 0.0);
    float basis_re[N_BINS], basis_im[N_BINS], ceps[WIN_OUT], spec_re[N_BINS], spec_im[N_BINS];
    for (int i = 0; i < N_BINS; ++i) {
        std::memset(basis_re, 0, sizeof(basis_re));
        std::memset(basis_im, 0, sizeof(basis_im));
        basis_re[i] = 1.0f;
        g_fft512.irfft(basis_re, basis_im, ceps);
        for (int n = 1; n < WIN_OUT / 2; ++n) ceps[n] *= 2.0f;
        for (int n = WIN_OUT / 2 + 1; n < WIN_OUT; ++n) ceps[n] = 0.0f;
        g_fft512.rfft(ceps, spec_re, spec_im);
        for (int j = 0; j < N_BINS; ++j) phi_min_mat[i * N_BINS + j] = -static_cast<double>(spec_im[j]);
    }
    phi_fused_.resize(nm * 2 * N_BINS);
    for (int m = 0; m < nm; ++m) {
        for (int j = 0; j < N_BINS; ++j) {
            phi_fused_[m * (2 * N_BINS) + j] = static_cast<float>(phi_syn[m * N_BINS + j]);
            double s = 0.0;
            for (int i = 0; i < N_BINS; ++i) s += phi_syn[m * N_BINS + i] * phi_min_mat[i * N_BINS + j];
            phi_fused_[m * (2 * N_BINS) + N_BINS + j] = static_cast<float>(s);
        }
    }

    const int nb = static_cast<int>(hdr_.n_bap);
    const double edges[6] = {0.0, 1000.0, 2000.0, 4000.0, 8000.0, FS * 0.5};
    double centers[5];
    for (int i = 0; i < nb; ++i) centers[i] = 0.5 * (edges[i] + edges[i + 1]);
    bap_mat_.assign(nb * N_BINS, 0.0f);
    for (int b = 0; b < N_BINS; ++b) {
        double hz = (FS * 0.5) * b / (N_BINS - 1);
        double col_sum = 0.0;
        for (int i = 0; i < nb; ++i) {
            double left = (i > 0) ? centers[i - 1] : -1.0;
            double mid = centers[i];
            double right = (i + 1 < nb) ? centers[i + 1] : static_cast<double>(FS);
            double up = (i == 0) ? 1.0 : clampf(static_cast<float>((hz - left) / std::max(mid - left, 1e-8)), 0.0f, 1.0f);
            double dn = (i == nb - 1) ? 1.0 : clampf(static_cast<float>((right - hz) / std::max(right - mid, 1e-8)), 0.0f, 1.0f);
            double v = std::min(up, dn);
            bap_mat_[i * N_BINS + b] = static_cast<float>(v);
            col_sum += v;
        }
        double inv = 1.0 / std::max(col_sum, 1e-8);
        for (int i = 0; i < nb; ++i) bap_mat_[i * N_BINS + b] = static_cast<float>(bap_mat_[i * N_BINS + b] * inv);
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    noise_re_.resize(N_NOISE_FRAMES * N_BINS);
    noise_im_.resize(N_NOISE_FRAMES * N_BINS);
    float buf[WIN_OUT];
    for (int fi = 0; fi < N_NOISE_FRAMES; ++fi) {
        for (int n = 0; n < WIN_OUT; ++n) buf[n] = nd(rng) * w_sqrt_[n];
        g_fft512.rfft(buf, &noise_re_[fi * N_BINS], &noise_im_[fi * N_BINS]);
    }
    creak_re_.resize(N_CREAK_FRAMES * N_BINS);
    creak_im_.resize(N_CREAK_FRAMES * N_BINS);
    int cutoff = static_cast<int>(3000.0 * WIN_OUT / FS) + 1;
    for (int fi = 0; fi < N_CREAK_FRAMES; ++fi) {
        for (int n = 0; n < WIN_OUT; ++n) buf[n] = nd(rng);
        float sr[N_BINS], si[N_BINS], cr[WIN_OUT];
        g_fft512.rfft(buf, sr, si);
        for (int k = cutoff; k < N_BINS; ++k) { sr[k] = 0.0f; si[k] = 0.0f; }
        g_fft512.irfft(sr, si, cr);
        float pwr = 0.0f;
        for (int n = 0; n < WIN_OUT; ++n) pwr += cr[n] * cr[n];
        float rms = std::max(std::sqrt(pwr / WIN_OUT), 1e-6f);
        for (int n = 0; n < WIN_OUT; ++n) cr[n] = (cr[n] / rms) * w_sqrt_[n];
        g_fft512.rfft(cr, &creak_re_[fi * N_BINS], &creak_im_[fi * N_BINS]);
    }
}

bool Engine::load_voice(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Failed to open voice file: " + path;
        return false;
    }
    std::streamsize sz = f.tellg();
    if (sz <= 0) {
        if (err) *err = "Empty voice file: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (err) *err = "Failed to read voice file: " + path;
        return false;
    }
    return load_voice_memory(buf.data(), buf.size(), err);
}

bool Engine::load_voice_memory(const uint8_t* buf, size_t size, std::string* err) {
    const size_t ed = hdr_.enc_dim;
    const size_t dd = hdr_.dec_dim;
    const size_t df_n = static_cast<size_t>(hdr_.dec_loops) * 2 * dd;
    const size_t vf_n = static_cast<size_t>(4) * 2 * hdr_.voc_dim;
    const size_t expected_numel = ed + dd + df_n + vf_n;
    if (!buf || size != expected_numel * sizeof(uint16_t)) {
        if (err) *err = "Invalid baked FP16 voice size";
        return false;
    }
    const uint16_t* src = reinterpret_cast<const uint16_t*>(buf);
    size_t off = 0;
    enc_spk_.resize(ed);
    for (size_t i = 0; i < ed; ++i) enc_spk_[i] = fp16_to_fp32(src[off++]);
    dec_spk_bias_.resize(dd);
    for (size_t i = 0; i < dd; ++i) dec_spk_bias_[i] = fp16_to_fp32(src[off++]);
    dec_film_.resize(df_n);
    for (size_t i = 0; i < df_n; ++i) dec_film_[i] = fp16_to_fp32(src[off++]);
    voc_film_.resize(vf_n);
    for (size_t i = 0; i < vf_n; ++i) voc_film_[i] = fp16_to_fp32(src[off++]);
    return true;
}

void Engine::set_windows(int enc_window, int dec_window) {
    hdr_.enc_window = static_cast<uint32_t>(std::max(1, enc_window));
    hdr_.dec_window = static_cast<uint32_t>(std::max(1, dec_window));
}

void Engine::set_threads(int n_threads) {
#if CTTS_ENABLE_MT
    if (n_threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        n_threads = hc ? static_cast<int>(hc) : 1;
    }
    n_threads_ = std::max(1, n_threads);
    g_pool.set_threads(n_threads_);
#else
    (void)n_threads;
    n_threads_ = 1;
#endif
}

void Engine::init_stream(StreamState& st) const {
    st.enc_kv.init(hdr_.enc_loops, hdr_.enc_heads, hdr_.enc_window, hdr_.enc_dim / hdr_.enc_heads);
    st.dec_kv.init(hdr_.dec_loops, hdr_.dec_heads, hdr_.dec_window, hdr_.dec_dim / hdr_.dec_heads);
    st.enc_pos = 0;
    st.dec_pos = 0;
    int in_dim = static_cast<int>(1 + 1 + hdr_.n_mcep + hdr_.n_bap + hdr_.n_latent + 1);
    int stem_pad_l = 4 - static_cast<int>(hdr_.voc_lookahead);
    st.stem_buf.assign(static_cast<size_t>(stem_pad_l) * in_dim, 0.0f);
    const int dils[4] = {1, 2, 4, 8};
    for (int i = 0; i < 4; ++i) {
        st.conv_buf[i].assign(static_cast<size_t>(6 * dils[i]) * hdr_.voc_dim, 0.0f);
    }
    st.phase = 0.0;
    st.ola_tail.assign(OLA_TAIL, 0.0f);
    st.noise_pos = 0;
}

void Engine::run_block(const std::string& prefix,
                       const std::vector<float>& x,
                       int seq_len, int dim, int heads, int loops,
                       int window, int lookahead, int sinks,
                       const float* film,
                       std::vector<float>& out) const {
    const int hd = dim / heads;
    const int half = hd / 2;
    const int ff = dim * 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    const float* loop_emb = get(prefix + ".loop_emb")->data.data();
    const float* sink_k = get(prefix + ".sink_k")->data.data();
    const float* sink_v = get(prefix + ".sink_v")->data.data();
    const float* n1w = get(prefix + ".norm1.weight")->data.data();
    const float* n1b = get(prefix + ".norm1.bias")->data.data();
    const Tensor& qkvW = *get(prefix + ".qkv.weight");
    const float* qkvb = get(prefix + ".qkv.bias")->data.data();
    const Tensor& oW = *get(prefix + ".out_proj.weight");
    const float* ob = get(prefix + ".out_proj.bias")->data.data();
    const float* n2w = get(prefix + ".norm2.weight")->data.data();
    const float* n2b = get(prefix + ".norm2.bias")->data.data();
    const Tensor& gW = *get(prefix + ".ffn.w_gate_up.weight");
    const float* gb = get(prefix + ".ffn.w_gate_up.bias")->data.data();
    const Tensor& dW = *get(prefix + ".ffn.w_down.weight");
    const float* db = get(prefix + ".ffn.w_down.bias")->data.data();
    const float* inv_freq = (prefix == "pred.encoder") ? enc_inv_freq_.data() : dec_inv_freq_.data();

    static thread_local std::vector<float> cos_t, sin_t, h_tmp, h_in, qkv, q, k, v, z_buf, proj_buf, gu, ffn_act, scores, attn_y;
    cos_t.resize(seq_len * half); sin_t.resize(seq_len * half);
    for (int t = 0; t < seq_len; ++t) {
        for (int i = 0; i < half; ++i) {
            float ang = static_cast<float>(t) * inv_freq[i];
            cos_t[t * half + i] = std::cos(ang);
            sin_t[t * half + i] = std::sin(ang);
        }
    }

    out = x;
    h_tmp.resize(seq_len * dim); h_in.resize(seq_len * dim);
    qkv.resize(seq_len * 3 * dim); q.resize(seq_len * dim); k.resize(seq_len * dim); v.resize(seq_len * dim);
    z_buf.resize(seq_len * dim); proj_buf.resize(seq_len * dim);
    gu.resize(seq_len * 2 * ff); ffn_act.resize(seq_len * ff);
    scores.resize(sinks + window + lookahead);
    attn_y.resize(hd);

    for (int li = 0; li < loops; ++li) {
        const float* le = loop_emb + li * dim;
        const float* sc = film ? (film + (li * 2) * dim) : nullptr;
        const float* sh = film ? (film + (li * 2 + 1) * dim) : nullptr;
        add_layernorm_film_f32(out.data(), le, seq_len, dim, n1w, n1b, sc, sh, 1e-5f, h_in.data());
        linear_tensor(h_in.data(), seq_len, dim, qkvW, qkvb, 3 * dim, qkv.data());
        for (int t = 0; t < seq_len; ++t) {
            const float* row = qkv.data() + t * 3 * dim;
            const float* ct = cos_t.data() + t * half;
            const float* st = sin_t.data() + t * half;
            for (int h = 0; h < heads; ++h) {
                const float* qsrc = row + h * hd;
                const float* ksrc = row + dim + h * hd;
                float* qdst = q.data() + (t * heads + h) * hd;
                float* kdst = k.data() + (t * heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    float q1 = qsrc[i], q2 = qsrc[i + half];
                    qdst[i] = q1 * ct[i] - q2 * st[i];
                    qdst[i + half] = q1 * st[i] + q2 * ct[i];
                    float k1 = ksrc[i], k2 = ksrc[i + half];
                    kdst[i] = k1 * ct[i] - k2 * st[i];
                    kdst[i + half] = k1 * st[i] + k2 * ct[i];
                }
                std::memcpy(v.data() + (t * heads + h) * hd, row + 2 * dim + h * hd, hd * sizeof(float));
            }
        }
        const float* q_ptr = q.data();
        const float* k_ptr = k.data();
        const float* v_ptr = v.data();
        float* z_ptr = z_buf.data();
        auto attn_range = [&](int t0, int t1) {
            static thread_local std::vector<float> t_scores, t_attn_y;
            t_scores.resize(sinks + window + lookahead);
            t_attn_y.resize(hd);
            for (int t = t0; t < t1; ++t) {
                int k0 = std::max(0, t - window + 1);
                int k1 = std::min(seq_len, t + lookahead + 1);
                int n_keys = sinks + (k1 - k0);
                for (int h = 0; h < heads; ++h) {
                    const float* qt = q_ptr + (t * heads + h) * hd;
                    const float* skh = sink_k + (li * heads + h) * sinks * hd;
                    const float* svh = sink_v + (li * heads + h) * sinks * hd;
                    float max_s = -1e30f;
                    for (int s = 0; s < sinks; ++s) {
                        float sc = dot_f32(qt, skh + s * hd, hd) * scale;
                        t_scores[s] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    for (int kp = k0; kp < k1; ++kp) {
                        float sc = dot_f32(qt, k_ptr + (kp * heads + h) * hd, hd) * scale;
                        t_scores[sinks + (kp - k0)] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = softmax_exp(t_scores.data(), n_keys, max_s);
                    float inv_e = 1.0f / sum_e;
                    std::fill(t_attn_y.begin(), t_attn_y.end(), 0.0f);
                    for (int s = 0; s < sinks; ++s) {
                        axpy_row(t_attn_y.data(), svh + s * hd, t_scores[s] * inv_e, hd);
                    }
                    for (int kp = k0; kp < k1; ++kp) {
                        axpy_row(t_attn_y.data(), v_ptr + (kp * heads + h) * hd,
                                 t_scores[sinks + (kp - k0)] * inv_e, hd);
                    }
                    const float* vt = v_ptr + (t * heads + h) * hd;
                    float vv = dot_f32(vt, vt, hd);
                    float yv = dot_f32(t_attn_y.data(), vt, hd);
                    float s_norm = std::sqrt(vv) + 1e-6f;
                    float coef = yv / (s_norm * s_norm);
                    float* zdst = z_ptr + (t * heads + h) * hd;
                    proj_row(zdst, t_attn_y.data(), vt, -coef, hd);
                }
            }
        };
        if (g_pool.num_threads() > 1 && seq_len >= 64) {
            g_pool.parallel_for(seq_len, attn_range);
        } else {
            attn_range(0, seq_len);
        }
        linear_tensor(z_buf.data(), seq_len, dim, oW, ob, dim, proj_buf.data());
        for (int i = 0; i < seq_len * dim; ++i) out[i] += proj_buf[i];
        layernorm_f32(out.data(), seq_len, dim, n2w, n2b, 1e-5f, h_in.data());
        linear_tensor(h_in.data(), seq_len, dim, gW, gb, 2 * ff, gu.data());
        for (int t = 0; t < seq_len; ++t) {
            const float* row = gu.data() + t * 2 * ff;
            float* dst = ffn_act.data() + t * ff;
            swiglu_vec(dst, row, ff);
        }
        linear_tensor(ffn_act.data(), seq_len, ff, dW, db, dim, proj_buf.data());
        for (int i = 0; i < seq_len * dim; ++i) out[i] += proj_buf[i];
    }
}

void Engine::run_block_step(const std::string& prefix,
                            const std::vector<float>& x_chunk,
                            int chunk_len, int commit_len,
                            RingKV& kv, int64_t& pos_offset,
                            int dim, int heads, int loops,
                            int window, int lookahead, int sinks,
                            const float* film,
                            std::vector<float>& out) const {
    const int hd = dim / heads;
    const int half = hd / 2;
    const int ff = dim * 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    const float* loop_emb = get(prefix + ".loop_emb")->data.data();
    const float* sink_k = get(prefix + ".sink_k")->data.data();
    const float* sink_v = get(prefix + ".sink_v")->data.data();
    const float* n1w = get(prefix + ".norm1.weight")->data.data();
    const float* n1b = get(prefix + ".norm1.bias")->data.data();
    const Tensor& qkvW = *get(prefix + ".qkv.weight");
    const float* qkvb = get(prefix + ".qkv.bias")->data.data();
    const Tensor& oW = *get(prefix + ".out_proj.weight");
    const float* ob = get(prefix + ".out_proj.bias")->data.data();
    const float* n2w = get(prefix + ".norm2.weight")->data.data();
    const float* n2b = get(prefix + ".norm2.bias")->data.data();
    const Tensor& gW = *get(prefix + ".ffn.w_gate_up.weight");
    const float* gb = get(prefix + ".ffn.w_gate_up.bias")->data.data();
    const Tensor& dW = *get(prefix + ".ffn.w_down.weight");
    const float* db = get(prefix + ".ffn.w_down.bias")->data.data();
    const float* inv_freq = (prefix == "pred.encoder") ? enc_inv_freq_.data() : dec_inv_freq_.data();

    static thread_local std::vector<float> cos_t, sin_t, h_tmp, h_in, qkv, q, k, v, z_buf, proj_buf, gu, ffn_act, scores, attn_y;
    cos_t.resize(chunk_len * half); sin_t.resize(chunk_len * half);
    for (int t = 0; t < chunk_len; ++t) {
        float pos = static_cast<float>(pos_offset + t);
        for (int i = 0; i < half; ++i) {
            float ang = pos * inv_freq[i];
            cos_t[t * half + i] = std::cos(ang);
            sin_t[t * half + i] = std::sin(ang);
        }
    }

    out = x_chunk;
    h_tmp.resize(chunk_len * dim); h_in.resize(chunk_len * dim);
    qkv.resize(chunk_len * 3 * dim); q.resize(chunk_len * dim); k.resize(chunk_len * dim); v.resize(chunk_len * dim);
    z_buf.resize(chunk_len * dim); proj_buf.resize(chunk_len * dim);
    gu.resize(chunk_len * 2 * ff); ffn_act.resize(chunk_len * ff);
    scores.resize(sinks + kv.count + chunk_len);
    attn_y.resize(hd);

    const int cached = kv.count;
    const int wp = kv.write_p;
    const int kv_layer_stride = window * dim;

    for (int li = 0; li < loops; ++li) {
        const float* le = loop_emb + li * dim;
        const float* sc = film ? (film + (li * 2) * dim) : nullptr;
        const float* sh = film ? (film + (li * 2 + 1) * dim) : nullptr;
        add_layernorm_film_f32(out.data(), le, chunk_len, dim, n1w, n1b, sc, sh, 1e-5f, h_in.data());
        linear_tensor(h_in.data(), chunk_len, dim, qkvW, qkvb, 3 * dim, qkv.data());
        for (int t = 0; t < chunk_len; ++t) {
            const float* row = qkv.data() + t * 3 * dim;
            const float* ct = cos_t.data() + t * half;
            const float* st = sin_t.data() + t * half;
            for (int h = 0; h < heads; ++h) {
                const float* qsrc = row + h * hd;
                const float* ksrc = row + dim + h * hd;
                float* qdst = q.data() + (t * heads + h) * hd;
                float* kdst = k.data() + (t * heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    float q1 = qsrc[i], q2 = qsrc[i + half];
                    qdst[i] = q1 * ct[i] - q2 * st[i];
                    qdst[i + half] = q1 * st[i] + q2 * ct[i];
                    float k1 = ksrc[i], k2 = ksrc[i + half];
                    kdst[i] = k1 * ct[i] - k2 * st[i];
                    kdst[i + half] = k1 * st[i] + k2 * ct[i];
                }
                std::memcpy(v.data() + (t * heads + h) * hd, row + 2 * dim + h * hd, hd * sizeof(float));
            }
        }

        const float* kc_base = kv.k.data() + li * kv_layer_stride;
        const float* vc_base = kv.v.data() + li * kv_layer_stride;
        for (int t = 0; t < chunk_len; ++t) {
            int64_t q_pos = pos_offset + t;
            int64_t min_k = q_pos - window + 1;
            int64_t max_k = q_pos + lookahead;
            // Ring buffer valid cache positions are [pos_offset - cached .. pos_offset - 1]
            int c0 = 0;
            if (pos_offset - cached < min_k) c0 = static_cast<int>(min_k - (pos_offset - cached));
            int c1 = cached;
            int k0 = std::max(0, static_cast<int>(min_k - pos_offset));
            int k1 = std::min(chunk_len, static_cast<int>(max_k - pos_offset + 1));

            for (int h = 0; h < heads; ++h) {
                const float* qt = q.data() + (t * heads + h) * hd;
                const float* skh = sink_k + (li * heads + h) * sinks * hd;
                const float* svh = sink_v + (li * heads + h) * sinks * hd;
                float max_s = -1e30f;
                int si = 0;
                for (int s = 0; s < sinks; ++s, ++si) {
                    float sc = dot_f32(qt, skh + s * hd, hd) * scale;
                    scores[si] = sc;
                    if (sc > max_s) max_s = sc;
                }
                for (int ci = c0; ci < c1; ++ci, ++si) {
                    int slot = (wp - cached + ci + window * 2) % window;
                    float sc = dot_f32(qt, kc_base + slot * dim + h * hd, hd) * scale;
                    scores[si] = sc;
                    if (sc > max_s) max_s = sc;
                }
                for (int ki = k0; ki < k1; ++ki, ++si) {
                    float sc = dot_f32(qt, k.data() + (ki * heads + h) * hd, hd) * scale;
                    scores[si] = sc;
                    if (sc > max_s) max_s = sc;
                }
                int n_keys = si;
                float sum_e = softmax_exp(scores.data(), n_keys, max_s);
                float inv_e = 1.0f / sum_e;
                std::fill(attn_y.begin(), attn_y.end(), 0.0f);
                si = 0;
                for (int s = 0; s < sinks; ++s, ++si) {
                    axpy_row(attn_y.data(), svh + s * hd, scores[si] * inv_e, hd);
                }
                for (int ci = c0; ci < c1; ++ci, ++si) {
                    int slot = (wp - cached + ci + window * 2) % window;
                    axpy_row(attn_y.data(), vc_base + slot * dim + h * hd, scores[si] * inv_e, hd);
                }
                for (int ki = k0; ki < k1; ++ki, ++si) {
                    axpy_row(attn_y.data(), v.data() + (ki * heads + h) * hd, scores[si] * inv_e, hd);
                }
                const float* vt = v.data() + (t * heads + h) * hd;
                float vv = dot_f32(vt, vt, hd);
                float yv = dot_f32(attn_y.data(), vt, hd);
                float s_norm = std::sqrt(vv) + 1e-6f;
                float coef = yv / (s_norm * s_norm);
                float* zdst = z_buf.data() + (t * heads + h) * hd;
                proj_row(zdst, attn_y.data(), vt, -coef, hd);
            }
        }

        // O(commit_len) ring-buffer write! Zero full-window copy!
        float* kw_base = kv.k.data() + li * kv_layer_stride;
        float* vw_base = kv.v.data() + li * kv_layer_stride;
        int n_keep = std::min(commit_len, window);
        int src_start = commit_len - n_keep;
        int w_slot = (commit_len >= window) ? 0 : wp;
        for (int i = 0; i < n_keep; ++i) {
            int slot = (w_slot + i) % window;
            std::memcpy(kw_base + slot * dim, k.data() + (src_start + i) * dim, dim * sizeof(float));
            std::memcpy(vw_base + slot * dim, v.data() + (src_start + i) * dim, dim * sizeof(float));
        }

        linear_tensor(z_buf.data(), chunk_len, dim, oW, ob, dim, proj_buf.data());
        for (int i = 0; i < chunk_len * dim; ++i) out[i] += proj_buf[i];
        layernorm_f32(out.data(), chunk_len, dim, n2w, n2b, 1e-5f, h_in.data());
        linear_tensor(h_in.data(), chunk_len, dim, gW, gb, 2 * ff, gu.data());
        for (int t = 0; t < chunk_len; ++t) {
            const float* row = gu.data() + t * 2 * ff;
            float* dst = ffn_act.data() + t * ff;
            swiglu_vec(dst, row, ff);
        }
        linear_tensor(ffn_act.data(), chunk_len, ff, dW, db, dim, proj_buf.data());
        for (int i = 0; i < chunk_len * dim; ++i) out[i] += proj_buf[i];
    }

    if (commit_len >= window) {
        kv.write_p = 0;
        kv.count = window;
    } else {
        kv.write_p = (wp + commit_len) % window;
        kv.count = std::min(window, cached + commit_len);
    }
    pos_offset += commit_len;
}

void Engine::run_vocoder_frames(const float* voc_in,
                                const float* next_x80,
                                const float* lf0,
                                const float* voi,
                                const float* mcep,
                                const float* bap,
                                int T,
                                StreamState* st,
                                std::vector<float>& audio,
                                Profile* prof) const {
    const int nm = static_cast<int>(hdr_.n_mcep);
    const int nb = static_cast<int>(hdr_.n_bap);
    const int nl = static_cast<int>(hdr_.n_latent);
    const int in_dim = 2 + nm + nb + nl + 1;
    const int vd = static_cast<int>(hdr_.voc_dim);
    const int vm = static_cast<int>(hdr_.voc_mid_dim);
    const int vhm = static_cast<int>(hdr_.voc_head_mid);
    const int vla = static_cast<int>(hdr_.voc_lookahead);
    const int stem_pad_l = 4 - vla;

    double t3 = now_ms();
    static thread_local std::vector<float> stem_in;
    stem_in.resize(static_cast<size_t>(T) * 5 * in_dim);
    std::vector<float> stem_out(T * vd);
    const Tensor& stem_w = *get("voc.stem.0.weight");
    const float* stem_b = get("voc.stem.0.bias")->data.data();

    for (int t = 0; t < T; ++t) {
        float* row_dst = stem_in.data() + static_cast<size_t>(t) * 5 * in_dim;
        for (int k = 0; k < 5; ++k) {
            int src_t = t - stem_pad_l + k;
            float* dst = row_dst + k * in_dim;
            if (src_t < 0) {
                if (st) {
                    int b_idx = stem_pad_l + src_t;
                    std::memcpy(dst, st->stem_buf.data() + b_idx * in_dim, in_dim * sizeof(float));
                } else {
                    std::memset(dst, 0, in_dim * sizeof(float));
                }
            } else if (src_t < T) {
                std::memcpy(dst, voc_in + src_t * in_dim, in_dim * sizeof(float));
            } else if (src_t == T && next_x80) {
                std::memcpy(dst, next_x80, in_dim * sizeof(float));
            } else {
                std::memset(dst, 0, in_dim * sizeof(float));
            }
        }
    }
    if (stem_w.dims.size() == 2) {
        linear_tensor(stem_in.data(), T, 5 * in_dim, stem_w, stem_b, vd, stem_out.data());
    } else {
        linear_f32(stem_in.data(), T, 5 * in_dim, stem_w_unfold_.data(), stem_b, vd, stem_out.data());
    }
    if (st) {
        std::vector<float> new_sb(static_cast<size_t>(stem_pad_l) * in_dim, 0.0f);
        for (int i = 0; i < stem_pad_l; ++i) {
            int idx = T - stem_pad_l + i;
            if (idx >= 0) {
                std::memcpy(new_sb.data() + i * in_dim, voc_in + idx * in_dim, in_dim * sizeof(float));
            } else {
                int old_i = stem_pad_l + idx;
                std::memcpy(new_sb.data() + i * in_dim, st->stem_buf.data() + old_i * in_dim, in_dim * sizeof(float));
            }
        }
        st->stem_buf.swap(new_sb);
    }

    std::vector<float> h(T * vd);
    layernorm_f32(stem_out.data(), T, vd,
                  get("voc.stem.1.weight")->data.data(),
                  get("voc.stem.1.bias")->data.data(),
                  1e-5f, h.data());

    const int dilations[4] = {1, 2, 4, 8};
    std::vector<float> dw_out(T * vd), bn_out(T * vd), pw1_out(T * vm), pw2_out(T * vd);
    for (int bi = 0; bi < 4; ++bi) {
        std::string bp = "voc.blocks." + std::to_string(bi);
        const float* dw_w = get(bp + ".dwconv.weight")->data.data();
        const float* dw_b = get(bp + ".dwconv.bias")->data.data();
        int dil = dilations[bi];
        int pad_l = 6 * dil;
#if CTTS_WASM_SIMD
        for (int t = 0; t < T; ++t) {
            float* dst = dw_out.data() + t * vd;
            std::memcpy(dst, dw_b, vd * sizeof(float));
            for (int k = 0; k < 7; ++k) {
                int s = t - (6 - k) * dil;
                const float* src = nullptr;
                if (s >= 0) src = h.data() + s * vd;
                else if (st) src = st->conv_buf[bi].data() + (pad_l + s) * vd;
                if (!src) continue;
                const float* wt = dwconv_t_.data() + (bi * 7 + k) * vd;
                int c = 0;
                for (; c + 4 <= vd; c += 4) {
                    wasm_v128_store(dst + c, wasm_f32x4_add(wasm_v128_load(dst + c),
                        wasm_f32x4_mul(wasm_v128_load(src + c), wasm_v128_load(wt + c))));
                }
                for (; c < vd; ++c) dst[c] += src[c] * wt[c];
            }
        }
#elif CTTS_AVX2
        for (int t = 0; t < T; ++t) {
            float* dst = dw_out.data() + t * vd;
            std::memcpy(dst, dw_b, vd * sizeof(float));
            for (int k = 0; k < 7; ++k) {
                int s = t - (6 - k) * dil;
                const float* src = nullptr;
                if (s >= 0) src = h.data() + s * vd;
                else if (st) src = st->conv_buf[bi].data() + (pad_l + s) * vd;
                if (!src) continue;
                const float* wt = dwconv_t_.data() + (bi * 7 + k) * vd;
                int c = 0;
                for (; c + 8 <= vd; c += 8) {
                    _mm256_storeu_ps(dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c),
                        _mm256_mul_ps(_mm256_loadu_ps(src + c), _mm256_loadu_ps(wt + c))));
                }
                for (; c < vd; ++c) dst[c] += src[c] * wt[c];
            }
        }
#else
        for (int t = 0; t < T; ++t) {
            float* dst = dw_out.data() + t * vd;
            for (int c = 0; c < vd; ++c) {
                float acc = dw_b[c];
                const float* wc = dw_w + c * 7;
                for (int k = 0; k < 7; ++k) {
                    int s = t - (6 - k) * dil;
                    if (s >= 0) {
                        acc += h[s * vd + c] * wc[k];
                    } else if (st) {
                        acc += st->conv_buf[bi][(pad_l + s) * vd + c] * wc[k];
                    }
                }
                dst[c] = acc;
            }
        }
#endif
        if (st) {
            std::vector<float> new_cb(static_cast<size_t>(pad_l) * vd, 0.0f);
            for (int i = 0; i < pad_l; ++i) {
                int idx = T - pad_l + i;
                if (idx >= 0) {
                    std::memcpy(new_cb.data() + i * vd, h.data() + idx * vd, vd * sizeof(float));
                } else {
                    std::memcpy(new_cb.data() + i * vd, st->conv_buf[bi].data() + (pad_l + idx) * vd, vd * sizeof(float));
                }
            }
            st->conv_buf[bi].swap(new_cb);
        }
        layernorm_f32(dw_out.data(), T, vd,
                      get(bp + ".norm.weight")->data.data(),
                      get(bp + ".norm.bias")->data.data(),
                      1e-5f, bn_out.data());
        const float* sc = voc_film_.data() + (bi * 2) * vd;
        const float* sh = voc_film_.data() + (bi * 2 + 1) * vd;
        for (int t = 0; t < T; ++t) {
            float* p = bn_out.data() + t * vd;
            for (int c = 0; c < vd; ++c) p[c] = p[c] * (1.0f + sc[c]) + sh[c];
        }
        linear_tensor(bn_out.data(), T, vd,
                      *get(bp + ".pw1.weight"),
                      get(bp + ".pw1.bias")->data.data(),
                      vm, pw1_out.data());
        silu_vec(pw1_out.data(), T * vm);
        linear_tensor(pw1_out.data(), T, vm,
                      *get(bp + ".pw2.weight"),
                      get(bp + ".pw2.bias")->data.data(),
                      vd, pw2_out.data());
        for (int i = 0; i < T * vd; ++i) h[i] += pw2_out[i];
    }

    std::vector<float> h_norm(T * vd);
    layernorm_f32(h.data(), T, vd,
                  get("voc.out_norm.weight")->data.data(),
                  get("voc.out_norm.bias")->data.data(),
                  1e-5f, h_norm.data());

    std::vector<float> raw_r(T);
    linear_f32(h_norm.data(), T, vd,
               get("voc.tilt_head.weight")->data.data(),
               get("voc.tilt_head.bias")->data.data(),
               1, raw_r.data());

    std::vector<float> h48(T * vhm);
    linear_tensor(h_norm.data(), T, vd,
                  *get("voc.head0.weight"),
                  get("voc.head0.bias")->data.data(),
                  vhm, h48.data());
    for (int i = 0; i < T * vhm; ++i) h48[i] = gelu_exact(h48[i]);

    const float* creak_w = get("voc.creak_head.weight")->data.data();
    const float creak_b = get("voc.creak_head.bias")->data[0];
    const Tensor& head2_W = *get("voc.head2.weight");
    const float* head2_b = get("voc.head2.bias")->data.data();
    const float min_phase_scale = get("voc.min_phase_scale")->data[0];
    // Batched head2 over all frames (was one T=1 GEMM per frame in the DSP loop).
    std::vector<float> raw_h2_all(static_cast<size_t>(T) * 3 * N_BINS);
    linear_tensor(h48.data(), T, vhm, head2_W, head2_b, 3 * N_BINS, raw_h2_all.data());
    double t4 = now_ms();

    audio.assign(static_cast<size_t>(T) * HOP_80HZ, 0.0f);
    double phase = st ? st->phase : 0.0;
    int64_t npos = st ? st->noise_pos : 0;
    float prev_tail[OLA_TAIL];
    if (st) {
        std::memcpy(prev_tail, st->ola_tail.data(), sizeof(prev_tail));
    } else {
        std::memset(prev_tail, 0, sizeof(prev_tail));
    }

    double glott_ms = 0.0, rfft_ms = 0.0, spec_ms = 0.0, irfft_ms = 0.0;

    // Precompute phase prefix-sum once (sequential, < 0.02 ms) so all T DSP frames are 100% independent!
    static thread_local std::vector<double> p_starts;
    static thread_local std::vector<float> y_frames_buf;
    p_starts.resize(T);
    for (int t = 0; t < T; ++t) {
        p_starts[t] = phase;
        float f0 = std::exp(clampf(lf0[t], 3.85f, 6.2f));
        double dphi = (TWO_PI / FS) * f0 * HOP_80HZ;
        dphi -= TWO_PI * std::floor(dphi / TWO_PI);
        phase += dphi;
        phase -= TWO_PI * std::floor(phase / TWO_PI);
    }

    const double* p_starts_ptr = p_starts.data();
    auto synth_frame = [&](int t, float* y_frame_out,
                           double* g_acc, double* r_acc, double* s_acc, double* i_acc) {
        double tg0 = g_acc ? now_ms() : 0.0;
        float f0 = std::exp(clampf(lf0[t], 3.85f, 6.2f));
        float vc = clampf(voi[t], 0.0f, 1.0f);
        double p_start = p_starts_ptr[t];

        double omega = (TWO_PI / FS) * f0;
        double k_nyq = std::max(1.0, std::floor((0.45 * FS) / f0));
        double r = 0.55 + 0.435 * sigmoid(raw_r[t] + 1.5f);
        double r2 = r * r;
        double rk = std::pow(r, k_nyq);
        double rms = std::sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8);
        double scale_v = vc / rms;

        double cr = std::cos(p_start), ci = std::sin(p_start);
        double wr = std::cos(omega), wi = std::sin(omega);
        double k_ang = k_nyq * p_start;
        double ckr = std::cos(k_ang), cki = std::sin(k_ang);
        double kw_ang = k_nyq * omega;
        double wkr = std::cos(kw_ang), wki = std::sin(kw_ang);
        double rkr = rk * r, rkr2 = rk * r2;

        float h_frame[WIN_OUT], xh_re[N_BINS], xh_im[N_BINS];
        const float* raw_h2 = raw_h2_all.data() + static_cast<size_t>(t) * 3 * N_BINS;
        float mcep_proj[2 * N_BINS], aper[N_BINS];
        float y_re[N_BINS], y_im[N_BINS];

        for (int n = 0; n < WIN_OUT; ++n) {
            double cos_t = cr, cos_k = ckr;
            double cos_k1 = ckr * cr - cki * ci;
            double num = r * cos_t - r2 - rkr * cos_k1 + rkr2 * cos_k;
            double denom = 1.0 - 2.0 * r * cos_t + r2;
            h_frame[n] = static_cast<float>((num / denom) * scale_v) * w_sqrt_[n];
            double ncr = cr * wr - ci * wi;
            ci = cr * wi + ci * wr;
            cr = ncr;
            double nckr = ckr * wkr - cki * wki;
            cki = ckr * wki + cki * wkr;
            ckr = nckr;
        }
        double tg1 = g_acc ? now_ms() : 0.0;
        if (g_acc) *g_acc += tg1 - tg0;

        g_fft512.rfft(h_frame, xh_re, xh_im);
        double tg2 = r_acc ? now_ms() : 0.0;
        if (r_acc) *r_acc += tg2 - tg1;

        const float* ht = h48.data() + t * vhm;
        float creak_g = 0.15f * sigmoid(creak_b + dot_f32(ht, creak_w, vhm)) * vc;
        int64_t bidx = (npos + t) * 7;
        int n_idx = static_cast<int>(bidx % N_NOISE_FRAMES);
        int c_idx = static_cast<int>(bidx % N_CREAK_FRAMES);
        const float* xn_re = &noise_re_[n_idx * N_BINS];
        const float* xn_im = &noise_im_[n_idx * N_BINS];
        const float* xc_re = &creak_re_[c_idx * N_BINS];
        const float* xc_im = &creak_im_[c_idx * N_BINS];

        (void)ht;

        const float* mt = mcep + t * nm;
        std::memset(mcep_proj, 0, sizeof(mcep_proj));
        for (int m = 0; m < nm; ++m) {
            float mv = mt[m];
            const float* pr = &phi_fused_[m * (2 * N_BINS)];
#if CTTS_AVX2
            __m256 vmv = _mm256_set1_ps(mv);
            int b = 0;
            for (; b + 8 <= 2 * N_BINS; b += 8) {
                __m256 acc = _mm256_loadu_ps(mcep_proj + b);
                _mm256_storeu_ps(mcep_proj + b, _mm256_fmadd_ps(vmv, _mm256_loadu_ps(pr + b), acc));
            }
            for (; b < 2 * N_BINS; ++b) mcep_proj[b] += mv * pr[b];
#elif CTTS_WASM_SIMD
            {
                v128_t vmv = wasm_f32x4_splat(mv);
                int b = 0;
                for (; b + 4 <= 2 * N_BINS; b += 4) {
                    wasm_v128_store(mcep_proj + b, wasm_f32x4_add(wasm_v128_load(mcep_proj + b),
                        wasm_f32x4_mul(vmv, wasm_v128_load(pr + b))));
                }
                for (; b < 2 * N_BINS; ++b) mcep_proj[b] += mv * pr[b];
            }
#else
            for (int b = 0; b < 2 * N_BINS; ++b) mcep_proj[b] += mv * pr[b];
#endif
        }
        const float* bt = bap + t * nb;
        std::memset(aper, 0, sizeof(aper));
        for (int i = 0; i < nb; ++i) {
            float bv = bt[i];
            const float* br = &bap_mat_[i * N_BINS];
#if CTTS_AVX2
            __m256 vbv = _mm256_set1_ps(bv);
            int b = 0;
            for (; b + 8 <= N_BINS; b += 8) {
                __m256 acc = _mm256_loadu_ps(aper + b);
                _mm256_storeu_ps(aper + b, _mm256_fmadd_ps(vbv, _mm256_loadu_ps(br + b), acc));
            }
            for (; b < N_BINS; ++b) aper[b] += bv * br[b];
#elif CTTS_WASM_SIMD
            {
                v128_t vbv = wasm_f32x4_splat(bv);
                int b = 0;
                for (; b + 4 <= N_BINS; b += 4) {
                    wasm_v128_store(aper + b, wasm_f32x4_add(wasm_v128_load(aper + b),
                        wasm_f32x4_mul(vbv, wasm_v128_load(br + b))));
                }
                for (; b < N_BINS; ++b) aper[b] += bv * br[b];
            }
#else
            for (int b = 0; b < N_BINS; ++b) aper[b] += bv * br[b];
#endif
        }
        float gate = sigmoid((mt[0] - hdr_.silence_gate_thresh) * hdr_.silence_gate_slope);
        float env_arr[N_BINS], nmag_arr[N_BINS];
#if CTTS_AVX2
        {
            const __m256 m_lo = _mm256_set1_ps(-12.0f), m_hi = _mm256_set1_ps(6.0f);
            const __m256 n_lo = _mm256_set1_ps(-4.0f), n_hi = _mm256_set1_ps(3.0f);
            const __m256 a_lo = _mm256_set1_ps(0.03f), one = _mm256_set1_ps(1.0f);
            const __m256 vgate = _mm256_set1_ps(gate), vvc = _mm256_set1_ps(vc);
            int b = 0;
            for (; b + 8 <= N_BINS; b += 8) {
                __m256 em = _mm256_mul_ps(fast_expf_avx2(_mm256_max_ps(m_lo, _mm256_min_ps(m_hi, _mm256_loadu_ps(mcep_proj + b)))), vgate);
                _mm256_storeu_ps(env_arr + b, em);
                __m256 ap = _mm256_max_ps(a_lo, _mm256_min_ps(one, _mm256_loadu_ps(aper + b)));
                __m256 mix = _mm256_fnmadd_ps(vvc, _mm256_sub_ps(one, ap), one);
                __m256 nm_v = _mm256_mul_ps(_mm256_mul_ps(em, mix), fast_expf_avx2(_mm256_max_ps(n_lo, _mm256_min_ps(n_hi, _mm256_loadu_ps(raw_h2 + 2 * N_BINS + b)))));
                _mm256_storeu_ps(nmag_arr + b, nm_v);
            }
            for (; b < N_BINS; ++b) {
                float em = fast_expf(clampf(mcep_proj[b], -12.0f, 6.0f)) * gate;
                env_arr[b] = em;
                float ap = clampf(aper[b], 0.03f, 1.0f);
                nmag_arr[b] = em * (1.0f - vc * (1.0f - ap)) * fast_expf(clampf(raw_h2[2 * N_BINS + b], -4.0f, 3.0f));
            }
        }
#elif CTTS_WASM_SIMD
        {
            const v128_t m_lo = wasm_f32x4_splat(-12.0f), m_hi = wasm_f32x4_splat(6.0f);
            const v128_t n_lo = wasm_f32x4_splat(-4.0f), n_hi = wasm_f32x4_splat(3.0f);
            const v128_t a_lo = wasm_f32x4_splat(0.03f), one = wasm_f32x4_splat(1.0f);
            const v128_t vgate = wasm_f32x4_splat(gate), vvc = wasm_f32x4_splat(vc);
            int b = 0;
            for (; b + 4 <= N_BINS; b += 4) {
                v128_t em = wasm_f32x4_mul(fast_expf_wasm(
                    wasm_f32x4_max(m_lo, wasm_f32x4_min(m_hi, wasm_v128_load(mcep_proj + b)))), vgate);
                wasm_v128_store(env_arr + b, em);
                v128_t ap = wasm_f32x4_max(a_lo, wasm_f32x4_min(one, wasm_v128_load(aper + b)));
                v128_t mix = wasm_f32x4_sub(one, wasm_f32x4_mul(vvc, wasm_f32x4_sub(one, ap)));
                v128_t nm_v = wasm_f32x4_mul(wasm_f32x4_mul(em, mix), fast_expf_wasm(
                    wasm_f32x4_max(n_lo, wasm_f32x4_min(n_hi, wasm_v128_load(raw_h2 + 2 * N_BINS + b)))));
                wasm_v128_store(nmag_arr + b, nm_v);
            }
            for (; b < N_BINS; ++b) {
                float em = fast_expf(clampf(mcep_proj[b], -12.0f, 6.0f)) * gate;
                env_arr[b] = em;
                float ap = clampf(aper[b], 0.03f, 1.0f);
                nmag_arr[b] = em * (1.0f - vc * (1.0f - ap)) * fast_expf(clampf(raw_h2[2 * N_BINS + b], -4.0f, 3.0f));
            }
        }
#else
        for (int b = 0; b < N_BINS; ++b) {
            float em = fast_expf(clampf(mcep_proj[b], -12.0f, 6.0f)) * gate;
            env_arr[b] = em;
            float ap = clampf(aper[b], 0.03f, 1.0f);
            nmag_arr[b] = em * (1.0f - vc * (1.0f - ap)) * fast_expf(clampf(raw_h2[2 * N_BINS + b], -4.0f, 3.0f));
        }
#endif
#if CTTS_AVX2
        {
            const __m256 vcreak = _mm256_set1_ps(creak_g);
            const __m256 vscale = _mm256_set1_ps(min_phase_scale);
            const __m256 vone = _mm256_set1_ps(1.0f);
            int b = 0;
            for (; b + 8 <= N_BINS; b += 8) {
                __m256 xr = _mm256_fmadd_ps(vcreak, _mm256_loadu_ps(xc_re + b), _mm256_loadu_ps(xh_re + b));
                __m256 xi = _mm256_fmadd_ps(vcreak, _mm256_loadu_ps(xc_im + b), _mm256_loadu_ps(xh_im + b));
                __m256 env = _mm256_loadu_ps(env_arr + b);
                __m256 g_re = _mm256_mul_ps(env, _mm256_add_ps(vone, _mm256_loadu_ps(raw_h2 + b)));
                __m256 g_im = _mm256_mul_ps(env, _mm256_loadu_ps(raw_h2 + N_BINS + b));
                __m256 sp, cp;
                sincos_avx2(_mm256_mul_ps(_mm256_loadu_ps(mcep_proj + N_BINS + b), vscale), sp, cp);
                __m256 gr2 = _mm256_fnmadd_ps(g_im, sp, _mm256_mul_ps(g_re, cp));
                __m256 gi2 = _mm256_fmadd_ps(g_re, sp, _mm256_mul_ps(g_im, cp));
                __m256 nmag = _mm256_loadu_ps(nmag_arr + b);
                _mm256_storeu_ps(y_re + b, _mm256_fnmadd_ps(xi, gi2,
                    _mm256_fmadd_ps(xr, gr2, _mm256_mul_ps(_mm256_loadu_ps(xn_re + b), nmag))));
                _mm256_storeu_ps(y_im + b, _mm256_fnmadd_ps(_mm256_set1_ps(-1.0f), _mm256_mul_ps(xi, gr2),
                    _mm256_fmadd_ps(xr, gi2, _mm256_mul_ps(_mm256_loadu_ps(xn_im + b), nmag))));
            }
            for (; b < N_BINS; ++b) {
                float xr = xh_re[b] + creak_g * xc_re[b];
                float xi = xh_im[b] + creak_g * xc_im[b];
                float env_mag = env_arr[b];
                float pmin = mcep_proj[N_BINS + b] * min_phase_scale;
                float g_re = env_mag * (1.0f + raw_h2[b]);
                float g_im = env_mag * raw_h2[N_BINS + b];
                float cp = std::cos(pmin), sp = std::sin(pmin);
                float gr2 = g_re * cp - g_im * sp;
                float gi2 = g_re * sp + g_im * cp;
                float n_mag = nmag_arr[b];
                y_re[b] = xr * gr2 - xi * gi2 + xn_re[b] * n_mag;
                y_im[b] = xr * gi2 + xi * gr2 + xn_im[b] * n_mag;
            }
        }
#elif CTTS_WASM_SIMD
        {
            const v128_t vcreak = wasm_f32x4_splat(creak_g);
            const v128_t vscale = wasm_f32x4_splat(min_phase_scale);
            const v128_t vone = wasm_f32x4_splat(1.0f);
            const v128_t vneg1 = wasm_f32x4_splat(-1.0f);
            int b = 0;
            for (; b + 4 <= N_BINS; b += 4) {
                v128_t xr = wasm_f32x4_add(wasm_v128_load(xh_re + b),
                    wasm_f32x4_mul(vcreak, wasm_v128_load(xc_re + b)));
                v128_t xi = wasm_f32x4_add(wasm_v128_load(xh_im + b),
                    wasm_f32x4_mul(vcreak, wasm_v128_load(xc_im + b)));
                v128_t env = wasm_v128_load(env_arr + b);
                v128_t g_re = wasm_f32x4_mul(env, wasm_f32x4_add(vone, wasm_v128_load(raw_h2 + b)));
                v128_t g_im = wasm_f32x4_mul(env, wasm_v128_load(raw_h2 + N_BINS + b));
                v128_t sp, cp;
                sincos_wasm(wasm_f32x4_mul(wasm_v128_load(mcep_proj + N_BINS + b), vscale), sp, cp);
                v128_t gr2 = wasm_f32x4_sub(wasm_f32x4_mul(g_re, cp), wasm_f32x4_mul(g_im, sp));
                v128_t gi2 = wasm_f32x4_add(wasm_f32x4_mul(g_re, sp), wasm_f32x4_mul(g_im, cp));
                v128_t nmag = wasm_v128_load(nmag_arr + b);
                wasm_v128_store(y_re + b, wasm_f32x4_add(
                    wasm_f32x4_sub(wasm_f32x4_mul(xr, gr2), wasm_f32x4_mul(xi, gi2)),
                    wasm_f32x4_mul(wasm_v128_load(xn_re + b), nmag)));
                wasm_v128_store(y_im + b, wasm_f32x4_add(
                    wasm_f32x4_add(wasm_f32x4_mul(xr, gi2), wasm_f32x4_mul(xi, gr2)),
                    wasm_f32x4_mul(wasm_v128_load(xn_im + b), nmag)));
                (void)vneg1;
            }
            for (; b < N_BINS; ++b) {
                float xr = xh_re[b] + creak_g * xc_re[b];
                float xi = xh_im[b] + creak_g * xc_im[b];
                float env_mag = env_arr[b];
                float pmin = mcep_proj[N_BINS + b] * min_phase_scale;
                float g_re = env_mag * (1.0f + raw_h2[b]);
                float g_im = env_mag * raw_h2[N_BINS + b];
                float cp = std::cos(pmin), sp = std::sin(pmin);
                float gr2 = g_re * cp - g_im * sp;
                float gi2 = g_re * sp + g_im * cp;
                float n_mag = nmag_arr[b];
                y_re[b] = xr * gr2 - xi * gi2 + xn_re[b] * n_mag;
                y_im[b] = xr * gi2 + xi * gr2 + xn_im[b] * n_mag;
            }
        }
#else
        for (int b = 0; b < N_BINS; ++b) {
            float xr = xh_re[b] + creak_g * xc_re[b];
            float xi = xh_im[b] + creak_g * xc_im[b];
            float env_mag = env_arr[b];
            float pmin = mcep_proj[N_BINS + b] * min_phase_scale;
            float g_re = env_mag * (1.0f + raw_h2[b]);
            float g_im = env_mag * raw_h2[N_BINS + b];
            float cp = std::cos(pmin), sp = std::sin(pmin);
            float gr2 = g_re * cp - g_im * sp;
            float gi2 = g_re * sp + g_im * cp;
            float n_mag = nmag_arr[b];
            y_re[b] = xr * gr2 - xi * gi2 + xn_re[b] * n_mag;
            y_im[b] = xr * gi2 + xi * gr2 + xn_im[b] * n_mag;
        }
#endif
        double tg3 = s_acc ? now_ms() : 0.0;
        if (s_acc) *s_acc += tg3 - tg2;

        g_fft512.irfft(y_re, y_im, y_frame_out);
        for (int n = 0; n < WIN_OUT; ++n) y_frame_out[n] *= w_sqrt_[n];
        double tg4 = i_acc ? now_ms() : 0.0;
        if (i_acc) *i_acc += tg4 - tg3;
    };

    if (g_pool.num_threads() > 1 && T >= 32) {
        y_frames_buf.resize(static_cast<size_t>(T) * WIN_OUT);
        float* y_frames_ptr = y_frames_buf.data();
        double t_dsp0 = now_ms();
        g_pool.parallel_for(T, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                synth_frame(t, y_frames_ptr + static_cast<size_t>(t) * WIN_OUT, nullptr, nullptr, nullptr, nullptr);
            }
        });
        double t_dsp1 = now_ms();
        for (int t = 0; t < T; ++t) {
            const float* yf = y_frames_buf.data() + static_cast<size_t>(t) * WIN_OUT;
            float* aout = audio.data() + static_cast<size_t>(t) * HOP_80HZ;
            for (int n = 0; n < OLA_TAIL; ++n) aout[n] = clampf(yf[n] + prev_tail[n], -0.99f, 0.99f);
            for (int n = OLA_TAIL; n < HOP_80HZ; ++n) aout[n] = clampf(yf[n], -0.99f, 0.99f);
            for (int n = 0; n < OLA_TAIL; ++n) prev_tail[n] = yf[HOP_80HZ + n];
        }
        spec_ms = t_dsp1 - t_dsp0;
        irfft_ms = now_ms() - t_dsp1;
    } else {
        float y_frame[WIN_OUT];
        for (int t = 0; t < T; ++t) {
            synth_frame(t, y_frame, &glott_ms, &rfft_ms, &spec_ms, &irfft_ms);
            float* aout = audio.data() + static_cast<size_t>(t) * HOP_80HZ;
            for (int n = 0; n < OLA_TAIL; ++n) aout[n] = clampf(y_frame[n] + prev_tail[n], -0.99f, 0.99f);
            for (int n = OLA_TAIL; n < HOP_80HZ; ++n) aout[n] = clampf(y_frame[n], -0.99f, 0.99f);
            for (int n = 0; n < OLA_TAIL; ++n) prev_tail[n] = y_frame[HOP_80HZ + n];
        }
    }

    if (st) {
        st->phase = phase;
        st->noise_pos += T;
        std::memcpy(st->ola_tail.data(), prev_tail, sizeof(prev_tail));
    }
    if (prof) {
        prof->voc_nn_ms = t4 - t3;
        prof->voc_glott_ms = glott_ms;
        prof->voc_fft_ms = rfft_ms;
        prof->voc_spec_ms = spec_ms;
        prof->voc_irfft_ola_ms = irfft_ms;
    }
}

std::vector<float> Engine::synthesize_ids(const std::vector<int>& phoneme_ids,
                                          Profile* prof) const {
    const int P = static_cast<int>(phoneme_ids.size());
    // Low-RAM chunked fast path for long utterances (when no per-stage Profile is requested).
    // Keeps C++ activation buffers tiny (~6 MB instead of ~48 MB on 30s+ audio)!
    if (!prof && P > 64) {
        StreamState st;
        init_stream(st);
        std::vector<float> out;
        out.reserve(static_cast<size_t>(P) * 1400);
        const int chunk = 48;
        const int la = 4;
        int pos = 0;
        while (pos < P) {
            int commit = std::min(chunk, P - pos);
            int win = std::min(commit + la, P - pos);
            auto part = stream_step(st, phoneme_ids.data() + pos, win, commit);
            out.insert(out.end(), part.begin(), part.end());
            pos += commit;
        }
        return out;
    }
    const int ed = static_cast<int>(hdr_.enc_dim);
    const int dd = static_cast<int>(hdr_.dec_dim);
    const int nm = static_cast<int>(hdr_.n_mcep);
    const int nb = static_cast<int>(hdr_.n_bap);
    const int nl = static_cast<int>(hdr_.n_latent);
    const int out_dim = 2 + nm + nb + nl + 1;

    double t0 = now_ms();
    const float* emb = get("pred.emb.weight")->data.data();
    std::vector<float> x_enc(P * ed);
    for (int p = 0; p < P; ++p) {
        int id = std::max(0, std::min(static_cast<int>(hdr_.vocab_size) - 1, phoneme_ids[p]));
        const float* e = emb + id * ed;
        float* dst = x_enc.data() + p * ed;
        for (int d = 0; d < ed; ++d) dst[d] = e[d] + enc_spk_[d];
    }
    std::vector<float> enc_out;
    run_block("pred.encoder", x_enc, P, ed, hdr_.enc_heads, hdr_.enc_loops,
              hdr_.enc_window, hdr_.enc_lookahead, hdr_.enc_sinks, nullptr, enc_out);
    double t1 = now_ms();

    std::vector<float> dur_mid(P * 32), log_dur(P);
    linear_f32(enc_out.data(), P, ed, get("pred.dur_head.0.weight")->data.data(), get("pred.dur_head.0.bias")->data.data(), 32, dur_mid.data());
    for (int i = 0; i < P * 32; ++i) dur_mid[i] = silu(dur_mid[i]);
    linear_f32(dur_mid.data(), P, 32, get("pred.dur_head.2.weight")->data.data(), get("pred.dur_head.2.bias")->data.data(), 1, log_dur.data());

    std::vector<int> durs(P);
    int T = 0;
    for (int p = 0; p < P; ++p) {
        durs[p] = std::max(1, static_cast<int>(std::llround(std::exp(clampf(log_dur[p], 0.0f, 4.5f)))));
        T += durs[p];
    }
    std::vector<float> dec_cat(T * (ed + N_POS_FEAT));
    int cur = 0;
    for (int p = 0; p < P; ++p) {
        int d = durs[p];
        float df = static_cast<float>(d), ld = std::log(df);
        const float* ep = enc_out.data() + p * ed;
        for (int j = 0; j < d; ++j, ++cur) {
            float jf = static_cast<float>(j);
            float* dst = dec_cat.data() + cur * (ed + N_POS_FEAT);
            std::memcpy(dst, ep, ed * sizeof(float));
            dst[ed + 0] = (d > 1) ? (jf / std::max(df - 1.0f, 1.0f)) : 0.5f;
            dst[ed + 1] = dst[ed + 0] * dst[ed + 0];
            dst[ed + 2] = std::min(jf, 10.0f) * 0.1f;
            dst[ed + 3] = std::min(df - 1.0f - jf, 10.0f) * 0.1f;
            dst[ed + 4] = ld;
            dst[ed + 5] = std::tanh(static_cast<float>(cur) / 300.0f);
        }
    }
    double t2 = now_ms();

    std::vector<float> dec_in(T * dd), dec_h, raw_out(T * out_dim);
    linear_tensor(dec_cat.data(), T, ed + N_POS_FEAT, *get("pred.dec_in.weight"), get("pred.dec_in.bias")->data.data(), dd, dec_in.data());
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < dd; ++d) dec_in[t * dd + d] += dec_spk_bias_[d];
    run_block("pred.decoder", dec_in, T, dd, hdr_.dec_heads, hdr_.dec_loops,
              hdr_.dec_window, hdr_.dec_lookahead, hdr_.dec_sinks, dec_film_.data(), dec_h);
    linear_tensor(dec_h.data(), T, dd, *get("pred.out_head.weight"), get("pred.out_head.bias")->data.data(), out_dim, raw_out.data());

    const float lf0_mean = get("pred.lf0_mean")->data[0];
    const float lf0_std = get("pred.lf0_std")->data[0];
    const float* mcep_mean = get("pred.mcep_mean")->data.data();
    const float* mcep_std = get("pred.mcep_std")->data.data();
    std::vector<float> lf0(T), voi(T), mcep(T * nm), bap(T * nb), voc_in(T * out_dim);
    for (int t = 0; t < T; ++t) {
        const float* r = raw_out.data() + t * out_dim;
        lf0[t] = clampf(r[0] * lf0_std + lf0_mean, 3.85f, 6.2f);
        voi[t] = sigmoid(r[1]);
        float* vi = voc_in.data() + t * out_dim;
        vi[0] = (lf0[t] - 5.2f) * 2.5f;
        vi[1] = clampf(voi[t], 0.0f, 1.0f);
        for (int m = 0; m < nm; ++m) { float mv = r[2 + m] * mcep_std[m] + mcep_mean[m]; mcep[t * nm + m] = mv; vi[2 + m] = mv * 0.25f; }
        for (int b = 0; b < nb; ++b) { float bv = 0.03f + 0.97f * sigmoid(r[2 + nm + b]); bap[t * nb + b] = bv; vi[2 + nm + b] = bv; }
        for (int l = 0; l < nl; ++l) vi[2 + nm + nb + l] = r[2 + nm + nb + l];
        vi[out_dim - 1] = r[out_dim - 1];
    }
    double t3 = now_ms();

    std::vector<float> audio;
    run_vocoder_frames(voc_in.data(), nullptr, lf0.data(), voi.data(), mcep.data(), bap.data(), T, nullptr, audio, prof);
    if (prof) {
        prof->enc_ms = t1 - t0;
        prof->dur_ms = t2 - t1;
        prof->dec_ms = t3 - t2;
        prof->total_ms = now_ms() - t0;
        prof->n_phonemes = P;
        prof->n_frames = T;
    }
    return audio;
}

std::vector<float> Engine::stream_step(StreamState& st,
                                       const int* phoneme_chunk,
                                       int chunk_len,
                                       int commit_len) const {
    const int ed = static_cast<int>(hdr_.enc_dim);
    const int dd = static_cast<int>(hdr_.dec_dim);
    const int nm = static_cast<int>(hdr_.n_mcep);
    const int nb = static_cast<int>(hdr_.n_bap);
    const int nl = static_cast<int>(hdr_.n_latent);
    const int out_dim = 2 + nm + nb + nl + 1;

    // 1. Streaming encoder (ring-buffer KV)
    const float* emb = get("pred.emb.weight")->data.data();
    std::vector<float> x_enc(chunk_len * ed);
    for (int p = 0; p < chunk_len; ++p) {
        int id = std::max(0, std::min(static_cast<int>(hdr_.vocab_size) - 1, phoneme_chunk[p]));
        const float* e = emb + id * ed;
        float* dst = x_enc.data() + p * ed;
        for (int d = 0; d < ed; ++d) dst[d] = e[d] + enc_spk_[d];
    }
    std::vector<float> enc_chunk;
    run_block_step("pred.encoder", x_enc, chunk_len, commit_len, st.enc_kv, st.enc_pos,
                   ed, hdr_.enc_heads, hdr_.enc_loops, hdr_.enc_window, hdr_.enc_lookahead,
                   hdr_.enc_sinks, nullptr, enc_chunk);

    // 2. Duration regulation
    std::vector<float> dur_mid(chunk_len * 32), log_dur(chunk_len);
    linear_f32(enc_chunk.data(), chunk_len, ed, get("pred.dur_head.0.weight")->data.data(), get("pred.dur_head.0.bias")->data.data(), 32, dur_mid.data());
    for (int i = 0; i < chunk_len * 32; ++i) dur_mid[i] = silu(dur_mid[i]);
    linear_f32(dur_mid.data(), chunk_len, 32, get("pred.dur_head.2.weight")->data.data(), get("pred.dur_head.2.bias")->data.data(), 1, log_dur.data());

    std::vector<int> durs(chunk_len);
    int T_all = 0, T_commit = 0;
    for (int p = 0; p < chunk_len; ++p) {
        durs[p] = std::max(1, static_cast<int>(std::llround(std::exp(clampf(log_dur[p], 0.0f, 4.5f)))));
        T_all += durs[p];
        if (p < commit_len) T_commit += durs[p];
    }
    // BIG WIN: Only decode committed frames + dec_lookahead (4 frames, NOT 50+ halo frames!)
    int T_dec = std::min(T_all, T_commit + static_cast<int>(hdr_.dec_lookahead));

    std::vector<float> dec_cat(T_dec * (ed + N_POS_FEAT));
    int cur = 0;
    for (int p = 0; p < chunk_len && cur < T_dec; ++p) {
        int d = durs[p];
        float df = static_cast<float>(d);
        const float* ep = enc_chunk.data() + p * ed;
        for (int j = 0; j < d && cur < T_dec; ++j, ++cur) {
            float jf = static_cast<float>(j);
            float* dst = dec_cat.data() + cur * (ed + N_POS_FEAT);
            std::memcpy(dst, ep, ed * sizeof(float));
            dst[ed + 0] = (d > 1) ? (jf / std::max(df - 1.0f, 1.0f)) : 0.5f;
            dst[ed + 1] = dst[ed + 0] * dst[ed + 0];
            dst[ed + 2] = std::min(jf, 10.0f) * 0.1f;
            dst[ed + 3] = std::min(df - 1.0f - jf, 10.0f) * 0.1f;
            dst[ed + 4] = std::log(df);
            dst[ed + 5] = std::tanh(static_cast<float>(st.dec_pos + cur) / 300.0f);
        }
    }

    // 3. Streaming decoder (ring-buffer KV, dec_lookahead=4 ONLY!)
    std::vector<float> dec_in(T_dec * dd), dec_h, raw_out(T_dec * out_dim);
    linear_tensor(dec_cat.data(), T_dec, ed + N_POS_FEAT, *get("pred.dec_in.weight"), get("pred.dec_in.bias")->data.data(), dd, dec_in.data());
    for (int t = 0; t < T_dec; ++t)
        for (int d = 0; d < dd; ++d) dec_in[t * dd + d] += dec_spk_bias_[d];
    run_block_step("pred.decoder", dec_in, T_dec, T_commit, st.dec_kv, st.dec_pos,
                   dd, hdr_.dec_heads, hdr_.dec_loops, hdr_.dec_window, hdr_.dec_lookahead,
                   hdr_.dec_sinks, dec_film_.data(), dec_h);
    linear_tensor(dec_h.data(), T_dec, dd, *get("pred.out_head.weight"), get("pred.out_head.bias")->data.data(), out_dim, raw_out.data());

    const float lf0_mean = get("pred.lf0_mean")->data[0];
    const float lf0_std = get("pred.lf0_std")->data[0];
    const float* mcep_mean = get("pred.mcep_mean")->data.data();
    const float* mcep_std = get("pred.mcep_std")->data.data();
    std::vector<float> lf0(T_dec), voi(T_dec), mcep(T_dec * nm), bap(T_dec * nb), voc_in(T_dec * out_dim);
    for (int t = 0; t < T_dec; ++t) {
        const float* r = raw_out.data() + t * out_dim;
        lf0[t] = clampf(r[0] * lf0_std + lf0_mean, 3.85f, 6.2f);
        voi[t] = sigmoid(r[1]);
        float* vi = voc_in.data() + t * out_dim;
        vi[0] = (lf0[t] - 5.2f) * 2.5f;
        vi[1] = clampf(voi[t], 0.0f, 1.0f);
        for (int m = 0; m < nm; ++m) { float mv = r[2 + m] * mcep_std[m] + mcep_mean[m]; mcep[t * nm + m] = mv; vi[2 + m] = mv * 0.25f; }
        for (int b = 0; b < nb; ++b) { float bv = 0.03f + 0.97f * sigmoid(r[2 + nm + b]); bap[t * nb + b] = bv; vi[2 + nm + b] = bv; }
        for (int l = 0; l < nl; ++l) vi[2 + nm + nb + l] = r[2 + nm + nb + l];
        vi[out_dim - 1] = r[out_dim - 1];
    }

    const float* next_x80 = (T_dec > T_commit) ? (voc_in.data() + T_commit * out_dim) : nullptr;
    std::vector<float> audio;
    run_vocoder_frames(voc_in.data(), next_x80, lf0.data(), voi.data(), mcep.data(), bap.data(), T_commit, &st, audio, nullptr);
    return audio;
}

bool Engine::write_wav(const std::string& path, const std::vector<float>& audio, int sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t data_bytes = static_cast<uint32_t>(audio.size() * sizeof(int16_t));
    uint32_t riff_size = 36 + data_bytes;
    uint16_t fmt = 1, ch = 1, bps = 16, block_align = 2;
    uint32_t fmt_size = 16, byte_rate = static_cast<uint32_t>(sr) * 2;
    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8);
    f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&fmt), 2);
    f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&sr), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bps), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_bytes), 4);
    std::vector<int16_t> pcm(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        pcm[i] = static_cast<int16_t>(clampf(audio[i], -1.0f, 1.0f) * 32767.0f);
    }
    f.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
    return true;
}

}  // namespace ctts
