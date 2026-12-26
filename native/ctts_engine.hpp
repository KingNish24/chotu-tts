#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ctts {

static constexpr int FS = 24000;
static constexpr int HOP_80HZ = 300;
static constexpr int WIN_OUT = 512;
static constexpr int OLA_TAIL = 212;
static constexpr int N_BINS = 257;
static constexpr int N_POS_FEAT = 6;
static constexpr int N_NOISE_FRAMES = 64;
static constexpr int N_CREAK_FRAMES = 32;

struct Header {
    char magic[4];
    uint32_t version;
    uint32_t flags;  // 0=fp32, 1=int8_per_row
    uint32_t num_tensors;
    uint32_t vocab_size;
    uint32_t pad_id;
    uint32_t voice_dim;
    uint32_t enc_dim;
    uint32_t enc_heads;
    uint32_t enc_loops;
    uint32_t enc_sinks;
    uint32_t enc_window;
    uint32_t enc_lookahead;
    uint32_t dec_dim;
    uint32_t dec_heads;
    uint32_t dec_loops;
    uint32_t dec_sinks;
    uint32_t dec_window;
    uint32_t dec_lookahead;
    uint32_t film_hidden;
    uint32_t n_mcep;
    uint32_t n_bap;
    uint32_t n_latent;
    uint32_t voc_dim;
    uint32_t voc_mid_dim;
    uint32_t voc_head_mid;
    float silence_gate_thresh;
    float silence_gate_slope;
    uint32_t voc_lookahead;
    uint32_t reserved[3];
};

struct Tensor {
    std::string name;
    uint8_t dtype = 0;  // 0=fp32, 1=int8_per_row, 2=fp16
    std::vector<uint32_t> dims;
    std::vector<float> data;          // FP32 weights (always present for fp32/fp16; optional for int8)
    std::vector<int8_t> qdata;        // Packed INT8 weights [rows * pad_cols] (dtype == 1, 32-byte padded rows)
    std::vector<float> qscales;       // Per-row FP32 scales [rows] (dtype == 1)
    std::vector<int32_t> qrow_sum;    // Precomputed 128 * sum_k qdata[r, k] for u8*i8 vpmaddubsw (dtype == 1)
    uint32_t pad_cols = 0;            // (cols + 31) & ~31 for dtype == 1
    uint32_t rows() const { return dims.empty() ? 0 : dims[0]; }
    uint32_t cols() const {
        if (dims.size() < 2) return 1;
        uint32_t c = 1;
        for (size_t i = 1; i < dims.size(); ++i) c *= dims[i];
        return c;
    }
};

struct Profile {
    double enc_ms = 0.0;
    double dur_ms = 0.0;
    double dec_ms = 0.0;
    double voc_nn_ms = 0.0;
    double voc_glott_ms = 0.0;
    double voc_fft_ms = 0.0;
    double voc_spec_ms = 0.0;
    double voc_irfft_ola_ms = 0.0;
    double total_ms = 0.0;
    int n_phonemes = 0;
    int n_frames = 0;
};

struct RingKV {
    int loops = 0;
    int heads = 0;
    int window = 0;
    int hd = 0;
    int count = 0;   // valid entries currently in buffer (<= window)
    int write_p = 0; // next write slot in [0, window)
    std::vector<float> k;  // [loops, window, heads * hd]
    std::vector<float> v;  // [loops, window, heads * hd]

    void init(int L, int H, int W, int D) {
        loops = L; heads = H; window = W; hd = D;
        count = 0; write_p = 0;
        size_t sz = static_cast<size_t>(L) * W * H * D;
        k.assign(sz, 0.0f);
        v.assign(sz, 0.0f);
    }
    void reset() {
        count = 0; write_p = 0;
        std::fill(k.begin(), k.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
    }
};

struct StreamState {
    RingKV enc_kv;
    RingKV dec_kv;
    int64_t enc_pos = 0;
    int64_t dec_pos = 0;
    std::vector<float> stem_buf;   // [stem_pad_left, in_dim]
    std::vector<float> conv_buf[4]; // [pad_l, voc_dim]
    double phase = 0.0;
    std::vector<float> ola_tail;   // [OLA_TAIL]
    int64_t noise_pos = 0;
};

class Engine {
public:
    bool load_model(const std::string& path, std::string* err = nullptr);
    bool load_model_memory(const uint8_t* buf, size_t size, std::string* err = nullptr);
    bool load_voice(const std::string& path, std::string* err = nullptr);
    bool load_voice_memory(const uint8_t* buf, size_t size, std::string* err = nullptr);
    void set_windows(int enc_window, int dec_window);
    void set_threads(int n_threads);
    int num_threads() const { return n_threads_; }

    int enc_window() const { return static_cast<int>(hdr_.enc_window); }
    int dec_window() const { return static_cast<int>(hdr_.dec_window); }
    int enc_total_window() const { return static_cast<int>(hdr_.enc_sinks + hdr_.enc_window + hdr_.enc_lookahead); }
    int dec_total_window() const { return static_cast<int>(hdr_.dec_sinks + hdr_.dec_window + hdr_.dec_lookahead); }
    double load_ms() const { return load_ms_; }
    uint32_t flags() const { return hdr_.flags; }

    // Full-utterance synthesis
    std::vector<float> synthesize_ids(const std::vector<int>& phoneme_ids,
                                      Profile* prof = nullptr) const;

    // True stateful ring-buffer streaming API (O(c_end) KV updates!)
    void init_stream(StreamState& st) const;
    std::vector<float> stream_step(StreamState& st,
                                   const int* phoneme_chunk,
                                   int chunk_len,
                                   int commit_len) const;

    static bool write_wav(const std::string& path, const std::vector<float>& audio, int sr = FS);

private:
    const Tensor* get(const std::string& name) const;
    void init_dsp_buffers();
    void run_block(const std::string& prefix,
                   const std::vector<float>& x,
                   int seq_len,
                   int dim,
                   int heads,
                   int loops,
                   int window,
                   int lookahead,
                   int sinks,
                   const float* film,
                   std::vector<float>& out) const;

    void run_block_step(const std::string& prefix,
                        const std::vector<float>& x_chunk,
                        int chunk_len,
                        int commit_len,
                        RingKV& kv,
                        int64_t& pos_offset,
                        int dim,
                        int heads,
                        int loops,
                        int window,
                        int lookahead,
                        int sinks,
                        const float* film,
                        std::vector<float>& out) const;

    void run_vocoder_frames(const float* voc_in,
                            const float* next_x80,
                            const float* lf0,
                            const float* voi,
                            const float* mcep,
                            const float* bap,
                            int T,
                            StreamState* st,  // nullptr for full-utterance
                            std::vector<float>& audio,
                            Profile* prof = nullptr) const;

    Header hdr_{};
    double load_ms_ = 0.0;
    int n_threads_ = 1;
    std::unordered_map<std::string, Tensor> tensors_;

    // Voice conditioning (loaded directly from baked FP16 voice .bin!)
    std::vector<float> enc_spk_;
    std::vector<float> dec_spk_bias_;
    std::vector<float> dec_film_;
    std::vector<float> voc_film_;

    // Deterministic DSP tables (0 bytes in .ctts file)
    std::vector<float> w_sqrt_;
    std::vector<float> phi_fused_;
    std::vector<float> bap_mat_;
    std::vector<float> noise_re_;
    std::vector<float> noise_im_;
    std::vector<float> creak_re_;
    std::vector<float> creak_im_;
    std::vector<float> enc_inv_freq_;
    std::vector<float> dec_inv_freq_;
    std::vector<float> stem_w_unfold_;
    std::vector<float> dwconv_t_;  // Transposed [block][k][vd] dwconv weights (SIMD builds)
};

}  // namespace ctts
