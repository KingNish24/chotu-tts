#include "ctts_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static inline double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static std::vector<int> parse_ids(const std::string& csv) {
    std::vector<int> ids;
    size_t i = 0;
    while (i < csv.size()) {
        while (i < csv.size() && (csv[i] == ' ' || csv[i] == ',')) ++i;
        if (i >= csv.size()) break;
        size_t j = i;
        while (j < csv.size() && csv[j] != ',') ++j;
        ids.push_back(std::atoi(csv.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("Usage: ctts_cli <model.ctts> <voice.bin> <ids_csv> [out_dir] [runs=5] [threads=1]\n");
        return 1;
    }
    std::string model_path = argv[1];
    std::string voice_path = argv[2];
    std::vector<int> ids = parse_ids(argv[3]);
    std::string out_dir = (argc >= 5) ? argv[4] : "outputs/ctts";
    int runs = (argc >= 6) ? std::max(1, std::atoi(argv[5])) : 5;
    int threads = (argc >= 7) ? std::atoi(argv[6]) : 1;

    // Measure TRUE cold load + cold TTFA (first chunk right after load!)
    double t_cold0 = now_ms();
    ctts::Engine eng;
    eng.set_threads(threads);
    std::string err;
    if (!eng.load_model(model_path, &err)) {
        std::fprintf(stderr, "load_model error: %s\n", err.c_str());
        return 1;
    }
    if (!eng.load_voice(voice_path, &err)) {
        std::fprintf(stderr, "load_voice error: %s\n", err.c_str());
        return 1;
    }
    double cold_load_ms = now_ms() - t_cold0;

    // Cold TTFA (chunk_size=2, lookahead=2 — exact match to OnnxBackend default)
    {
        ctts::StreamState st;
        eng.init_stream(st);
        int c0 = std::min(2, static_cast<int>(ids.size()));
        int win = std::min(c0 + 2, static_cast<int>(ids.size()));
        double ts0 = now_ms();
        auto first_audio = eng.stream_step(st, ids.data(), win, c0);
        double first_chunk_ms = now_ms() - ts0;
        double cold_ttfa_ms = now_ms() - t_cold0;
        std::printf("Loaded %s (mode=%s, threads=%d, cold_load=%.2f ms, phonemes=%lu)\n",
                    model_path.c_str(),
                    eng.flags() == 1 ? "INT8->FMA" : "FP32",
                    eng.num_threads(),
                    cold_load_ms,
                    static_cast<unsigned long>(ids.size()));
        std::printf("COLD TTFA (load + voice + 1st chunk %d+%d tok -> %lu samples): %.2f ms (1st_chunk_only=%.2f ms)\n",
                    c0, win - c0, static_cast<unsigned long>(first_audio.size()), cold_ttfa_ms, first_chunk_ms);
    }

    struct Cfg {
        const char* label;
        int ew;
        int dw;
    };
    const Cfg cfgs[3] = {
        {"w32_32", 28, 26},
        {"half_32_64", 28, 58},
        {"full_64_128", 60, 122},
    };
    const char* mode = (eng.flags() == 1) ? "int8" : "fp32";

    for (const auto& c : cfgs) {
        eng.set_windows(c.ew, c.dw);
        // 1. Full-utterance benchmark
        (void)eng.synthesize_ids(ids);
        std::vector<double> totals;
        ctts::Profile best_p;
        std::vector<float> wav;
        for (int r = 0; r < runs; ++r) {
            ctts::Profile p;
            wav = eng.synthesize_ids(ids, &p);
            totals.push_back(p.total_ms);
            if (r == 0 || p.total_ms < best_p.total_ms) best_p = p;
        }
        std::sort(totals.begin(), totals.end());
        double med_ms = totals[totals.size() / 2];
        double audio_s = static_cast<double>(wav.size()) / ctts::FS;
        double rtf = (med_ms / 1000.0) / audio_s;

        std::string wav_path = out_dir + "/cpp_" + c.label + "_" + mode + ".wav";
        ctts::Engine::write_wav(wav_path, wav);

        // 2. Streaming TTFA & total streaming benchmark (chunk=2, la=2, growth=8 like OnnxBackend!)
        std::vector<double> s_ttfa, s_tot;
        std::vector<float> s_wav;
        for (int r = 0; r < runs; ++r) {
            ctts::StreamState st;
            eng.init_stream(st);
            s_wav.clear();
            int pos = 0, chunk = 2, la = 2;
            double t0 = now_ms(), ttfa = 0.0;
            while (pos < static_cast<int>(ids.size())) {
                int commit = std::min(chunk, static_cast<int>(ids.size()) - pos);
                int win = std::min(commit + la, static_cast<int>(ids.size()) - pos);
                auto a = eng.stream_step(st, ids.data() + pos, win, commit);
                if (pos == 0) ttfa = now_ms() - t0;
                s_wav.insert(s_wav.end(), a.begin(), a.end());
                pos += commit;
                chunk += 8;
            }
            s_ttfa.push_back(ttfa);
            s_tot.push_back(now_ms() - t0);
        }
        std::sort(s_ttfa.begin(), s_ttfa.end());
        std::sort(s_tot.begin(), s_tot.end());
        double stream_audio_s = static_cast<double>(s_wav.size()) / ctts::FS;
        std::string swav_path = out_dir + "/cpp_stream_" + c.label + "_" + mode + ".wav";
        ctts::Engine::write_wav(swav_path, s_wav);

        std::printf("\n[%s %s] win=(enc=%d, dec=%d) frames=%d audio=%.2fs\n",
                    c.label, mode, eng.enc_total_window(), eng.dec_total_window(), best_p.n_frames, audio_s);
        std::printf("  FULL:   median=%.2f ms  min=%.2f ms  RTF=%.5f (%.1fx RT)\n",
                    med_ms, totals.front(), rtf, 1.0 / rtf);
        std::printf("  STREAM: warm_TTFA=%.2f ms  total=%.2f ms  RTF=%.5f (%.1fx RT)  audio=%.2fs\n",
                    s_ttfa[s_ttfa.size() / 2], s_tot[s_tot.size() / 2],
                    (s_tot[s_tot.size() / 2] / 1000.0) / stream_audio_s,
                    stream_audio_s / (s_tot[s_tot.size() / 2] / 1000.0), stream_audio_s);
        std::printf("  breakdown (min): enc=%.2f dur=%.2f dec=%.2f voc_nn=%.2f glott=%.2f rfft=%.2f spec=%.2f irfft_ola=%.2f ms\n",
                    best_p.enc_ms, best_p.dur_ms, best_p.dec_ms, best_p.voc_nn_ms,
                    best_p.voc_glott_ms, best_p.voc_fft_ms, best_p.voc_spec_ms, best_p.voc_irfft_ola_ms);
    }
    return 0;
}
