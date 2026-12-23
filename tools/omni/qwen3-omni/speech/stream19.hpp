#pragma once
#include "codec19.hpp"

// The calling thread owns all four-core submissions. Timestamp only after writing PCM.
class Stream {
    Codec codec;
    std::ofstream raw;
    Clock::time_point origin;
    std::array<Codes,8> block;
    std::vector<int16_t> audio;
    double squares=0,peak=0,codec_ms=0,signal=0;
    size_t clipped=0;
    int n=0,consumed=0;
    bool closed=false;
    json chunks=json::array(),details=json::array();
    void emit() {
        auto start=Clock::now();
        auto samples=codec.push(block.data(),n);
        const size_t offset=audio.size();
        audio.resize(offset+samples.size());
        bool audible=false;
        for (size_t i=0;i<samples.size();++i) {
            const double v=samples[i];
            if (std::abs(v)>=.001) audible=true;
            peak=std::max(peak,std::abs(v));
            squares+=v*v;
            clipped+=std::abs(v)>=1;
            audio[offset+i]=int16_t(std::clamp<long>(std::lrint(v*32768),-32768,32767));
        }
        raw.write(reinterpret_cast<const char *>(audio.data()+offset),samples.size()*2);
        require(bool(raw.flush()),"PCM flush");
        double at=ms(origin),busy=ms(start);
        if (audible && !signal) signal=at;
        codec_ms+=busy;
        chunks.push_back({{"start_frame",consumed},{"end_frame",consumed+n},{"samples",samples.size()},
                          {"ready_ms",at},{"codec_and_sink_ms",busy}});
        details.push_back(codec.stats);
        consumed+=n;
        n=0;
    }
public:
    Stream(const Weights &w,WaveBackend &device,const std::string &file,Clock::time_point start)
        :codec(w,device),raw(file,std::ios::binary),origin(start) { require(bool(raw),"PCM file"); }
    void push(const Codes &codes) {
        require(!closed,"writing to closed PCM stream");
        block.at(n++)=codes;
        if (n==(consumed?8:2)) emit();
    }
    void finish(int frames) {
        require(!closed,"duplicate finish");
        closed=true;
        if (n) emit();
        require(frames>0 && frames==consumed && int(audio.size())==sample_count(frames),"incomplete PCM stream");
        raw.close();
        require(bool(raw),"close PCM");
    }
    void save(const std::string &name,json &s) const {
        // WAVE wrapping is a convenience after all PCM and text have been emitted.
        std::ofstream file(name,std::ios::binary);
        auto u16=[&](uint16_t v){file.write(reinterpret_cast<const char *>(&v),2);};
        auto u32=[&](uint32_t v){file.write(reinterpret_cast<const char *>(&v),4);};
        file.write("RIFF",4); u32(36+audio.size()*2); file.write("WAVEfmt ",8); u32(16);
        u16(1); u16(1); u32(24000); u32(48000); u16(2); u16(16); file.write("data",4); u32(audio.size()*2);
        file.write(reinterpret_cast<const char *>(audio.data()),audio.size()*2);
        require(bool(file.flush()),"WAV file");
        s["wave_packets"]=details;
        s.update({{"first_pcm_ms",chunks.front().at("ready_ms")},{"last_pcm_ms",chunks.back().at("ready_ms")},
                  {"first_signal_ms",signal?json(signal):json(nullptr)},{"chunks",chunks},{"frames",consumed},
                  {"sample_rate",24000},{"samples",audio.size()},{"duration_s",audio.size()/24000.},
                  {"peak",peak},{"rms",std::sqrt(squares/audio.size())},{"clipped_fraction",double(clipped)/audio.size()},
                  {"codec_and_sink_ms",codec_ms}});
    }
};
