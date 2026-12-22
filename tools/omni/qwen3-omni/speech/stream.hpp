#pragma once
#include "codec.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>

// The producer publishes complete 16-code groups. A single CPU consumer owns all
// codec state and flushes actual PCM before timestamping an output block.
class Stream {
    Codec codec;
    std::ofstream raw;
    Clock::time_point origin;
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Codes> pending;
    std::exception_ptr error;
    bool closed=false;
    std::vector<int16_t> audio;
    std::thread worker;
    double squares=0,peak=0,codec_ms=0,signal=0;
    size_t clipped=0;
    int consumed=0;
    json chunks=json::array();
    void run() try {
        while (true) {
            int target=consumed?8:2;
            std::array<Codes,8> block;
            int n=0;
            {
                std::unique_lock<std::mutex> guard(lock);
                changed.wait(guard,[&]{return closed || int(pending.size())>=target;});
                if (pending.empty()) return;
                while (n<target && !pending.empty()) {
                    block[n++]=pending.front();
                    pending.pop_front();
                }
            }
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
            consumed+=n;
        }
    } catch (...) {
        std::lock_guard<std::mutex> guard(lock);
        error=std::current_exception();
    }
    void join() {
        { std::lock_guard<std::mutex> guard(lock); closed=true; }
        changed.notify_one();
        worker.join();
    }
public:
    Stream(const Weights &w,const std::string &file,Clock::time_point start):codec(w),raw(file,std::ios::binary),origin(start) {
        require(bool(raw),"PCM file");
        worker=std::thread([this]{run();});
    }
    ~Stream() { if (worker.joinable()) join(); }
    void push(const Codes &codes) {
        {
            std::lock_guard<std::mutex> guard(lock);
            if (error) std::rethrow_exception(error);
            require(!closed,"writing to closed PCM stream");
            pending.push_back(codes);
        }
        changed.notify_one();
    }
    void finish(int frames) {
        join();
        if (error) std::rethrow_exception(error);
        require(frames>0 && frames==consumed && int(audio.size())==sample_count(frames),"incomplete PCM stream");
        raw.close();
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
        s.update({{"first_pcm_ms",chunks.front().at("ready_ms")},{"last_pcm_ms",chunks.back().at("ready_ms")},
                  {"first_signal_ms",signal?json(signal):json(nullptr)},{"chunks",chunks},{"frames",consumed},
                  {"sample_rate",24000},{"samples",audio.size()},{"duration_s",audio.size()/24000.},
                  {"peak",peak},{"rms",std::sqrt(squares/audio.size())},{"clipped_fraction",double(clipped)/audio.size()},
                  {"codec_and_sink_ms",codec_ms}});
    }
};
