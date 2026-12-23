#pragma once
#include "condition.hpp"
#include <functional>
#include "predictor.hpp"
using History=std::array<bool,2048>;
constexpr int layers=20,eos=2150;
struct Frame { Hidden hidden; Scores scores; };
struct Cursor {
    int next=0;
    std::array<float,2048> mask;
    Cursor() { reset(); }
    void reset() {
        next=0;
        mask.fill(-1e9f);
        mask.back()=0;
    }
    void advance(int position) {
        require(position==next && position<2048,"Talker KV position");
        if (position) mask[position-1]=0;
        ++next;
    }
};
#ifdef AX_TARGET
#include "talker_device.hpp"
#ifdef OMNI_SPEECH_ACCELERATED
#include "batch18.hpp"
#endif
#include "predictor_device.hpp"
#else
#include "cpu17.hpp"
#endif
template <typename T>
static void finite(const T &row, const char *what) {
    if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("non-finite ") + what);
}

static int semantic(const Scores &logits, const Scores &noise, const History &seen) {
    // The only special token eligible for sampling is EOS. Penalize each seen ID once.
    finite(logits, "semantic logits");
    std::array<float, 2049> scaled;
    for (int i = 0; i < 2048; ++i) {
        float x = logits[i];
        if (seen[i]) x = x < 0 ? x * 1.05f : x / 1.05f;
        scaled[i] = x / .9f;
    }
    scaled.back() = logits[eos] / .9f;
    auto rank = scaled;
    std::nth_element(rank.begin(), rank.begin()+49, rank.end(), std::greater<float>());
    const float threshold = rank[49];
    const float high = *std::max_element(scaled.begin(), scaled.end());
    double best = -1;
    int chosen = -1;
    for (int i = 0; i <= 2048; ++i) {
        if (scaled[i] < threshold) continue;
        const int id = i == 2048 ? eos : i;
        const double score = std::exp(double(scaled[i]) - high) / noise[id];
        if (score > best) { best = score; chosen = id; }
    }
    require(chosen >= 0, "no semantic candidate");
    return chosen;
}

static Hidden embedding(const uint8_t *table, int id) {
    Hidden out;
    table += size_t(id) * cp::H * 2;
    for (int j = 0; j < cp::H; ++j) {
        uint16_t word;
        std::memcpy(&word, table+2*j, sizeof(word));
        // BF16 is the high half of an IEEE FP32 word. No rounding on expansion.
        uint32_t bits = uint32_t(word) << 16;
        std::memcpy(&out[j], &bits, sizeof(bits));
    }
    return out;
}


// All mutable state is reset on prefill. The only fixed sample inputs are i.i.d.
// seed-42 exponentials, shared across requests for deterministic comparisons.
struct Acoustic {
    cp::Assets params;
#ifdef AX_TARGET
#ifdef OMNI_SPEECH_ACCELERATED
    BatchTalker talker;
#else
    TalkerDevice talker;
#endif
    cp::PredictorDevice predictor;
#else
    host17::HostTalker talker;
    host17::HostPredictor predictor;
#endif
    const float *semantic_table;
    const uint8_t *residual_table;
    std::vector<Scores> sem_noise;
    std::vector<cp::Scores> residual_noise;
    Frame out;
    Codes codes;
    Feed next;
    History seen{};
    Cursor cursor;
    int position=0,frames=0,last_semantic=-1;
    double reset_ms=0,prefill_ms=0,interleave_ms=0,semantic_ms=0,predictor_ms=0,talker_ms=0;
    explicit Acoustic(const Weights &w) {
        require(w.spec.at("max_frames")==600 && w.spec.at("seed")==42 && params.spec.at("version")==1,"sampling configuration");
        semantic_table=w.flat("talker.model.codec_embedding.weight",3072*1024);
        residual_table=params.part("embeddings",cp::heads*cp::V*cp::H,2);
        sem_noise=read_exact<Scores>("semantic.f32",601);
        residual_noise=read_exact<cp::Scores>("residual.f32",600*cp::heads);
        auto valid=[](float v){return v>0 && std::isfinite(v);};
        for (auto &row:sem_noise) require(std::all_of(row.begin(),row.end(),valid),"semantic noise");
        for (auto &row:residual_noise) require(std::all_of(row.begin(),row.end(),valid),"predictor noise");
        talker.open(json::parse(std::ifstream("m14/layout.json")));
        predictor.open(params);
    }
    void step(const Feed &input,bool emit_head) {
        const int slot=cursor.next;
        cursor.advance(slot);
        talker.run(slot,input,cursor,out,emit_head);
        if (emit_head) { finite(out.hidden,"Talker output"); finite(out.scores,"Talker logits"); }
    }
    void prefill(const Conditioning &q,const std::function<void()> &tick={}) {
        auto start=Clock::now();
        require(!q.prefix.empty() && q.prefix.size()<2048 && q.positions.size()==q.prefix.size(),"Talker context");
        cursor.reset();
        talker.reset();
        seen.fill(false);
        frames=0;
        last_semantic=-1;
        reset_ms=ms(start);
        start=Clock::now();
        interleave_ms=0;
#ifdef OMNI_SPEECH_ACCELERATED
        talker.run_prefix(q.prefix,cursor,out,tick,interleave_ms);
        finite(out.hidden,"Talker prefix output");
        finite(out.scores,"Talker prefix logits");
#else
        for (size_t i=0;i<q.prefix.size();++i) {
            step(q.prefix[i],i+1==q.prefix.size());
            if (tick) {
                auto before=Clock::now();
                tick();
                interleave_ms+=ms(before);
            }
        }
#endif
        position=q.positions.back()[0]+1;
        prefill_ms=ms(start)-interleave_ms;
    }
    bool predict() {
        auto t=Clock::now();
        require(frames<=600,"frame capacity");
        last_semantic=semantic(out.scores,sem_noise[frames],seen);
        semantic_ms=ms(t);
        if (last_semantic==eos) return false;
        require(frames<600 && cursor.next<2048,"acoustic history exhausted");
        codes[0]=last_semantic;
        seen[last_semantic]=true;
        t=Clock::now();
        cp::State k,v;
        cp::Scores scores;
        double sync;
        predictor.run(0,out.hidden,k,v,scores,sync);
        Hidden x;
        std::copy_n(semantic_table+last_semantic*1024,1024,x.begin());
        next.x=x;
        for (int i=0;i<cp::heads;++i) {
            predictor.run(i+1,x,k,v,scores,sync);
            finite(scores,"residual logits");
            const int id=cp::sample_top(scores,residual_noise[frames*cp::heads+i].data());
            require(id>=0 && id<2048,"sampled residual");
            codes[i+1]=id;
            x=embedding(residual_table,i*cp::V+id);
            for (int j=0;j<1024;++j) next.x[j]+=x[j];
        }
        predictor_ms=ms(t);
        return true;
    }
    void feedback(const Hidden &text) {
        auto t=Clock::now();
        for (int j=0;j<1024;++j) next.x[j]+=text[j];
        next.cs=mrope({position,position,position});
        step(next,true);
        ++position;
        ++frames;
        talker_ms=ms(t);
    }
};
