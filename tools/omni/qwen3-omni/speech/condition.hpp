#pragma once
#include "math17.hpp"

constexpr const char *model_file="../Qwen3-Omni-30B-A3B-NVFP4.gguf";
constexpr const char *projector_file="../mmproj-Qwen3-Omni-30B-A3B-BF16.gguf";
using Position=std::array<int32_t,3>;

struct Embeddings {
    std::vector<uint8_t> raw;
    explicit Embeddings(const json &spec) {
        auto &m=spec.at("embedding");
        require(m.at("type")=="Q8_0" && m.at("bytes")==152064*64*34,"Thinker embedding layout");
        raw.resize(m.at("bytes").get<size_t>());
        std::ifstream f(model_file,std::ios::binary);
        f.seekg(m.at("offset").get<size_t>());
        require(bool(f.read(reinterpret_cast<char *>(raw.data()),raw.size())),"Thinker embedding");
    }
    void lookup(int id,float *dst) const {
        require(id>=0 && id<152064,"Thinker token");
        auto *p=raw.data()+size_t(id)*64*34;
        for (int b=0;b<64;++b,p+=34) {
            uint16_t h;
            std::memcpy(&h,p,2);
            const float scale=fp16(h);
            for (int j=0;j<32;++j) dst[32*b+j]=scale*int8_t(p[j+2]);
        }
    }
};

inline std::array<float,128> mrope(Position p) {
    static const auto inv=[] {
        std::array<float,64> r;
        for (int i=0;i<64;++i) r[i]=1.f/std::pow(1000000.f,i/64.f);
        return r;
    }();
    std::array<float,128> cs;
    for (int j=0;j<64;++j) {
        // Qwen3-Omni interleaves T, Y and X. The last four pairs return to T.
        float a=inv[j]*p[j<60?j%3:0];
        cs[j]=std::cos(a);
        cs[64+j]=std::sin(a);
    }
    return cs;
}

struct Conditioning {
    std::vector<Feed> prefix;
    std::vector<Position> positions;
    std::vector<Hidden> trailing;
    Hidden pad;
    const Hidden &after(size_t frame) const { return frame<trailing.size()?trailing[frame]:pad; }
};

inline Matrix project(const Matrix &x,const Weights &w,const std::string &kind) {
    auto base="talker."+kind+"_projection.linear_fc";
    auto h=linear(x,w,base+"1");
    #pragma omp parallel for if(h.rows>16)
    for (size_t k=0;k<h.v.size();++k) h.v[k]=silu(h.v[k]);
    return linear(h,w,base+"2");
}

inline Conditioning condition(const Weights &w,const Embeddings &embed,const json &req,const std::vector<float> &media) {
    std::vector<int> ids,text;
    std::vector<Position> pos;
    auto &mp=req.at("media_positions");
    size_t next=0;
    int end=0;
    for (const auto &chunk:req.at("chunks")) {
        int type=chunk.at("type"), n=chunk.at("rows"), start=chunk.at("start");
        end=chunk.at("end");
        require(start>=0 && n>0 && n<=4096 && start<end && end<=4096,"invalid chunk");
        if (type==0) {
            auto &tokens=chunk.at("ids");
            require(int(tokens.size())==n && end==start+n,"text positions");
            for (int j=0;j<n;++j) {
                ids.push_back(tokens.at(j));
                text.push_back(ids.back());
                pos.push_back({start+j,start+j,start+j});
            }
        } else {
            require(type==1 || type==2,"unknown media");
            for (int j=0;j<n;++j) {
                const auto p=mp.at(next++).get<Position>();
                for (auto v:p) require(v>=start && v<end,"invalid media position");
                pos.push_back(p);
                ids.push_back(-1);
            }
        }
    }
    const auto tokens=req.at("tokens").get<std::vector<int>>();
    const size_t n=ids.size();
    require(n>=8 && n+6<=2048 && !tokens.empty() && tokens.size()<=512 &&
            ids[0]==151644 && ids[1]==872 && ids[2]==198 && ids[n-3]==151644 && ids[n-2]==77091 && ids[n-1]==198 &&
            std::count(ids.begin(),ids.end(),151644)==2,"single turn ChatML or Talker capacity");
    require(end==req.at("kv_max").get<int>()+1 && next==mp.size() && media.size()==next*2048,"layer 24 shape");
    const int nt=int(text.size());
    // The last sampled token has not been evaluated by the Thinker, including on a length stop.
    const bool open=req.value("stop","")=="open";
    require(open || tokens.size()>=2,"empty Thinker reply");
    text.insert(text.end(),tokens.begin(),tokens.end()-(open?0:1));
    Matrix x(int(text.size())+3,2048);
    for (int i=0;i<int(text.size());++i) embed.lookup(text[i],x[i]);
    std::copy_n(w.flat("thinker.tts_special.weight",3*2048),3*2048,x[int(text.size())]);
    Matrix txt=project(x,w,"text"),mm;
    if (next) {
        Matrix m(int(next),2048);
        m.v=media;
        mm=project(m,w,"hidden");
    }
    Conditioning q;
    q.prefix.resize(n+6);
    int ti=0,mi=0;
    for (size_t i=0;i<n;++i) {
        const float *row=ids[i]<0?mm[mi++]:txt[ti++];
        std::copy_n(row,1024,q.prefix[i].x.begin());
    }
    auto codec=w.flat("talker.model.codec_embedding.weight",3072*1024);
    constexpr int special[]={2155,2156,2157,2301,2148,2149}; // no-think, think markers, Chelsie, pad, BOS
    auto bos=txt[txt.rows-3],eos=txt[txt.rows-2],pad=txt[txt.rows-1];
    for (int i=0;i<6;++i) {
        auto &row=q.prefix[n+i].x;
        const float *source=i<4?pad:i==4?bos:txt[nt];
        for (int j=0;j<1024;++j) row[j]=source[j]+codec[special[i]*1024+j];
        pos.push_back({end+i,end+i,end+i});
    }
    q.positions=std::move(pos);
    for (size_t i=0;i<q.prefix.size();++i) q.prefix[i].cs=mrope(q.positions[i]);
    std::copy_n(pad,1024,q.pad.begin());
    for (int i=nt+1;i<txt.rows-3;++i) std::copy_n(txt[i],1024,q.trailing.emplace_back().begin());
    std::copy_n(eos,1024,q.trailing.emplace_back().begin());
    return q;
}
inline Hidden project_token(const Weights &w,const Embeddings &e,int token) {
    Matrix x(1,2048);
    e.lookup(token,x[0]);
    auto t=project(x,w,"text");
    Hidden row;
    std::copy_n(t[0],1024,row.begin());
    return row;
}
