#pragma once
#include "resources19.hpp"

// Only the standalone fixed-code probe owns the SDK. In omni-live the Thinker owns it.
struct WaveSession {
    WaveSession() {
        WaveResources::check(AX_SYS_Init(),"wave SYS_Init");
        AX_ENGINE_NPU_ATTR_T attr{};
        attr.eHardMode=AX_ENGINE_VIRTUAL_NPU_DISABLE;
        int rc=AX_ENGINE_Init(&attr);
        if (rc) AX_SYS_Deinit();
        WaveResources::check(rc,"wave ENGINE_Init");
    }
    ~WaveSession() { AX_ENGINE_Deinit(); AX_SYS_Deinit(); }
};

struct WaveBackend : private WaveResources {
    static constexpr int history=54;
    struct Binding {
        std::string graph;
        int m,k,n,dilation;
        std::vector<Buffer> args;
        Buffer output;
    };
    std::map<std::string,Binding> calls;
    uint64_t bytes=0;
    struct Timing { int count=0; double elapsed=0; };
    std::map<std::string,Timing> times;
    double upload=0,download=0;

    static void flush(Buffer b) { check(AX_SYS_MflushCache(b.phyAddr,b.pVirAddr,b.nSize),"wave flush"); }
    Buffer matrix(const Tensor &t,int n,int k) {
        require(t.rows==n && t.cols==k && t.blocked && n%16==0,"wave matrix");
        Buffer b=allocate(2*n*k,true);
        auto *out=static_cast<uint16_t *>(b.pVirAddr);
        // speech.bf16 is blocked by 16 outputs. Reverse the original expansion exactly.
        for (int i=0;i<n;i+=16) for (int j=0;j<k;++j) for (int lane=0;lane<16;++lane) {
            uint32_t word;
            std::memcpy(&word,&t.v[(i/16*k+j)*16+lane],4);
            out[(i+lane)*k+j]=uint16_t(word>>16);
        }
        flush(b);
        return b;
    }
    Buffer vector_param(const Weights &w,const std::string &name,int k,int transform) {
        const float *v=w.flat(name,k);
        Buffer b=allocate(4*k,true);
        auto *dst=static_cast<float *>(b.pVirAddr);
        for (int i=0;i<k;++i) dst[i]=transform==1?std::exp(v[i]):transform==2?1/(std::exp(v[i])+1e-9f):v[i];
        flush(b);
        return b;
    }
    void bind(const std::string &key,Binding call) {
        auto *meta=graphs.at(call.graph).info;
        require(meta->nInputSize==call.args.size() && call.output.nSize==meta->pOutputs[0].nSize,"wave binding "+key);
        for (size_t i=0;i<call.args.size();++i)
            require(meta->pInputs[i].nSize==call.args[i].nSize,"wave tensor "+key+" #"+std::to_string(i));
        require(calls.emplace(key,std::move(call)).second,"duplicate wave binding");
    }
    explicit WaveBackend(const Weights &w) {
        auto spec=json::parse(std::ifstream("wave/layout.json"));
        require(spec.at("version")==1 && spec.at("history")==history && spec.at("cores")==4 &&
                spec.at("graphs").size()==15,"wrong wave layout");
        allocations.reserve(240);
        for (const auto &it:spec.at("graphs").items()) {
            std::string id=it.key();
            const bool fused=id.compare(0,3,"res")==0;
            auto &g=graphs[id];
            load(g,spec,id,fused?10:2,1);
            const auto &src=g.info->pInputs[0],&dst=g.info->pOutputs[0];
            require(src.nShapeSize==2 && dst.nShapeSize==2,"wave rank");
            int m=dst.pShape[0],n=dst.pShape[1],k=src.pShape[1];
            require(m>0 && m%4==0 && m<=2560 && k>0 && k<=7168 && n>0 && n<=6144 &&
                    src.pShape[0]==m+(fused?history:0) && src.nSize==4u*src.pShape[0]*k && dst.nSize==4u*m*n,"wave shape");
            // Invocations are strictly serial. Each shape shares one input/output pair.
            Buffer x=allocate(src.nSize,true),y=allocate(dst.nSize,true);
            flush(y);
            if (!fused) {
                for (auto &p:w.tensors) {
                    const auto &name=p.first;
                    const Tensor &t=p.second;
                    if (name.compare(0,4,"wav.") || !t.blocked || t.rows!=n || t.cols!=k ||
                        name.find(".conv1.conv.")!=std::string::npos || name.find(".conv2.conv.")!=std::string::npos) continue;
                    bind(name.substr(0,name.size()-7),{id,m,k,n,0,{x,matrix(t,n,k)},y});
                }
                continue;
            }
            require(k==n && id.size()==4 && id[3]>='1' && id[3]<='4',"wave residual stage");
            int unit=2;
            for (int d:{1,3,9}) {
                auto key="wav.decoder."+id.substr(3)+".block."+std::to_string(unit++)+".";
                Buffer idx=allocate(7*m,true);
                auto *indices=static_cast<int32_t *>(idx.pVirAddr);
                for (int i=0;i<m/4;++i) for (int j=0;j<7;++j) indices[7*i+j]=i+history-(6-j)*d;
                flush(idx);
                Binding call{id,m,k,n,d,{x,idx},y};
                for (int layer:{1,2}) {
                    auto act=key+"act"+std::to_string(layer),conv=key+"conv"+std::to_string(layer)+".conv";
                    call.args.push_back(vector_param(w,act+".alpha",k,1));
                    call.args.push_back(vector_param(w,act+".beta",k,2));
                    call.args.push_back(matrix(w.at(conv+".weight"),n,(layer==1?7:1)*k));
                    call.args.push_back(vector_param(w,conv+".bias",k,0));
                }
                bind(key,std::move(call));
            }
        }
        require(calls.size()==79,"incomplete waveform bindings");
        for (const Buffer &b:allocations) bytes+=b.nSize;
        std::cerr<<"M19 waveform ready, explicit CMM bytes "<<bytes<<'\n';
    }
    void reset_stats() { times.clear(); upload=download=0; }
    void execute(Binding &b,const float *input,int rows,float *out) {
        auto &g=graphs.at(b.graph);
        auto &stat=times[b.graph];
        AX_ENGINE_IO_T io{};
        io.nBatchSize=1;
        io.nInputSize=b.args.size(); io.pInputs=b.args.data();
        io.nOutputSize=1; io.pOutputs=&b.output;
        const int halo=b.dilation?history:0;
        for (int start=0;start<rows;start+=b.m) {
            int valid=std::min(b.m,rows-start);
            auto t=Clock::now();
            Buffer x=b.args[0];
            auto *v=static_cast<float *>(x.pVirAddr);
            std::memcpy(v,input+start*b.k,4*(valid+halo)*b.k);
            if (valid<b.m) std::memset(v+(valid+halo)*b.k,0,4*(b.m-valid)*b.k);
            flush(x);
            upload+=ms(t);
            t=Clock::now();
            int rc=AX_ENGINE_RunSync(g.handle,&io);
            stat.elapsed+=ms(t);
            if (rc) check(rc,"wave "+b.graph);
            ++stat.count;
            t=Clock::now();
            check(AX_SYS_MinvalidateCache(b.output.phyAddr,b.output.pVirAddr,b.output.nSize),"wave invalidate");
            std::memcpy(out+start*b.n,b.output.pVirAddr,4*valid*b.n);
            download+=ms(t);
        }
    }
    Matrix run(const Matrix &x,const Tensor &w,const std::string &key) {
        auto &b=calls.at(key);
        require(!b.dilation && x.rows>0 && x.cols==b.k && w.rows==b.n && w.cols==b.k,"wave dense "+key);
        Matrix y(x.rows,b.n);
        execute(b,x.v.data(),x.rows,y.v.data());
        return y;
    }
    void residual(Matrix &x,const std::string &key,int d,std::vector<float> &tail) {
        auto &b=calls.at(key);
        require(d==b.dilation && x.rows>0 && x.cols==b.k,"wave residual "+key);
        if (tail.empty()) tail.resize(history*x.cols);
        require(int(tail.size())==history*x.cols,"wave history");
        // Keep raw pre-Snake rows for all three dilations. Padded rows never enter history.
        tail.insert(tail.end(),x.v.begin(),x.v.end());
        execute(b,tail.data(),x.rows,x.v.data());
        tail.erase(tail.begin(),tail.end()-history*x.cols);
    }
    void report(json &stats) const {
        int count=0;
        double total=0;
        json stages;
        for (auto &it:times) {
            count+=it.second.count;
            total+=it.second.elapsed;
            stages[it.first]={{"calls",it.second.count},{"ms",it.second.elapsed}};
        }
        require(stages.size()==15,"missing waveform stage");
        stats.update({{"graph_calls",count},{"graph_ms",total},{"upload_ms",upload},{"download_ms",download},
                      {"stages",stages},{"cmm_bytes",bytes}});
    }
};
