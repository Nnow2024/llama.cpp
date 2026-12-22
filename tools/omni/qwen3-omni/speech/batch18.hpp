#pragma once
#include "plan18.hpp"

namespace batch18 {
enum Stage { QKV, POST, EXPERT, COMBINE, ATTN, STAGES=ATTN+4 };
inline std::string stage_name(int index) {
    static const std::array<std::string,4> fixed={"qkv","post","expert","combine"};
    if (index<ATTN) return fixed.at(index);
    return "attention"+std::to_string(widths.at(index-ATTN));
}
} // namespace batch18

// The base holds the M14 decode graphs, 20 resident weight banks and the single-row head.
// Only the base allocation list owns CMM. All subspans below are non-owning views.
struct BatchTalker : TalkerDevice {
    static_assert(cap==batch18::cap && layers==20);
    std::array<Graph,batch18::STAGES> stage;
    std::array<Buffer,4> kv{};
    std::array<Buffer,cap/batch18::tile> masks{};
    Buffer x{},cs{},query{},attention{},norm{},base{},ids{},prob{},logits{},tok{},loc{},pool{};
    struct Timings {
        std::array<int,batch18::STAGES> count{};
        std::array<double,batch18::STAGES> time{};
        double route_ms=0, kv_ms=0, upload_ms=0, head_ms=0;
    } times;
    uint64_t scratch_bytes=0;

    ~BatchTalker() {
        for (auto &g:stage) if (g.handle) AX_ENGINE_DestroyHandle(g.handle);
    }

    static Buffer view(Buffer b,size_t offset,size_t bytes) {
        if (!b.pVirAddr || offset%128 || !bytes || offset>b.nSize || bytes>b.nSize-offset ||
            b.phyAddr>std::numeric_limits<AX_U64>::max()-offset)
            throw std::runtime_error("invalid M18 CMM subspan");
        b.phyAddr+=offset;
        b.pVirAddr=static_cast<uint8_t *>(b.pVirAddr)+offset;
        b.nSize=AX_U32(bytes);
        return b;
    }

    void allocate_scratch() {
        using namespace batch18;
        auto alloc=[&](int rows,int columns) {
            AX_U32 size=AX_U32(rows*columns*sizeof(float));
            scratch_bytes+=size;
            return allocate(size,false);
        };
        x=alloc(cap,1024);
        cs=alloc(cap,128);
        query=alloc(tile,2048);
        attention=alloc(tile,2048);
        for (auto &b:kv) b=alloc(cap,128);
        for (int lo=0;lo<cap;lo+=tile) masks[lo/tile]=alloc(tile,widths[width_index(lo)]);
        norm=alloc(cap,1024);
        base=alloc(cap,1024);
        static_assert(sizeof(int32_t)==sizeof(float));
        ids=alloc(cap,top);
        prob=alloc(cap,top);
        logits=alloc(tile,128);
        tok=alloc(max_slots,group);
        loc=alloc(top,cap);
        pool=alloc(max_slots*group,1024);
    }

    void open(const json &layout) {
        using namespace batch18;
        TalkerDevice::open(layout);
        auto spec=json::parse(std::ifstream("batch/layout.json"));
        require(spec.at("version")==1 && spec.at("tile")==tile && spec.at("group")==group &&
                spec.at("slots")==max_slots && spec.at("cap")==cap && spec.at("top")==top &&
                spec.at("widths")==json(widths) && spec.at("graphs").size()==STAGES,"wrong M18 geometry");
        constexpr unsigned ni[]={8,9,10,4,6,6,6,6},no[]={5,5,1,1,1,1,1,1};
        for (int i=0;i<STAGES;++i) load(stage[i],spec,stage_name(i),ni[i],no[i],"batch");
        allocate_scratch();
        std::cerr<<"M18 batched Talker ready, additional CMM bytes "<<scratch_bytes<<'\n';
    }

    template<size_t I,size_t O>
    void launch(int id,std::array<Buffer,I> in,std::array<Buffer,O> out) {
        auto &g=stage.at(id);
        if (g.info->nInputSize!=I || g.info->nOutputSize!=O)
            throw std::runtime_error("M18 argument count "+batch18::stage_name(id));
        for (size_t j=0;j<I;++j) if (in[j].nSize!=g.info->pInputs[j].nSize)
            throw std::runtime_error("M18 input bytes "+batch18::stage_name(id)+" #"+std::to_string(j));
        for (size_t j=0;j<O;++j) if (out[j].nSize!=g.info->pOutputs[j].nSize)
            throw std::runtime_error("M18 output bytes "+batch18::stage_name(id)+" #"+std::to_string(j));
        AX_ENGINE_IO_T io{};
        io.nBatchSize=1;
        io.nInputSize=I; io.pInputs=in.data();
        io.nOutputSize=O; io.pOutputs=out.data();
        auto begin=Clock::now();
        int rc=AX_ENGINE_RunSync(g.handle,&io);
        if (rc) check(rc,"M18 "+batch18::stage_name(id));
        times.time[id]+=ms(begin);
        ++times.count[id];
    }

    void upload(const std::vector<Feed> &prefix) {
        using namespace batch18;
        const int n=int(prefix.size());
        auto *hidden=static_cast<float *>(x.pVirAddr),*rotation=static_cast<float *>(cs.pVirAddr);
        for (int t=0;t<n;++t) {
            std::memcpy(hidden+t*1024,prefix[t].x.data(),sizeof(prefix[t].x));
            std::memcpy(rotation+t*128,prefix[t].cs.data(),sizeof(prefix[t].cs));
        }
        std::fill(rotation+n*128,rotation+padded(n)*128,0.f);
        for (auto &b:kv) std::memset(b.pVirAddr,0,b.nSize);
        for (int lo=0;lo<n;lo+=tile) {
            auto m=causal(lo,n);
            std::memcpy(masks[lo/tile].pVirAddr,m.data(),m.size()*sizeof(float));
        }
    }

    void dense_tile(const std::vector<Buffer> &w,int lo) {
        using namespace batch18;
        const int index=width_index(lo);
        const int bytes=widths[index]*128*sizeof(float);
        auto keys=[&](int b){return view(kv[b],lo*512,tile*512);};
        auto hidden=view(x,lo*4096,tile*4096);
        launch(QKV,std::array{hidden,view(cs,lo*512,tile*512),w[5],w[7],w[8],w[9],w[10],w[11]},
               std::array{query,keys(0),keys(1),keys(2),keys(3)});
        launch(ATTN+index,std::array{query,view(kv[0],0,bytes),view(kv[1],0,bytes),
               view(kv[2],0,bytes),view(kv[3],0,bytes),masks[lo/tile]},std::array{attention});
        launch(POST,std::array{hidden,attention,w[6],w[12],w[13],w[14],w[15],w[16],w[17]},
               std::array{view(norm,lo*4096,tile*4096),view(base,lo*4096,tile*4096),
               view(ids,lo*top*4,tile*top*4),view(prob,lo*top*4,tile*top*4),logits});
    }

    void mixture(const std::vector<Buffer> &w,int n) {
        using namespace batch18;
        auto start=Clock::now();
        // Copy router IDs only. Hidden activations and probabilities stay in CMM.
        std::vector<int32_t> routes(n*top);
        std::memcpy(routes.data(),ids.pVirAddr,routes.size()*sizeof(int32_t));
        Schedule s(n,routes.data());
        std::memcpy(tok.pVirAddr,s.tok.data(),s.tok.size()*sizeof(int32_t));
        std::memcpy(loc.pVirAddr,s.loc.data(),s.loc.size()*sizeof(int32_t));
        asm volatile("dsb sy" ::: "memory");
        times.route_ms+=ms(start);
        for (int slot=0;slot<s.slots;slot+=4) {
            auto bank=[&](int weight,int core) {
                const size_t size=w[weight].nSize/experts;
                return view(w[weight],s.expert[slot+core]*size,size);
            };
            launch(EXPERT,std::array{norm,view(tok,slot*group*4,4*group*4),
                   bank(18,0),bank(18,1),bank(18,2),bank(18,3),
                   bank(19,0),bank(19,1),bank(19,2),bank(19,3)},
                   std::array{view(pool,slot*group*4096,4*group*4096)});
        }
        for (int lo=0;lo<n;lo+=tile)
            launch(COMBINE,std::array{view(base,lo*4096,tile*4096),view(loc,lo*top*4,tile*top*4),
                   view(prob,lo*top*4,tile*top*4),pool},std::array{view(x,lo*4096,tile*4096)});
    }

    void run_prefix(const std::vector<Feed> &prefix,Cursor &cursor,Frame &output,
                    const std::function<void()> &tick,double &interleaved) {
        using namespace batch18;
        require(cursor.next==0 && !prefix.empty() && prefix.size()<cap,"M18 requires empty KV and a free position");
        const int n=int(prefix.size());
        int ticks=0;
        times={};
        auto begin=Clock::now();
        upload(prefix);
        times.upload_ms=ms(begin);
        for (int i=0;i<layers;++i) {
            auto &w=calls[i].inputs;
            auto *hidden=static_cast<float *>(x.pVirAddr);
            std::fill(hidden+n*1024,hidden+padded(n)*1024,0.f);
            asm volatile("dsb sy" ::: "memory");
            for (int lo=0;lo<n;lo+=tile) {
                dense_tile(w,lo);
                if (tick) {
                    const int target=tick_target(i,lo,n);
                    if (target>ticks) {
                        auto t=Clock::now();
                        while (ticks<target) { tick(); ++ticks; }
                        interleaved+=ms(t);
                    }
                }
            }
            asm volatile("dsb sy" ::: "memory");
            auto start=Clock::now();
            // Decoder banks have 2047 past positions per KV group. Discard all padded rows.
            for (int b=0;b<4;++b) {
                auto *dst=static_cast<float *>(w[1+b/2].pVirAddr)+(b%2)*(cap-1)*128;
                std::memcpy(dst,kv[b].pVirAddr,n*128*sizeof(float));
            }
            times.kv_ms+=ms(start);
            mixture(w,n);
        }
        for (int i=0;i<n;++i) cursor.advance(i);
        // M14 only unmasks pos-1 on a nonzero step. Seed the complete mask before that first step.
        std::memcpy(calls[0].inputs[4].pVirAddr,cursor.mask.data(),sizeof(cursor.mask));
        auto &last=calls.back();
        std::memcpy(last.inputs[0].pVirAddr,static_cast<float *>(x.pVirAddr)+(n-1)*1024,sizeof(Hidden));
        asm volatile("dsb sy" ::: "memory");
        begin=Clock::now();
        check(AX_ENGINE_RunSync(head.handle,&last.io),"M18 final head");
        times.head_ms=ms(begin);
        asm volatile("dsb sy" ::: "memory");
        std::memcpy(output.hidden.data(),last.outputs[0].pVirAddr,sizeof(output.hidden));
        std::memcpy(output.scores.data(),last.outputs[1].pVirAddr,sizeof(output.scores));
    }

    json report() const {
        using namespace batch18;
        json stages;
        int total=1;
        for (int i=0;i<STAGES;++i) {
            stages[stage_name(i)]={{"calls",times.count[i]},{"ms",times.time[i]}};
            total+=times.count[i];
        }
        stages["head"]={{"calls",1},{"ms",times.head_ms}};
        return {{"version",1},{"graph_calls",total},{"stages",stages},{"kv_copy_ms",times.kv_ms},
                {"schedule_ms",times.route_ms},{"upload_ms",times.upload_ms},{"scratch_bytes",scratch_bytes}};
    }
};
