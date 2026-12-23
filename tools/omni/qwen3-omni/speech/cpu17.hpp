#pragma once
// Offline FP32 implementation of the packed M14/M15 inputs. No recorded states
// enter the execution path. Device measurements never link this implementation.
namespace host17 {
using V=std::vector<float>;
using Words=const uint16_t *;
inline V dense(const V &x,Words w,int out,int parts=1) {
    int n=int(x.size())/parts;
    V y(out);
    // Some matrices are stored as four contiguous input-channel strips.
    #pragma omp parallel for if(n*out>=524288) schedule(static)
    for (int i=0;i<out;++i) {
        float total=0;
        for (int p=0;p<parts;++p) {
            const uint16_t *a=w+size_t(p*out+i)*n;
            const float *b=x.data()+p*n;
            float s=0;
            #pragma omp simd reduction(+:s)
            for (int j=0;j<n;++j) s+=expand_bf16(a[j])*b[j];
            total+=s;
        }
        y[i]=total;
    }
    return y;
}
inline V rms(V x,const float *w,int width=1024) {
    for (int i=0;i<int(x.size());i+=width) {
        double norm=0;
        for (int j=0;j<width;++j) norm+=double(x[i+j])*x[i+j];
        float scale=1/std::sqrt(float(norm/width)+1e-6f);
        for (int j=0;j<width;++j) x[i+j]*=w[j]*scale;
    }
    return x;
}
inline void add(V &x,const V &y,float scale=1) {
    for (size_t j=0;j<x.size();++j) x[j]+=scale*y[j];
}
inline void rotate(V &x,const float *cs) {
    for (int i=0;i<int(x.size());i+=128) for (int j=0;j<64;++j) {
        float a=x[i+j],b=x[i+j+64];
        x[i+j]=a*cs[j]-b*cs[j+64];
        x[i+j+64]=b*cs[j]+a*cs[j+64];
    }
}
struct Layer {
    const float *n1,*n2,*qn,*kn;
    Words qw,kw,vw,ow;
    V keys,values;
    void attention(V &x,int pos,int groups,const float *cs) {
        if (!pos) { keys.clear(); values.clear(); }
        require(int(keys.size())==pos*groups*128,"host attention position");
        auto h=rms(x,n1);
        auto q=rms(dense(h,qw,2048),qn,128);
        auto k=rms(dense(h,kw,groups*128),kn,128);
        auto v=dense(h,vw,groups*128);
        rotate(q,cs);
        rotate(k,cs);
        keys.insert(keys.end(),k.begin(),k.end());
        values.insert(values.end(),v.begin(),v.end());
        V y(2048);
        #pragma omp parallel for if(pos>=96)
        for (int a=0;a<16;++a) {
            int g=a*groups/16;
            V score(pos+1);
            float high=-std::numeric_limits<float>::infinity();
            for (int t=0;t<=pos;++t) {
                auto *z=keys.data()+(t*groups+g)*128;
                float dot=0;
                #pragma omp simd reduction(+:dot)
                for (int j=0;j<128;++j) dot+=q[a*128+j]*z[j];
                score[t]=dot*float(1/std::sqrt(128.));
                high=std::max(high,score[t]);
            }
            float sum=0;
            for (auto &f:score) { f=std::exp(f-high); sum+=f; }
            for (int t=0;t<=pos;++t) {
                auto *z=values.data()+(t*groups+g)*128;
                float f=score[t]/sum;
                for (int j=0;j<128;++j) y[a*128+j]+=f*z[j];
            }
        }
        add(x,dense(y,ow,1024,4));
    }
};
struct MoE:Layer {
    std::vector<uint16_t> data;
    Words router,sg,su,sd,gu,down;
    const float *shared_score;
    void load(const std::string &file) {
        data=read_exact<uint16_t>(file,316421120/2);
        size_t offset=0;
        auto get=[&](size_t size) { auto ptr=data.data()+offset; offset+=size; return ptr; };
        n1=reinterpret_cast<const float *>(get(2048));
        n2=reinterpret_cast<const float *>(get(2048));
        qn=reinterpret_cast<const float *>(get(256));
        kn=reinterpret_cast<const float *>(get(256));
        qw=get(2048*1024); kw=get(256*1024); vw=get(256*1024); ow=get(2048*1024);
        router=get(128*1024);
        shared_score=reinterpret_cast<const float *>(get(2048));
        sg=get(768*1024); su=get(768*1024); sd=get(768*1024);
        gu=get(128*768*1024); down=get(128*384*1024);
        require(offset==data.size(),"invalid M14 weight bank");
    }
    void forward(V &x,int pos,const float *cs) {
        attention(x,pos,2,cs);
        V z=rms(x,n2);
        auto logits=dense(z,router,128);
        int ids[128];
        std::iota(ids,ids+128,0);
        std::partial_sort(ids,ids+6,ids+128,[&](int a,int b){return logits[a]>logits[b];});
        float high=logits[ids[0]],sum=0;
        for (int i=0;i<6;++i) sum+=std::exp(logits[ids[i]]-high);
        std::sort(ids,ids+6);
        V mixed(1024);
        for (int i=0;i<6;++i) {
            auto h=dense(z,gu+ids[i]*768*1024,768);
            for (int j=0;j<384;++j) h[j]=silu(h[j])*h[384+j];
            h.resize(384);
            add(mixed,dense(h,down+ids[i]*384*1024,1024,4),std::exp(logits[ids[i]]-high)/sum);
        }
        auto g=dense(z,sg,768),u=dense(z,su,768);
        for (int j=0;j<768;++j) g[j]=silu(g[j])*u[j];
        float coeff=std::inner_product(z.begin(),z.end(),shared_score,0.f);
        add(mixed,dense(g,sd,1024,4),1/(1+std::exp(-coeff)));
        add(x,mixed);
    }
};
struct HostTalker {
    std::array<MoE,layers> blocks;
    std::vector<uint16_t> head;
    void open(const json &layout) {
        require(layout.at("version")==1,"M14 layout");
        for (int i=0;i<layers;++i) blocks[i].load("m14/weights/"+std::to_string(100+i).substr(1)+".bin");
        head=read_exact<uint16_t>("m14/weights/head.bin",2048+3072*1024);
    }
    void reset() {}
    void run(int pos,const Feed &feed,const Cursor &,Frame &out,bool need_head) {
        V x(feed.x.begin(),feed.x.end());
        for (auto &layer:blocks) layer.forward(x,pos,feed.cs.data());
        if (need_head) {
            auto h=rms(x,reinterpret_cast<const float *>(head.data()));
            std::copy(h.begin(),h.end(),out.hidden.begin());
            auto logits=dense(h,head.data()+2048,3072);
            std::copy(logits.begin(),logits.end(),out.scores.begin());
        }
    }
};
struct HostPredictor {
    struct MLP:Layer { Words gate,up,down; };
    std::array<MLP,5> blocks;
    const float *cs,*norm;
    Words heads;
    void open(cp::Assets &a) {
        cs=a.floats("cs",16*128); norm=a.floats("final_norm",1024);
        heads=reinterpret_cast<Words>(a.part("heads",15*2048*1024,2));
        for (int i=0;i<5;++i) {
            auto &b=blocks[i];
            auto ptr=[&](const char *key,int n){return reinterpret_cast<Words>(a.part(key,5*n,2))+i*n;};
            b.n1=a.floats("norm1",5*1024)+i*1024; b.n2=a.floats("norm2",5*1024)+i*1024;
            b.qn=a.floats("q_norm",5*128)+i*128; b.kn=a.floats("k_norm",5*128)+i*128;
            b.qw=ptr("wq",2048*1024); b.kw=ptr("wk",1024*1024); b.vw=ptr("wv",1024*1024); b.ow=ptr("wo",2048*1024);
            b.gate=ptr("gate",3072*1024); b.up=ptr("up",3072*1024); b.down=ptr("down",3072*1024);
        }
    }
    void run(int pos,const Hidden &seed,cp::State &,cp::State &,cp::Scores &scores,double &elapsed) {
        auto start=Clock::now();
        V x(seed.begin(),seed.end());
        for (auto &b:blocks) {
            b.attention(x,pos,8,cs+pos*128);
            auto h=rms(x,b.n2);
            auto g=dense(h,b.gate,3072),u=dense(h,b.up,3072);
            for (int j=0;j<3072;++j) g[j]=silu(g[j])*u[j];
            add(x,dense(g,b.down,1024,4));
        }
        if (pos) {
            auto y=dense(rms(x,norm),heads+(pos-1)*2048*1024,2048);
            std::copy(y.begin(),y.end(),scores.begin());
        }
        elapsed=ms(start);
    }
};
} // namespace host17
