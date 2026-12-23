#pragma once
#include "wave19.hpp"

inline int sample_count(int frames) {
    if (!frames) return 0;
    int n=frames*4;
    for (int stride:{8,5,4,3}) n=(n-1)*stride;
    return n;
}

// State is request-local. Only the 71 previous keys/values used by the 72-position
// sliding window and the exact input history needed by each convolution survive a push.
class Codec {
    const Weights &w;
    WaveBackend &backend;
    Clock::time_point stamp;
    void mark(const std::string &key) {
        const auto t=Clock::now();
        stats[key+"_ms"]=std::chrono::duration<double,std::milli>(t-stamp).count();
        stamp=t;
    }
    Matrix linear(const Matrix &input,const Weights &weights,const std::string &key,bool bias=true) {
        auto y=backend.run(input,weights.at(key+".weight"),key);
        if (bias) {
            auto b=weights.flat(key+".bias",y.cols);
            for (int t=0;t<y.rows;++t) for (int j=0;j<y.cols;++j) y[t][j]+=b[j];
        }
        return y;
    }
    struct Cache { std::vector<float> keys, values; };
    std::array<Cache,8> cache;
    std::map<std::string,std::vector<float>> tails;
    int frames=0;

    Matrix norm(const Matrix &x,const std::string &key,bool center=false) const {
        auto scale=w.flat(key+".weight",x.cols);
        auto bias=center?w.flat(key+".bias",x.cols):nullptr;
        Matrix out(x.rows,x.cols);
        for (int i=0;i<x.rows;++i) {
            const auto *row=x[i];
            float mean=center?float(std::accumulate(row,row+x.cols,0.)/x.cols):0;
            double v=0;
            for (int j=0;j<x.cols;++j) v+=double(row[j]-mean)*(row[j]-mean);
            const float f=1/std::sqrt(float(v/x.cols)+(center?1e-6f:1e-5f));
            for (int j=0;j<x.cols;++j) out[i][j]=((row[j]-mean)*f)*scale[j]+(center?bias[j]:0);
        }
        return out;
    }
    void residual(Matrix &x, const Matrix &y,const std::string &key) const {
        require(y.rows==x.rows && y.cols==x.cols,"codec residual");
        const auto *weight=w.flat(key,x.cols);
        for (int i=0;i<x.rows;++i) for (int j=0;j<x.cols;++j) x[i][j]+=weight[j]*y[i][j];
    }
    Matrix attention(const Matrix &x,int layer,const std::string &key) {
        auto q=linear(x,w,key+".q_proj",false);
        auto k=linear(x,w,key+".k_proj",false);
        auto v=linear(x,w,key+".v_proj",false);
        require(q.cols==1024 && k.cols==1024 && v.cols==1024,"codec attention shape");
        for (int i=0;i<x.rows;++i) for (int j=0;j<32;++j) {
            float angle=(frames+i)/std::pow(10000.f,j/32.f);
            float c=std::cos(angle),s=std::sin(angle);
            for (float *p:{q[i],k[i]}) for (int h=0;h<1024;h+=64) {
                float a=p[h+j],b=p[h+j+32];
                p[h+j]=a*c-b*s;
                p[h+j+32]=a*s+b*c;
            }
        }
        auto &kv=cache[layer];
        int before=int(kv.keys.size()/1024);
        kv.keys.insert(kv.keys.end(),k.v.begin(),k.v.end());
        kv.values.insert(kv.values.end(),v.v.begin(),v.v.end());
        Matrix y(x.rows,1024);
        #pragma omp parallel for collapse(2) if(x.rows>1)
        for (int i=0;i<x.rows;++i) for (int h=0;h<16;++h) {
            const int end=before+i+1,start=std::max(0,end-72);
            float score[72];
            float high=-std::numeric_limits<float>::infinity();
            for (int j=start;j<end;++j) {
                const auto *keys=kv.keys.data()+j*1024+h*64;
                float dot=0;
                for (int d=0;d<64;++d) dot+=q[i][h*64+d]*keys[d];
                score[j-start]=.125f*dot;
                high=std::max(high,score[j-start]);
            }
            float sum=0;
            for (int j=0;j<end-start;++j) { score[j]=std::exp(score[j]-high); sum+=score[j]; }
            for (int j=start;j<end;++j) {
                const auto *values=kv.values.data()+j*1024+h*64;
                const float f=score[j-start]/sum;
                for (int d=0;d<64;++d) y[i][h*64+d]+=f*values[d];
            }
        }
        if (before+x.rows>71) {
            kv.keys.erase(kv.keys.begin(),kv.keys.end()-71*1024);
            kv.values.erase(kv.values.begin(),kv.values.end()-71*1024);
        }
        return linear(y,w,key+".o_proj",false);
    }
    void transform(Matrix &x,int i) {
        const auto base="wav.blk."+std::to_string(i)+".";
        auto h=attention(norm(x,base+"input_layernorm"),i,base+"self_attn");
        residual(x,h,base+"self_attn_layer_scale.scale");
        h=norm(x,base+"post_attention_layernorm");
        auto gate=linear(h,w,base+"mlp.gate_proj",false);
        auto up=linear(h,w,base+"mlp.up_proj",false);
        for (size_t j=0;j<gate.v.size();++j) gate.v[j]=silu(gate.v[j])*up.v[j];
        h=linear(gate,w,base+"mlp.down_proj",false);
        residual(x,h,base+"mlp_layer_scale.scale");
    }

    // Causal padding applies only at the utterance start. The persistent tail is
    // measured in input time steps, before decimation by the dilation factor.
    Matrix causal(const Matrix &x,const std::string &name,int dilation=1,bool depthwise=false) {
        auto key=name+".conv";
        int past=6*dilation;
        auto &tail=tails[key];
        if (tail.empty()) tail.resize(past*x.cols);
        tail.insert(tail.end(),x.v.begin(),x.v.end());
        int channels=x.cols;
        if (depthwise) {
            const auto *weight=w.flat(key+".weight",7*channels);
            const auto *b=w.flat(key+".bias",channels);
            Matrix y(x.rows,channels);
            for (int i=0;i<x.rows;++i) {
                std::copy_n(b,channels,y[i]);
                for (int j=0;j<7;++j) for (int c=0;c<channels;++c)
                    y[i][c]+=weight[j*channels+c]*tail[(i+j*dilation)*channels+c];
            }
            tail.erase(tail.begin(),tail.end()-past*channels);
            return y;
        }
        const auto &weight=w.at(key+".weight");
        require(weight.cols==7*channels,"causal convolution channels");
        Matrix y(x.rows,weight.rows);
        const auto *bias=w.flat(key+".bias",weight.rows);
        // Limit temporary im2col storage for the last, high-rate DAC stages.
        for (int start=0;start<x.rows;start+=768) {
            const int count=std::min(768,x.rows-start);
            if (weight.rows==1) {
                #pragma omp parallel for if(count>256)
                for (int i=0;i<count;++i) {
                    const auto *src=tail.data()+(start+i)*channels;
                    float value=bias[0];
                    for (int k=0;k<7*channels;++k) value+=src[k]*weight.v[k];
                    y[start+i][0]=value;
                }
                continue;
            }
            Matrix patch(count,7*channels);
            #pragma omp parallel for if(count>64)
            for (int i=0;i<count;++i) for (int j=0;j<7;++j)
                std::copy_n(tail.data()+(start+i+j*dilation)*channels,channels,patch[i]+j*channels);
            auto out=backend.run(patch,weight,key);
            for (int i=0;i<count;++i) for (int c=0;c<weight.rows;++c) y[start+i][c]=out[i][c]+bias[c];
        }
        tail.erase(tail.begin(),tail.end()-past*channels);
        return y;
    }
    Matrix transpose(const Matrix &x,const std::string &name,int stride,bool overlap) {
        const auto key=name+".conv";
        Matrix packed;
        if (overlap) {
            auto &last=tails[key];
            // The cropped first chunk emits (N-1) strides. Each subsequent chunk
            // starts with the pair (last previous input, first new input).
            const int offset=last.empty()?1:0;
            packed=Matrix(x.rows-offset,2*x.cols);
            for (int i=offset;i<x.rows;++i) {
                std::copy_n(i?x[i-1]:last.data(),x.cols,packed[i-offset]);
                std::copy_n(x[i],x.cols,packed[i-offset]+x.cols);
            }
            last.assign(x[x.rows-1],x[x.rows-1]+x.cols);
        }
        auto y=linear(overlap?packed:x,w,key,false);
        require(y.cols%stride==0,"transpose stride");
        y.rows*=stride;
        y.cols/=stride;
        auto bias=w.flat(key+".bias",y.cols);
        for (int i=0;i<y.rows;++i) for (int j=0;j<y.cols;++j) y[i][j]+=bias[j];
        return y;
    }
    Matrix snake(const Matrix &x,const std::string &key) const {
        auto a=w.flat(key+".alpha",x.cols), b=w.flat(key+".beta",x.cols);
        std::vector<float> alpha(x.cols),inv(x.cols);
        for (int j=0;j<x.cols;++j) { alpha[j]=std::exp(a[j]); inv[j]=1/(std::exp(b[j])+1e-9f); }
        Matrix y(x.rows,x.cols);
        #pragma omp parallel for if(x.rows>24)
        for (int i=0;i<x.rows;++i) for (int j=0;j<x.cols;++j) {
            float f=std::sin(x[i][j]*alpha[j]);
            y[i][j]=x[i][j]+f*f*inv[j];
        }
        return y;
    }
public:
    json stats;
    Codec(const Weights &params,WaveBackend &device):w(params),backend(device) {}
    std::vector<float> push(const Codes *codes,int n) {
        require(n>=1 && n<=32 && frames+n<=600,"invalid frame block");
        require(n<=8,"wave packet capacity");
        stats=json::object();
        backend.reset_stats();
        stamp=Clock::now();
        Matrix x(n,1024);
        const float *table=w.flat("wav.code_embedding.weight",32768*1024);
        for (int i=0;i<n;++i) for (int b=0;b<16;++b) {
            int id=codes[i][b];
            require(id>=0 && id<2048,"invalid acoustic code");
            auto row=table+(b*2048+id)*1024;
            for (int j=0;j<1024;++j) x[i][j]+=row[j]*(1.f/16);
        }
        mark("embedding");
        for (int i=0;i<8;++i) transform(x,i);
        x=norm(x,"wav.pre_transformer.norm");
        mark("transformer");
        for (int i=0;i<2;++i) {
            auto base="wav.upsample."+std::to_string(i)+".";
            x=transpose(x,base+"0",2,false);
            auto h=causal(x,base+"1.dwconv",1,true);
            h=linear(norm(h,base+"1.norm",true),w,base+"1.pwconv1");
            for (float &v:h.v) v*=.5f*(1.f+std::erf(v*float(1/std::sqrt(2.))));
            h=linear(h,w,base+"1.pwconv2");
            residual(x,h,base+"1.gamma");
        }
        mark("upsample");
        x=causal(x,"wav.decoder.0");
        mark("stem");
        int stage=1;
        for (int stride:{8,5,4,3}) {
            auto base="wav.decoder."+std::to_string(stage++)+".block.";
            x=transpose(snake(x,base+"0"),base+"1",stride,true);
            mark("transpose"+std::to_string(stage-1));
            int unit=2;
            for (int dilation:{1,3,9}) {
                auto key=base+std::to_string(unit++)+".";
#if defined(AX_TARGET) || defined(WAVE_SIM)
                backend.residual(x,key,dilation,tails[key]);
#else
                auto h=causal(snake(x,key+"act1"),key+"conv1",dilation);
                h=linear(snake(h,key+"act2"),w,key+"conv2.conv");
                require(h.v.size()==x.v.size(),"DAC residual");
                for (size_t i=0;i<x.v.size();++i) x.v[i]+=h.v[i];
#endif
            }
            mark("residual"+std::to_string(stage-1));
        }
        auto pcm=causal(snake(x,"wav.decoder.5"),"wav.decoder.6");
        require(int(pcm.v.size())==sample_count(frames+n)-sample_count(frames),"codec sample count");
        for (float &v:pcm.v) {
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite PCM");
            v=std::clamp(v,-1.f,1.f);
        }
        mark("output");
        backend.report(stats);
        frames+=n;
        return std::move(pcm.v);
    }
};
