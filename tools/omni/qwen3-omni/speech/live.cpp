#include "thinker17.hpp"
#include "speech17.hpp"
#ifdef OMNI_SPEECH_ACCELERATED
#include "stream19.hpp"
#else
#include "stream.hpp"
#endif
#include <future>
#include <cctype>

#ifdef AX_TARGET
constexpr auto mode="ax8860";
#else
constexpr auto mode="host-cpu";
#endif

struct Live {
    // The Thinker initializes the runtime first and outlives all acoustic handles.
    Thinker thinker;
    Weights weights;
    Embeddings embed{weights.spec};
    Acoustic engine{weights};
#ifdef OMNI_SPEECH_ACCELERATED
    WaveBackend wave{weights};
#endif

    json request(const json &spec,const std::string &path) {
        auto start=Clock::now();
        thinker.start(spec,path+".txt",start);
        double speech_start=ms(start),projection_ms=0;
        // CPU projection starts on the first text token. The calling thread owns
        // every NPU submission, so two SDK graphs never race for the four cores.
        auto future=std::async(std::launch::async,[&] {
            auto begin=Clock::now();
            auto q=condition(weights,embed,thinker.info,thinker.captured.hidden);
            projection_ms=ms(begin);
            return q;
        });
        while (thinker.open() && future.wait_for(std::chrono::seconds(0))!=std::future_status::ready) thinker.next();
        auto q=future.get();
        double projected=ms(start);
        const int limit=spec.value("max_frames",600);
        require(limit>0 && limit<=600,"maximum acoustic frames");
        int budget=std::min(limit,2048-int(q.prefix.size()));
        require(budget>0,"insufficient Talker context");
        engine.prefill(q,[&]{ if (thinker.open()) thinker.next(); });
        double prefilled=ms(start);
#ifdef OMNI_SPEECH_ACCELERATED
        Stream stream(weights,wave,path+".pcm",start);
#else
        Stream stream(weights,path+".pcm",start);
#endif
        json codes=json::array(),rows=json::array();
        std::vector<double> ready;
        double token_projection=0;
        while (engine.frames<budget && engine.predict()) {
            const int i=engine.frames;
            double at=ms(start);
            stream.push(engine.codes);
            ready.push_back(at);
            codes.push_back(engine.codes);
            // Generate more text only if a trailing position still needs it.
            if (thinker.open() && thinker.count()<=size_t(i+1)) thinker.next();
            int id=thinker.trailing(i);
            auto begin=Clock::now();
            Hidden feature=id>=0?project_token(weights,embed,id):id==-1?q.trailing.front():q.pad;
            token_projection+=ms(begin);
            engine.feedback(feature);
            rows.push_back({{"semantic_ms",engine.semantic_ms},{"predictor_ms",engine.predictor_ms},
                            {"talker_ms",engine.talker_ms},{"done_ms",ms(start)}});
        }
        const double generation_end=ms(start);
        thinker.finish();
        stream.finish(engine.frames);
        double done=ms(start);
        require(!ready.empty(),"no speech");
        std::string stop=engine.last_semantic==eos?"eos":budget<limit?"context":"limit";
        json s={{"start_ms",speech_start},{"speaker","chelsie"},{"seed",42},{"prefix",q.prefix.size()},
                {"conditioning_ms",projection_ms},{"conditioning_done_ms",projected},{"reset_ms",engine.reset_ms},
                {"prefill_ms",engine.prefill_ms},{"prefill_done_ms",prefilled},{"interleaved_text_ms",engine.interleave_ms},
                {"trailing_projection_ms",token_projection},{"first_frame_ms",ready.front()},{"frame_ready_ms",ready},
                {"generation_end_ms",generation_end},{"frame_times",std::move(rows)},{"codes",std::move(codes)},
                {"stop",stop},{"budget",budget},{"last_semantic",engine.last_semantic}};
#ifdef OMNI_SPEECH_ACCELERATED
        s["batch_prefill"]=engine.talker.report();
#endif
        stream.save(path+".wav",s);
        double duration=s.at("duration_s");
        s["synthesis_rtf"]=(done-speech_start)/(duration*1000);
        s["end_to_end_rtf"]=done/(duration*1000);
        const double at=std::chrono::duration<double>(start.time_since_epoch()).count();
        return {{"version",1},{"mode",mode},{"case",spec.at("name")},{"run",spec.at("run")},
                {"input",spec},{"monotonic_s",at},{"done_ms",done},{"thinker",thinker.info},{"speech",std::move(s)}};
    }
};

int main(int argc,char **argv) try {
    if (argc==2 && std::string(argv[1])=="--check") {
        std::cout << "Omni speech " << mode << " linked, no engine initialized\n";
        return 0;
    }
    const bool guarded=argc==4 && std::string(argv[1])=="--guard";
    require(argc==4 && (guarded || std::string(argv[1])=="--run"),"--run PLAN.json OUTPUT_DIRECTORY");
    const auto plan=json::parse(std::ifstream(argv[2]));
    require(plan.is_array() && !plan.empty(),"empty plan");
    const auto before=Clock::now();
    Live live;
    const double startup=ms(before);
    std::cout<<json{{"event","ready"},{"mode",mode},{"startup_ms",startup}}.dump()<<std::endl;
    for (const auto &spec:plan) {
        const auto name=spec.at("run").get<std::string>();
        require(!name.empty() && name.size()<=96 && std::all_of(name.begin(),name.end(),[](unsigned char v){
            return std::isalnum(v) || v=='-' || v=='_'; }),"invalid output name");
        std::string path=std::string(argv[3])+"/"+name;
        std::cout<<json{{"event","begin"},{"run",name}}.dump()<<std::endl;
        auto report=live.request(spec,path);
        report["startup_ms"]=startup;
        std::ofstream out(path+".json");
        out<<report.dump(2,' ',false,json::error_handler_t::replace)<<'\n';
        require(bool(out.flush()),"result file");
        const auto &s=report.at("speech");
        std::cout<<json{{"event","done"},{"run",name},{"frames",s.at("frames")},{"stop",s.at("stop")},
            {"ttft_ms",report.at("thinker").at("ttft_ms")},{"first_pcm_ms",s.at("first_pcm_ms")},
            {"rtf",s.at("end_to_end_rtf")}}.dump()<<std::endl;
        if (guarded) {
            std::string input;
            require(bool(std::getline(std::cin,input)) && input=="next","stopping after validation");
        }
    }
    return 0;
} catch(const std::exception &e) {
    std::cerr<<"Omni speech error: "<<e.what()<<std::endl;
    return 1;
}
