#pragma once
#include "condition.hpp"
#include "llama.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#ifdef AX_TARGET
#include "ggml-axera.h"
#endif

class Thinker {
    llama_model *model=nullptr;
    llama_context *decoder=nullptr;
    mtmd_context *ctx=nullptr;
    const llama_vocab *vocab=nullptr;
    llama_batch_ext *batch=nullptr;
    llama_pos past=0;
    int width=0,limit=0;
    Clock::time_point request;
    std::ofstream text_out;
    std::string answer;
    std::vector<llama_token> tokens;
    std::vector<double> ready;
    double active=0;
    bool stopped=false;
#ifndef AX_TARGET
    static bool cpu_hidden(ggml_tensor *tensor,bool ask,void *user) {
        auto &c=*static_cast<Capture *>(user);
        if (c.spans.empty() || tensor->ne[1]<=1 || std::strcmp(tensor->name,"l_out-23")!=0) return false;
        if (ask) return true;
        if (tensor->type!=GGML_TYPE_F32 || tensor->ne[0]!=2048 || tensor->ne[1]!=c.rows || !ggml_is_contiguous(tensor)) {
            c.valid=false;
            return false;
        }
        for (auto [start,count]:c.spans) {
            ggml_backend_tensor_get(tensor,c.hidden.data()+size_t(c.copied)*2048,size_t(start)*tensor->nb[1],size_t(count)*tensor->nb[1]);
            c.copied+=count;
        }
        c.spans.clear();
        return true;
    }
#endif
    void sample() {
        const auto *scores=llama_get_logits_ith(decoder,-1);
        require(scores && std::all_of(scores,scores+152064,[](float x){return std::isfinite(x);}),"invalid Thinker logits");
        llama_token id=llama_token(std::max_element(scores,scores+152064)-scores);
        tokens.push_back(id);
        stopped=llama_vocab_is_eog(vocab,id);
        if (!stopped) {
            char piece[1024];
            int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,true);
            require(n>=0,"text piece");
            answer.append(piece,n);
            text_out.write(piece,n);
            require(bool(text_out.flush()),"text stream write");
        }
        ready.push_back(ms(request));
    }
public:
    Capture captured;
    json info;
    Thinker() {
        llama_backend_init();
        auto params=llama_model_default_params();
        auto settings=mtmd_context_params_default();
        auto options=llama_context_default_params();
#ifdef AX_TARGET
        ggml_backend_dev_t devices[]={ggml_backend_dev_by_name(GGML_AXERA_NAME),nullptr};
        require(devices[0],"AXERA unavailable");
        params.devices=devices;
        params.n_gpu_layers=99;
        settings.use_gpu=true;
        settings.device=devices[0];
#else
        params.n_gpu_layers=0;
        settings.use_gpu=false;
        options.cb_eval=cpu_hidden;
        options.cb_eval_user_data=&captured;
#endif
        model=llama_model_load_from_file(model_file,params);
        require(model,"Thinker load");
        settings.image_max_tokens=384;
        settings.warmup=false;
        settings.n_threads=8;
        ctx=mtmd_init_from_file(projector_file,model,settings);
        require(ctx && mtmd_support_audio(ctx) && mtmd_support_vision(ctx) && mtmd_decode_use_mrope(ctx),"Omni projector");
        width=llama_model_n_embd_inp(model);
        require(width==8192 && llama_model_n_embd(model)==2048,"Thinker embedding stride");
        options.n_ctx=options.n_batch=options.n_ubatch=4096;
        options.n_threads=options.n_threads_batch=8;
        decoder=llama_init_from_model(model,options);
        require(decoder,"Thinker context");
        vocab=llama_model_get_vocab(model);
        require(llama_vocab_n_tokens(vocab)==152064,"vocabulary");
        batch=llama_batch_ext_init(decoder);
    }
    ~Thinker() {
        llama_batch_ext_free(batch);
        llama_free(decoder);
        mtmd_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    void start(const json &spec,const std::string &file,Clock::time_point start) {
        request=start;
        auto memory=llama_get_memory(decoder);
        llama_memory_clear(memory,true);
        past=0;
        captured={};
        info={};
        answer.clear();
        tokens.clear();
        ready.clear();
        stopped=false;
        active=0;
        text_out.open(file,std::ios::binary);
        require(bool(text_out),"create text file");
        limit=spec.value("limit",64);
        require(limit>=2 && limit<=512 && llama_memory_seq_pos_max(memory,0)==-1,"text limit or initial KV");
        auto prompt = spec.at("prompt").get<std::string>();
        std::vector<const mtmd_bitmap *> inputs;
        auto begin_media = Clock::now();
        for (const auto & path : spec.at("media")) {
            auto file = path.get<std::string>();
            auto media = mtmd_helper_bitmap_init_from_file(ctx, file.c_str(), false, mtmd_helper_init_opt_default());
            require(media.bitmap && !media.video_ctx, "fixture");
            mtmd_bitmap_set_id(media.bitmap, file.c_str());
            inputs.push_back(media.bitmap);
        }
        double bitmap = ms(begin_media);
        auto begin_tokens = Clock::now();
        auto chunks = mtmd_input_chunks_init();
        mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
        require(!mtmd_tokenize(ctx, chunks, &text, inputs.data(), inputs.size()), "tokenization");
        double tokenize = ms(begin_tokens), process = 0, sync = 0, stage = 0;
        json trace = json::array();
        size_t media_idx = 0;
        require(mtmd_helper_get_n_tokens(chunks)+6<2048,"prompt exceeds 2048 Talker rows");
        double image_ms = 0, audio_ms = 0, prefill_ms = 0;
        auto pending = llama_batch_ext_init(decoder);
        int used = 0, batches = 0;
        auto flush = [&](bool final) {
            require(used > 1, "expected prefill");
            if (final) require(llama_batch_ext_set_output_logits(pending, used-1, true), "output");
            captured.begin(used);
#ifdef AX_TARGET
            if (!captured.hidden.empty()) ggml_backend_axera_set_omni_cb(
                [](void *ptr,int64_t first,int n,const uint16_t *data) { static_cast<Capture *>(ptr)->page(first,n,data); },&captured);
#endif
            auto start_process = Clock::now();
            const int status=llama_process(decoder, LLAMA_PROCESS_TYPE_DECODE, pending);
            process += ms(start_process);
            auto start_sync = Clock::now();
            llama_synchronize(decoder);
#ifdef AX_TARGET
            ggml_backend_axera_set_omni_cb(nullptr,nullptr);
#endif
            require(!status,"packed prefill");
            sync += ms(start_sync);
            llama_batch_ext_clear(pending);
            used = 0;
            ++batches;
        };
        json media_positions = json::array();
        for (size_t index = 0; index < mtmd_input_chunks_size(chunks); ++index) {
            auto chunk = mtmd_input_chunks_get(chunks, index);
            const auto type = mtmd_input_chunk_get_type(chunk);
            const auto count = mtmd_input_chunk_get_n_tokens(chunk);
            const auto start = past;
            const bool last = index + 1 == mtmd_input_chunks_size(chunks);
            require(count >= 1 && count <= 4096, "expected single prefill batch");
            json row = {{"start",start},{"rows",count},{"type",type}};
            auto t = Clock::now();
            // Keep each image intact so a batch boundary cannot split its spatial positions.
            require(used + count <= 4096, "expected one batch");
            if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t size = 0;
                const auto tokens = mtmd_input_chunk_get_tokens_text(chunk, &size);
                require(size == count, "text length");
                for (size_t i = 0; i < size; ++i) {
                    auto slot = llama_batch_ext_add_token(pending, 0, tokens[i]);
                    llama_pos p = start + i;
                    require(slot == used && llama_batch_ext_set_pos(pending, slot, &p), "text row");
                    ++used;
                }
                row["ids"] = std::vector<llama_token>(tokens, tokens+size);
                if (last) flush(true);
                prefill_ms += ms(t);
            } else {
                require(!last && !mtmd_encode_chunk(ctx,chunk), "media encode");
                auto data = mtmd_get_output_embd(ctx);
                require(data != nullptr, "features");
                (type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? image_ms : audio_ms) += ms(t);
                captured.add(used,int(count));
                if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks,index+1)) == MTMD_INPUT_CHUNK_TYPE_TEXT) ++media_idx;
                t = Clock::now();
                auto image = mtmd_input_chunk_get_tokens_image(chunk);
                for (size_t i = 0; i < count; ++i) {
                    llama_pos p = start + i;
                    llama_pos pos[] = {p,p,p,p};
                    if (image) {
                        auto rel = mtmd_image_tokens_get_decoder_pos(image, start, i);
                        pos[0] = rel.t;
                        pos[1] = rel.y;
                        pos[2] = rel.x;
                        pos[3] = rel.z;
                    }
                    media_positions.push_back({pos[0],pos[1],pos[2]});
                    auto slot = llama_batch_ext_add_embd(pending, 0, {data+i*width,1,size_t(width)});
                    require(slot == used && llama_batch_ext_set_pos(pending, slot, pos), "media row");
                    ++used;
                }
                stage += ms(t);
                prefill_ms += ms(t);
            }
            past += mtmd_input_chunk_get_n_pos(chunk);
            row["end"] = past;
            trace.push_back(row);
        }
        require(!used && batches, "unfinished prefill");
        llama_batch_ext_free(pending);
        require(captured.complete() && captured.hidden.size() == media_positions.size()*2048, "missing media capture");
        const auto kv = llama_memory_seq_pos_max(memory,0);
        require(past == (int) mtmd_helper_get_n_pos(chunks) && kv == past-1 && media_idx == inputs.size(), "KV positions");
        sample();
        mtmd_input_chunks_free(chunks);
        for (auto bitmap:inputs) mtmd_bitmap_free(const_cast<mtmd_bitmap *>(bitmap));
        require(!stopped,"Thinker emitted EOG before text");
        info={{"stop","open"},{"tokens",tokens},{"chunks",std::move(trace)},{"media_positions",std::move(media_positions)},
              {"ttft_ms",ready.front()},{"kv_max",kv},{"input_rows",captured.rows},{"media_rows",captured.copied},
              {"bitmap_ms",bitmap},{"tokenize_ms",tokenize},{"audio_ms",audio_ms},{"image_ms",image_ms},
              {"prefill_ms",prefill_ms},{"stage_ms",stage},{"process_ms",process},{"sync_ms",sync},{"batches",batches}};
    }
    bool open() const { return !stopped && int(tokens.size())<limit; }
    void next() {
        require(open(),"text stopped");
        auto t=Clock::now();
        llama_batch_ext_clear(batch);
        int slot=llama_batch_ext_add_token(batch,0,tokens.back());
        require(slot>=0 && llama_batch_ext_set_pos(batch,slot,&past) && llama_batch_ext_set_output_logits(batch,slot,true),"Thinker decode input");
        require(!llama_process(decoder,LLAMA_PROCESS_TYPE_DECODE,batch),"Thinker decode");
        ++past;
        sample();
        active+=ms(t);
    }
    int trailing(size_t i) const {
        // The final sampled token was never evaluated. At its position emit TTS EOS.
        if (!open() && i+2>=tokens.size()) return i+2==tokens.size()?-1:-2;
        return tokens.at(i+1);
    }
    size_t count() const { return tokens.size(); }
    void finish() {
        while (open()) next();
        require(llama_memory_seq_pos_max(llama_get_memory(decoder),0)==past-1,"Thinker final KV");
        text_out.close();
        info.update({{"tokens",tokens},{"answer",answer},{"stop",stopped?"eog":"limit"},{"token_ready_ms",ready},
                     {"decode_ms",active},{"text_done_ms",ready.back()},{"decode_tps",active>0?(tokens.size()-1)*1000/active:0}});
    }
};
