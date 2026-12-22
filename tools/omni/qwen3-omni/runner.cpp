#include "llama.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#include "ggml-axera.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json = nlohmann::json;

static void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

#include <chrono>
#include <cstring>
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
int main(int argc, char ** argv) try {
    if (argc==2 && std::string(argv[1])=="--check") {
        std::cout<<"Text R1 linked without engine initialization"<<std::endl;
        return 0;
    }
    const auto begin = Clock::now();
    require(argc == 6, "model projector cases output cpu|board|perf");
    const std::string mode = argv[5];
    const bool board = mode != "cpu";
    require(mode=="perf" || mode=="cpu", "explicit target required");
    llama_backend_init();
    ggml_backend_dev_t devices[] = {board ? ggml_backend_dev_by_name(GGML_AXERA_NAME) : nullptr, nullptr};
    require(!board || devices[0], "AXERA device not found");
    auto params = llama_model_default_params();
    params.n_gpu_layers = board ? 99 : 0;
    if (board) params.devices = devices;
    auto model = llama_model_load_from_file(argv[1], params);
    require(model != nullptr, "model");
    auto settings = mtmd_context_params_default();
    settings.use_gpu = board;
    if (board) {
        settings.device = devices[0];
    }
    settings.image_max_tokens = 384;
    settings.warmup = false;
    settings.n_threads = 8;
    auto ctx = mtmd_init_from_file(argv[2], model, settings);
    require(ctx && mtmd_support_audio(ctx) && mtmd_support_vision(ctx) && mtmd_decode_use_mrope(ctx), "joint projector");
    const int width = llama_model_n_embd_inp(model);
    require(width == 8192 && llama_model_n_embd(model) == 2048, "stride");
    auto options = llama_context_default_params();
    options.n_ctx = 4096;
    options.n_threads = options.n_threads_batch = 8;
    std::string directory = argv[4];
    options.n_batch = options.n_ubatch = options.n_ctx;
    auto decoder = llama_init_from_model(model, options);
    require(decoder != nullptr, "decoder");
    double startup = ms(begin);
    const auto cases = json::parse(std::ifstream(argv[3]));
    llama_pos past = 0;
    auto memory = llama_get_memory(decoder);
    for (const auto & item : cases.items()) {
        std::cout<<"BEGIN "<<item.key()<<std::endl;
        const auto request = Clock::now();
        auto spec = item.value();
        require(spec.size()==2 && spec.contains("prompt") && spec.contains("media"),"unexpected input keys");
        llama_memory_clear(memory, true);
        past = 0;
        require(llama_memory_seq_pos_max(memory,0) == past-1, "initial KV");
        const llama_pos base = past;
        const std::string prefix = directory + "/" + item.key();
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
        require(mtmd_helper_get_n_tokens(chunks)+64<=4096,"context");
        json trace = json::array();
        size_t media_idx = 0;
        double image_ms = 0, audio_ms = 0, prefill_ms = 0;
        auto pending = llama_batch_ext_init(decoder);
        int used = 0, batches = 0;
        auto flush = [&](bool final) {
            require(used > 1, "expected prefill");
            if (final) require(llama_batch_ext_set_output_logits(pending, used-1, true), "output");
            auto start_process = Clock::now();
            require(!llama_process(decoder, LLAMA_PROCESS_TYPE_DECODE, pending), "packed prefill");
            process += ms(start_process);
            auto start_sync = Clock::now();
            llama_synchronize(decoder);
            sync += ms(start_sync);
            llama_batch_ext_clear(pending);
            used = 0;
            ++batches;
        };
        for (size_t index = 0; index < mtmd_input_chunks_size(chunks); ++index) {
            auto chunk = mtmd_input_chunks_get(chunks, index);
            const auto type = mtmd_input_chunk_get_type(chunk);
            const auto count = mtmd_input_chunk_get_n_tokens(chunk);
            const auto start = past;
            const bool last = index + 1 == mtmd_input_chunks_size(chunks);
            require(count > 1 && count <= options.n_ubatch, "expected single prefill batch");
            json row = {{"start",start},{"rows",count},{"type",type}};
            auto t = Clock::now();
            // Keep each image intact so a batch boundary cannot split its spatial positions.
            if (used + count > options.n_ubatch) flush(false);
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
                // One audio file can produce consecutive 104-row chunks and a short tail.
                if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks,index+1)) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    ++media_idx;
                }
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
        auto before_free = Clock::now();
        llama_batch_ext_free(pending);
        std::fprintf(stderr, "host11 bitmap=%.6f tokenize=%.6f stage=%.6f process=%.6f sync=%.6f free=%.6f\n",
                     bitmap, tokenize, stage, process, sync, ms(before_free));
        const auto kv = llama_memory_seq_pos_max(memory,0);
        require(past == base + (int) mtmd_helper_get_n_pos(chunks) && kv == past-1 && media_idx == inputs.size(), "KV positions");
        std::vector<llama_token> generated;
        auto batch = llama_batch_ext_init(decoder);
        auto vocab = llama_model_get_vocab(model);
        require(llama_vocab_n_tokens(vocab)==152064, "vocab");
        std::string answer;
        double ttft = 0;
        auto decode = Clock::now();
        // Media-only requests can generate long captions. Keep an explicit stop reason.
        constexpr int limit = 64;
        bool stopped = false;
        std::vector<double> elapsed;
        for (int step = 0; step < limit; ++step) {
            auto scores = llama_get_logits_ith(decoder, -1);
            require(scores && std::all_of(scores,scores+152064,[](float x){return std::isfinite(x);}), "logits");
            llama_token token = std::max_element(scores,scores+152064)-scores;
            if (!step) {
                ttft = ms(request);
                decode = Clock::now();
            }
            generated.push_back(token);
            if (step) elapsed.push_back(ms(decode));
            if (llama_vocab_is_eog(vocab,token)) {
                stopped = true;
                break;
            }
            char piece[1024];
            int size = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
            require(size >= 0, "token piece");
            answer.append(piece, size);
            if (step+1 == limit) break;
            llama_batch_ext_clear(batch);
            auto slot = llama_batch_ext_add_token(batch, 0, token);
            require(slot >= 0 && llama_batch_ext_set_pos(batch, slot, &past) &&
                    llama_batch_ext_set_output_logits(batch, slot, true), "decode input");
            require(!llama_process(decoder, LLAMA_PROCESS_TYPE_DECODE, batch), "decode");
            ++past;
        }
        const double decode_ms = ms(decode);
        require(stopped ? llama_vocab_is_eog(vocab,generated.back()) : generated.size()==limit, "stop reason");
        require(llama_memory_seq_pos_max(memory,0)==past-1 && elapsed.size()+1==generated.size(), "end KV");
        const double monotonic=std::chrono::duration<double>(request.time_since_epoch()).count();
        json result = {{"monotonic_s",monotonic},{"bitmap",bitmap},{"tokenize",tokenize},{"stage",stage},
                       {"process",process},{"sync",sync},{"stop",stopped ? "eog" : "limit"},{"step_ms",elapsed},{"chunks",trace},{"kv_max",kv},{"past",past},{"tokens",generated},{"answer",answer},
                       {"startup",startup},{"ttft",ttft},{"image",image_ms},{"audio",audio_ms},
                       {"batches",batches},{"prefill",prefill_ms},{"decode",decode_ms}};
        std::ofstream out(prefix+".json");
        require(bool(out << result.dump(2,' ',false,json::error_handler_t::replace) << std::endl), "report");
        std::cout<<"DONE "<<item.key()<<std::endl;
        std::string signal;
        require(bool(std::getline(std::cin,signal)) && signal=="next", "validation stopped");
        llama_batch_ext_free(batch);
        mtmd_input_chunks_free(chunks);
        for (auto bitmap : inputs) mtmd_bitmap_free(const_cast<mtmd_bitmap *>(bitmap));
    }
    llama_free(decoder);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & error) {
    std::cerr << "native failure: " << error.what() << std::endl;
    return 1;
}
