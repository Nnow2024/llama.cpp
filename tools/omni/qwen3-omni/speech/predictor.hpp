#pragma once
// M15 packed IO and optimized Top-K sampler, without its recorded inputs.
#include <map>
namespace cp {
using Bytes = std::vector<uint8_t>;
constexpr int H = 1024, V = 2048, steps = 16, heads = 15, depth = 5, width = 128;
constexpr int kv_size = depth * 8 * width;
using State = std::array<float, kv_size>;
using Past = std::array<float, kv_size * heads>;
using Row = std::array<float,H>;
using Scores = std::array<float,V>;

static Bytes read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto length = file.tellg();
    require(length > 0 && length < (1LL << 30), "file length " + path);
    Bytes data(static_cast<size_t>(length));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char *>(data.data()), length)), "short read " + path);
    return data;
}

struct Assets {
    json spec = json::parse(std::ifstream("cp/layout.json"));
    std::map<std::string,Bytes> files;

    const uint8_t *part(const std::string &key, size_t count, size_t n) {
        const auto &m = spec.at("members").at(key);
        const std::string path = m.at("file");
        if (!files.count(path)) files.emplace(path,read_file(path));
        const auto &raw = files.at(path);
        size_t offset = m.at("offset"), bytes = m.at("bytes");
        require((n == 4 ? m.at("dtype") == "FLOAT" : m.at("dtype") == "BFLOAT16") &&
                bytes == count*n && offset % n == 0 && offset <= raw.size() && bytes <= raw.size()-offset,
                "invalid packed tensor " + key);
        return raw.data()+offset;
    }

    const float *floats(const std::string &key, size_t count) {
        return reinterpret_cast<const float *>(part(key,count,4));
    }
};

// Top-K keeps ties. Drop the ascending probability tail before the one-draw
// exponential race. The stored noise is independent of the current logits.
static int draw(const Scores &scores, const float *noise, const std::array<int,V> &ids, int n) {
    std::array<double,V> weights{};
    double total = 0;
    for (int i=0; i<n; ++i) {
        weights[i] = std::exp(double(scores[ids[i]])-scores[ids[0]]);
        total += weights[i];
    }
    double removed = 0;
    while (n > 1 && removed+weights[n-1] <= .2*total) removed += weights[--n];
    double best = -1;
    int chosen = -1;
    for (int i=0; i<n; ++i) {
        int id = ids[i];
        require(noise[id] > 0 && std::isfinite(noise[id]),"invalid random variate");
        double rank = weights[i] / noise[id];
        if (rank > best || (rank == best && id < chosen)) {
            best = rank;
            chosen = id;
        }
    }
    return chosen;
}

static int sample_top(const Scores &scores, const float *noise) {
    // Retain all ties at rank 50. Sort only the surviving IDs in baseline order.
    std::array<int,V> ids;
    std::iota(ids.begin(),ids.end(),0);
    auto larger=[&](int a,int b){return scores[a]>scores[b];};
    std::nth_element(ids.begin(),ids.begin()+49,ids.end(),larger);
    const float threshold=scores[ids[49]];
    auto end=std::partition(ids.begin()+50,ids.end(),[&](int i){return scores[i]==threshold;});
    std::sort(ids.begin(),end,[&](int a,int b){return scores[a]==scores[b] ? a<b : larger(a,b);});
    return draw(scores,noise,ids,int(end-ids.begin()));
}

} // namespace cp
