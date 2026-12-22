// Compare the direct coefficient path and normal decoder dispatch against stb_image.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#include "mtmd-omni-jpeg.h"

int main(int argc, char ** argv) {
    assert(argc >= 2);
    bool fast = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--fallback") {
            fast = false;
            continue;
        }
        std::ifstream file(argv[i], std::ios::binary);
        std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});
        assert(!bytes.empty());
        int w, h, c, x = 0, y = 0;
        auto * ref = stbi_load_from_memory(bytes.data(), bytes.size(), &w, &h, &c, 3);
        assert(ref);
        auto * direct = omni_jpeg::decode(bytes.data(), bytes.size(), x, y);
        assert(bool(direct) == fast);
        if (direct) {
            assert(x == w && y == h && !std::memcmp(direct, ref, 3 * w * h));
            stbi_image_free(direct);
            assert(!omni_jpeg::decode(bytes.data(), bytes.size() / 2, x, y));
        }
        for (auto mode : {"0", "exact"}) {
            setenv("MTMD_OMNI_IMAGE_FAST", mode, 1);
            auto * out = omni_decode_rgb(bytes.data(), bytes.size(), x, y);
            assert(out && x == w && y == h && !std::memcmp(out, ref, 3 * w * h));
            stbi_image_free(out);
            std::printf("PASS %s %dx%d mode=%s\n", argv[i], w, h, mode);
        }
        stbi_image_free(ref);
    }
}
