#pragma once

#include "mtmd-omni-image.h"
#include <memory>
#ifdef MTMD_OMNI_JPEG
#include <turbojpeg.h>
#include "mtmd-omni-coeff.h"
#endif

// Included after stb_image. Both paths use the same allocator and RGB layout.
static unsigned char * omni_decode_rgb(const unsigned char * buf, size_t len, int & nx, int & ny) {
#ifdef MTMD_OMNI_JPEG
    if (len >= 4 && buf[0] == 0xff && buf[1] == 0xd8 && omni_image_setting() == omni_image_mode::exact) {
        if (auto * rgb = omni_jpeg::decode(buf, len, nx, ny)) return rgb;
    }
    if (len >= 4 && buf[0] == 0xff && buf[1] == 0xd8 && omni_image_setting() == omni_image_mode::turbo) {
        std::unique_ptr<void, decltype(&tj3Destroy)> decoder(tj3Init(TJINIT_DECOMPRESS), tj3Destroy);
        tjhandle tj = decoder.get();
        // Keep unusual encodings and oversized or damaged inputs on the existing decoder.
        if (tj && tj3Set(tj, TJPARAM_STOPONWARNING, 1) == 0 &&
                tj3DecompressHeader(tj, buf, len) == 0 && tj3Get(tj, TJPARAM_PRECISION) == 8 &&
                tj3Get(tj, TJPARAM_COLORSPACE) == TJCS_YCbCr && !tj3Get(tj, TJPARAM_PROGRESSIVE) &&
                !tj3Get(tj, TJPARAM_LOSSLESS) && !tj3Get(tj, TJPARAM_ARITHMETIC)) {
            nx = tj3Get(tj, TJPARAM_JPEGWIDTH);
            ny = tj3Get(tj, TJPARAM_JPEGHEIGHT);
            const size_t pixels = size_t(nx) * ny;
            auto * rgb = nx > 0 && ny > 0 && pixels <= 16777216 ?
                         static_cast<unsigned char *>(STBI_MALLOC(pixels * 3)) : nullptr;
            if (rgb && tj3Decompress8(tj, buf, len, rgb, 0, TJPF_RGB) == 0) {
                return rgb;
            }
            stbi_image_free(rgb);
        }
    }
#endif
    int nc;
    return stbi_load_from_memory(buf, len, &nx, &ny, &nc, 3);
}
