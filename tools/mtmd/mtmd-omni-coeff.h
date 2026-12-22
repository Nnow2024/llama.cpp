#pragma once

#include "mtmd-omni-resize.h"
#include <csetjmp>
#include <cstdio>
#include <jpeglib.h>
#include <vector>

namespace omni_jpeg {

struct plane {
    int w, h, stride;
    std::vector<JCOEF> coef;
    std::vector<unsigned char> pixels;
    JQUANT_TBL quant;
};

struct decoder {
    jpeg_decompress_struct info{};
    jpeg_error_mgr error{};
    std::jmp_buf trap;
    plane planes[3];
    ~decoder() { jpeg_destroy_decompress(&info); }
};

// Keep the jump target inside the C codec boundary. All allocations belong
// to the caller's decoder. No worker accesses a virtual coefficient array.
static bool coefficients(decoder & d, const unsigned char * src, size_t len) {
    auto & c = d.info;
    c.err = jpeg_std_error(&d.error);
    c.client_data = &d;
    d.error.error_exit = [](j_common_ptr ctx) { std::longjmp(static_cast<decoder *>(ctx->client_data)->trap, 1); };
    d.error.emit_message = [](j_common_ptr ctx, int level) { if (level < 0) ctx->err->error_exit(ctx); };
    if (setjmp(d.trap)) return false;
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, src, len);
    if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || c.data_precision != 8 || c.progressive_mode ||
        c.arith_code || c.jpeg_color_space != JCS_YCbCr || c.num_components != 3 || c.comps_in_scan != 3 ||
        c.image_width < 128 || c.image_height < 128 || size_t(c.image_width)*c.image_height > 4194304 ||
        c.Ss != 0 || c.Se != 63 || c.Ah || c.Al || (c.saw_Adobe_marker && c.Adobe_transform != 1)) return false;
    for (int i = 0; i < 3; ++i) {
        auto & comp = c.comp_info[i];
        const int factor = i ? 1 : 2;
        if (comp.component_id != i+1 || comp.h_samp_factor != factor || comp.v_samp_factor != factor) return false;
    }
    auto arrays = jpeg_read_coefficients(&c);
    if (!arrays || c.input_scan_number != 1) return false;
    for (int i = 0; i < 3; ++i) {
        auto & comp = c.comp_info[i];
        auto & p = d.planes[i];
        if (!comp.quant_table) return false;
        p.quant = *comp.quant_table;
        p.w = comp.downsampled_width;
        p.h = comp.downsampled_height;
        p.stride = comp.width_in_blocks*8;
        p.coef.resize(size_t(p.stride)*comp.height_in_blocks*8);
        p.pixels.resize(p.coef.size());
        for (JDIMENSION y = 0; y < comp.height_in_blocks; ++y) {
            auto row = c.mem->access_virt_barray((j_common_ptr)&c, arrays[i], y, 1, FALSE);
            std::memcpy(p.coef.data() + y*p.stride*8, row[0], sizeof(JBLOCK)*comp.width_in_blocks);
        }
    }
    return jpeg_finish_decompress(&c);
}

static unsigned char * decode(const unsigned char * src, size_t len, int & w, int & h) {
    decoder d;
    if (!coefficients(d, src, len)) return nullptr;
    w = d.planes[0].w;
    h = d.planes[0].h;
    // The original stb integer inverse transform and chroma phase are part
    // of the model's pixel contract. TurboJPEG supplies only DCT coefficients.
    for (auto & p : d.planes) {
        omni_rows((p.h+7)/8, true, [&](int first, int end) {
            for (int y = first; y < end; ++y) {
                for (int x = 0; x < p.stride; x += 8) {
                    short block[64];
                    auto * in = p.coef.data() + y*p.stride*8 + x*8;
                    for (int i = 0; i < 64; ++i) block[i] = short(in[i]*p.quant.quantval[i]);
                    stbi__idct_block(p.pixels.data() + y*p.stride*8 + x, p.stride, block);
                }
            }
        });
    }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
        static_cast<unsigned char *>(STBI_MALLOC(size_t(w)*h*3)), stbi_image_free);
    if (!rgb) return nullptr;
    omni_rows(h, true, [&](int first, int end) {
        std::vector<unsigned char> cb(w+1), cr(w+1), line(3*w+1);
        for (int y = first; y < end; ++y) {
            auto upsample = [&](plane & p, unsigned char * row) {
                const int near_y = y/2;
                const int far_y = std::clamp(near_y + (y%2 ? 1 : -1), 0, p.h-1);
                stbi__resample_row_hv_2(row, p.pixels.data() + near_y*p.stride,
                                        p.pixels.data() + far_y*p.stride, p.w, 2);
            };
            upsample(d.planes[1], cb.data());
            upsample(d.planes[2], cr.data());
            // stb writes an extra alpha byte even for RGB. A private scanline
            // keeps that byte from racing the first pixel of the next strip.
            auto * luma = d.planes[0].pixels.data() + y*d.planes[0].stride;
            stbi__YCbCr_to_RGB_row(line.data(), luma, cb.data(), cr.data(), w, 3);
            std::memcpy(rgb.get()+3*y*w, line.data(), 3*w);
        }
    });
    return rgb.release();
}

} // namespace omni_jpeg
