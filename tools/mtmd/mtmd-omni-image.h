#pragma once

#include <cstdlib>
#include <cstring>

enum class omni_image_mode { off, exact, turbo };

inline omni_image_mode omni_image_setting() {
    const char * mode = std::getenv("MTMD_OMNI_IMAGE_FAST");
    if (mode && std::strcmp(mode, "1") == 0) {
        return omni_image_mode::turbo;
    }
    return mode && std::strcmp(mode, "exact") == 0 ? omni_image_mode::exact : omni_image_mode::off;
}
