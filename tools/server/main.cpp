#include "ggml-backend.h"

#include <cstring>

int llama_server(int argc, char ** argv);

int main(int argc, char ** argv) {
    if (argc >= 5 && std::strcmp(argv[1], "--axera-mp-worker") == 0) {
        if (ggml_backend_reg_t reg = ggml_backend_reg_by_name("AXERA")) {
            using mp_main_fn = int (*)(int, char **);
            auto fn = reinterpret_cast<mp_main_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_axera_mp_worker_main"));
            if (fn) {
                return fn(argc, argv);
            }
        }
        return 1;
    }
    return llama_server(argc, argv);
}
