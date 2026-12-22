add_executable(omni-text EXCLUDE_FROM_ALL runner.cpp)
target_include_directories(omni-text PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_compile_features(omni-text PRIVATE cxx_std_17)
target_link_libraries(omni-text PRIVATE mtmd llama ggml ggml-base)
