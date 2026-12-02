cmake_minimum_required(VERSION 3.21)
project(action_router_native LANGUAGES C CXX)

set(LLAMA_SOURCE_DIR "" CACHE PATH "Local checkout of pinned llama.cpp")
set(LLAMA_PREBUILT_DIR "" CACHE PATH "Directory with existing llama.cpp libraries")
set(OUTPUT_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../native" CACHE PATH "Staged runtime directory")

find_package(Threads REQUIRED)
add_library(router_bridge SHARED bridge.cpp)
target_compile_features(router_bridge PRIVATE cxx_std_17)
set_target_properties(router_bridge PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
target_link_libraries(router_bridge PRIVATE Threads::Threads)

if(UNIX AND NOT APPLE)
    # Full source builds stage co-located binaries without host build paths.
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
    set_target_properties(router_bridge PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
endif()

if(LLAMA_PREBUILT_DIR)
    if(NOT LLAMA_SOURCE_DIR)
        message(FATAL_ERROR "LLAMA_PREBUILT_DIR requires LLAMA_SOURCE_DIR for the matching headers")
    endif()
    foreach(library IN ITEMS llama ggml ggml-base)
        find_library(prebuilt_${library} NAMES ${library}
            PATHS "${LLAMA_PREBUILT_DIR}" PATH_SUFFIXES Release bin/Release bin lib
            NO_DEFAULT_PATH REQUIRED NO_CACHE)
        target_link_libraries(router_bridge PRIVATE "${prebuilt_${library}}")
    endforeach()
    target_include_directories(router_bridge PRIVATE
        "${LLAMA_SOURCE_DIR}/include" "${LLAMA_SOURCE_DIR}/ggml/include")
    target_compile_definitions(router_bridge PRIVATE LLAMA_SHARED GGML_SHARED)
    if(WIN32)
        find_file(prebuilt_runtime NAMES llama.dll
            PATHS "${LLAMA_PREBUILT_DIR}" PATH_SUFFIXES Release bin/Release bin lib
            NO_DEFAULT_PATH REQUIRED NO_CACHE)
        get_filename_component(runtime_dir "${prebuilt_runtime}" DIRECTORY)
    else()
        get_filename_component(prebuilt_llama_real "${prebuilt_llama}" REALPATH)
        get_filename_component(runtime_dir "${prebuilt_llama_real}" DIRECTORY)
    endif()
else()
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

    if(LLAMA_SOURCE_DIR)
        add_subdirectory("${LLAMA_SOURCE_DIR}" llama EXCLUDE_FROM_ALL)
    else()
        if(POLICY CMP0135)
            cmake_policy(SET CMP0135 NEW)
        endif()
        if(POLICY CMP0169)
            cmake_policy(SET CMP0169 OLD)
        endif()
        include(FetchContent)
        FetchContent_Declare(llama_cpp
            URL https://github.com/ggml-org/llama.cpp/archive/3ab385146cad1a374dadc40e042dcc50edceb046.tar.gz
        )
        FetchContent_GetProperties(llama_cpp)
        if(NOT llama_cpp_POPULATED)
            FetchContent_Populate(llama_cpp)
        endif()
        add_subdirectory("${llama_cpp_SOURCE_DIR}" "${llama_cpp_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endif()
    target_link_libraries(router_bridge PRIVATE llama ggml)
    # These backends are discovered at runtime, so the linker cannot pull them in.
    add_dependencies(router_bridge ggml-cpu ggml-vulkan)
    set(runtime_dir "$<TARGET_FILE_DIR:llama>")
endif()

install(TARGETS router_bridge
    RUNTIME DESTINATION "${OUTPUT_NATIVE_DIR}"
    LIBRARY DESTINATION "${OUTPUT_NATIVE_DIR}"
)
if(WIN32)
    install(DIRECTORY "${runtime_dir}/" DESTINATION "${OUTPUT_NATIVE_DIR}"
        FILES_MATCHING PATTERN "llama.dll" PATTERN "ggml*.dll"
        PATTERN "libomp.dll" PATTERN "LICENSE-LLVM-OpenMP")
else()
    install(DIRECTORY "${runtime_dir}/" DESTINATION "${OUTPUT_NATIVE_DIR}"
        FILES_MATCHING PATTERN "libllama.so*" PATTERN "libggml*.so*"
        PATTERN "CMakeFiles" EXCLUDE)
endif()
