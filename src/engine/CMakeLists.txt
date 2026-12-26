# fp4_engine: the engine - forward pass and decode round for windows of 1..32 rows, one CUDA graph per bucket with PDL
# (core.cpp), the engine's own small kernels incl. the accept (kernels.cu), the host sampler, prompt-lookup drafts
# (lookup.cpp), edit copy (edit_copy.cpp), the cross-request copy corpus (corpus.cpp), one request on a slot
# (generate.cpp), the conversation cache (cache.cpp) and its disk store (cache_disk.cpp, disk_store.cpp), several
# requests at once (batch.cpp) and fp4::Engine of
# src/server/engine_api.h (engine.cpp).
# nibbler-run.exe: the command-line runner.
find_package(CUDAToolkit REQUIRED)
# fp4_engine_mrope: the three-axis positions of images and video and their cache keys (mrope.h), pure host code
add_library(fp4_engine_mrope STATIC mrope.cpp mrope.h)
# fp4_engine_memplan: the start's memory plan (memplan.h): pool sizes, the pinned-RAM test, the GPU share advice; pure
# host code, so its tests run without CUDA
add_library(fp4_engine_memplan STATIC memplan.cpp memplan.h ../gpu/system_memory.h)

# fp4_engine_sha256 (Linux only): SHA-256 on the Arm SHA2 instructions for the side file's checksum (sha256_linux.h);
# Windows asks CNG (bcrypt) in core.cpp. A library of its own, so its test runs without CUDA.
if(NOT WIN32)
    add_library(fp4_engine_sha256 STATIC sha256_linux.cpp sha256_linux.h)
endif()

add_library(fp4_engine STATIC core.cpp kernels.cu score.cu sampler.cpp lookup.cpp edit_copy.cpp corpus.cpp policy.cpp generate.cpp
            cache.cpp cache_disk.cpp disk_store.cpp batch.cpp engine.cpp
            core.h kernels.h sampler.h cache.h disk_store.h batch.h ngram_ssd.h ngram_ssd.cpp
            lookup.h edit_copy.h corpus.h policy.h generate.h)
target_link_libraries(fp4_engine PUBLIC fp4_engine_mrope fp4_engine_memplan fp4_load fp4_kern_prod fp4_kern_hc fp4_kern_gdn fp4_kern_qsa fp4_kern_moe
                      fp4_kern_ple fp4_kern_head fp4_kern_draft fp4_chat)
if(NOT WIN32)
    target_link_libraries(fp4_engine PUBLIC fp4_engine_sha256)
endif()
target_compile_options(fp4_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

add_executable(nibbler-run run.cpp)
target_link_libraries(nibbler-run PRIVATE fp4_engine fp4_text)

if(NIBBLER_ENABLE_PROBES)
    target_sources(fp4_engine PRIVATE probe.cpp probe.h)
endif()
