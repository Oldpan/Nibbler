# engine_mrope_tests: design T3 (docs/design/vision.md 7) - the three-axis positions of src/engine/mrope.cpp against
# tools/ref/mrope_ref.py's reference (mrope_cases.txt), the chunk table, the cache keys. CPU only, no model.
add_executable(engine_mrope_tests mrope_tests.cpp)
target_link_libraries(engine_mrope_tests PRIVATE fp4_engine_mrope)
target_compile_definitions(engine_mrope_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_memplan_tests: the start's memory plan (src/engine/memplan.h) on made-up machines: the auto KV and snapshot
# pools, the pinned-RAM test against the free RAM and the GPU's shared segment, the GPU share advice, the retry rule.
# CPU only, no model.
add_executable(engine_memplan_tests memplan_tests.cpp)
target_link_libraries(engine_memplan_tests PRIVATE fp4_engine_memplan)

# engine_sha256_tests (Linux only): the Linux build's SHA-256 (src/engine/sha256_linux.h) on the standard's example
# messages, every length and split against a plain C++ SHA-256, the speed; with a file name, that file's checksum.
# CPU only, no model.
if(NOT WIN32)
    add_executable(engine_sha256_tests sha256_tests.cpp)
    target_link_libraries(engine_sha256_tests PRIVATE fp4_engine_sha256)
endif()

# engine_readorder_tests: lever 55's read order (src/engine/read_order.h): shortest rest first, ties by arrival, the
# ageing cap against a stream of shorter reads, the sibling that leads a shared prefix, the mean wait against arrival
# order, on a model of the batch's reads. CPU only, no model.
add_executable(engine_readorder_tests readorder_tests.cpp)

# engine_routes_tests: the model view's host parts (src/engine/route_rows.h, src/server/routes.h): which window row's
# experts belong to which token, and the route log's since rules, ring and seqlocks. CPU only, no model.
add_executable(engine_routes_tests routes_tests.cpp)

# engine_media_tests: a GPU smoke test of the image path of the Core (design W4): the test form's bit identity, a real
# grid read in pieces, chunks and windows to the same state, the refusals. Loads the model: run through tools\gpu.ps1
# with --model-dir and --w4-file.
find_package(CUDAToolkit REQUIRED)
add_executable(engine_media_tests media_tests.cpp)
target_link_libraries(engine_media_tests PRIVATE fp4_engine CUDA::cudart)

# engine_vision_probe: a measurement, not a test - the engine's sensitivity on a vision fixture (tests/forward/fixtures)
# to its KV cell format and to one-step moves of the image rows (KL per region and cell). Loads the model.
add_executable(engine_vision_probe vision_probe.cpp)
target_link_libraries(engine_vision_probe PRIVATE fp4_engine fp4_json CUDA::cudart)
target_compile_definitions(engine_vision_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_wide_tests: wide copy rounds (src/engine/README "Wide copy rounds") - on a Core with 128-row rounds, every
# request's tokens and the slot's state equal those of the same request in rounds of at most 32 rows, greedy and
# sampled, through Generator::round and engine::Batch. Loads the model: run through tools\gpu.ps1.
add_executable(engine_wide_tests wide_tests.cpp ../forward/common.h)
target_link_libraries(engine_wide_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(engine_wide_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_salt_tests: RequestSpec::cache_salt through fp4::Engine - different salts never share cached cells
# (Finish::cached_tokens 0), the same salt and unsalted repeats do, greedy replies equal cold and cached; and
# RequestSpec::cache_prompt false reads cold and keeps nothing. Loads the model: run through tools\gpu.ps1.
add_executable(engine_salt_tests salt_tests.cpp)
target_link_libraries(engine_salt_tests PRIVATE fp4_engine fp4_text)

# engine_hostcache_tests: the conversation cache's host tier (src/engine/README "Host tier"): copy rates (no model);
# a conversation resumed from pinned Windows RAM gives the same tokens and state as one resumed from the GPU pool;
# time to first token and the decode speed of another request while a restore runs; evict: a full snapshot pool gives
# single entries of idle conversations before whole ones (lever 35). Loads the model (except copy).
add_executable(engine_hostcache_tests hostcache_tests.cpp ../forward/common.h)
target_link_libraries(engine_hostcache_tests PRIVATE fp4_engine fp4_json fp4_text CUDA::cudart)
target_compile_definitions(engine_hostcache_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_predict_tests: RequestSpec::prediction (src/engine/README "Prediction field") - lookup: PromptLookup's side
# text (no model); engine: an edit with and without the prediction through fp4::Engine gives the same tokens (greedy,
# and sampled with a fixed seed under NIBBLER_SPEC=match), counts the kept drafts from it, and the conversation cache
# keeps the real tokens. The engine part loads the model: run through tools\gpu.ps1.
add_executable(engine_predict_tests predict_tests.cpp)
target_link_libraries(engine_predict_tests PRIVATE fp4_engine fp4_text)

# engine_lookup_tests: the lookup policy learning from rounds it did not draft (src/engine/README "Both draft sources
# in one round", docs/LEVERS.md 11): WindowPolicy::judge against the policy's own update, and the trap it ends (a 16+
# class that one refusal left below 8-row DFlash rounds). CPU only, no model.
add_executable(engine_lookup_tests lookup_tests.cpp)
target_link_libraries(engine_lookup_tests PRIVATE fp4_engine)

# engine_ngram_ssd_tests: --ngram-ssd (src/engine/README "N-gram table on the SSD"). `cpu`: the staged rows equal the file's rows (no GPU);
# `gpu --ssd 0|1 --out F` then `compare A B`: the table pinned and on the SSD give the same logits bits and tokens.
add_executable(engine_ngram_ssd_tests ngram_ssd_tests.cpp)
target_link_libraries(engine_ngram_ssd_tests PRIVATE fp4_engine fp4_text CUDA::cudart)
target_compile_definitions(engine_ngram_ssd_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_snapvictim_tests: which snapshot entry a full pool gives up before a whole idle conversation
# (src/engine/snap_victim.h, ConvCache::alloc_snap; lever 35): the ranks, the entry each idle conversation keeps, what
# is never taken, and a model of the cache's bookkeeping with 12 agents on 32 entries. CPU only, no model.
add_executable(engine_snapvictim_tests snapvictim_tests.cpp)

# engine_reopen_tests: engines opened after the first in one process (src/engine/README "Reopened engines") - the
# server's retry after a start out of memory (NIBBLER_TEST_OPEN_OOM=graphs|arena makes the first start fail) and a
# plain second Engine::open read 8,192 / 4,096 / 1,000 tokens and write 8 greedy tokens with the first engine's tokens,
# logprobs and alternatives, bit for bit. Loads the model: run through tools\gpu.ps1.
add_executable(engine_reopen_tests reopen_tests.cpp)
target_link_libraries(engine_reopen_tests PRIVATE fp4_engine fp4_text)
target_compile_definitions(engine_reopen_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_grammar_tests: structured output's masks (src/engine/README "Grammar masks", docs/LEVERS.md 45) with toy
# grammars: `cpu` the toys against a brute-force scan (no GPU); `single` Generator::round on one slot (every token
# allowed, the toy's text, drafts kept, greedy / rs / match, logprobs, after_think, on_trigger, call names, costs);
# `batch` a constrained and a free slot, the free one as alone; `rsdist` a measurement of rs against match under a mask;
# `ultra` single with Ultra's lossy acceptance and block verification. Loads the model (except cpu): run through
# tools\gpu.ps1.
add_executable(engine_grammar_tests grammar_tests.cpp ../forward/common.h)
target_link_libraries(engine_grammar_tests PRIVATE fp4_engine fp4_json fp4_text fp4_chat CUDA::cudart)
target_compile_definitions(engine_grammar_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_diskcache_tests: the conversation cache's disk store (src/engine/README "Disk store", docs/LEVERS.md 70)
# through fp4::Engine: `identity` - the turn after a restart from the stored conversation gives the tokens, logprobs
# and cached count of the same turn without the restart; files of another fingerprint, short or damaged ones are
# deleted. `speed N` - the stop's time, the file size, the first token after the restart from the store and cold.
# Loads the model twice: run through tools\gpu.ps1.
add_executable(engine_diskcache_tests diskcache_tests.cpp)
target_link_libraries(engine_diskcache_tests PRIVATE fp4_engine fp4_text)
target_compile_definitions(engine_diskcache_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# engine_kvvmm_tests: on-demand KV memory (CoreOptions::kv_on_demand, src/engine/README "On-demand KV memory",
# docs/LEVERS.md 50) - no pool memory after the start, memory that grows with the pages and goes back with kv_trim, a
# read that finishes by evicting idle conversations when the pool may not grow (Core::set_kv_map_cap), and the same
# tokens, cached counts and states as the fixed pool (the default) bit for bit. Loads the model twice: run through tools\gpu.ps1.
add_executable(engine_kvvmm_tests kvvmm_tests.cpp ../forward/common.h)
target_link_libraries(engine_kvvmm_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(engine_kvvmm_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# engine_repeat_tests: exact repeats (src/engine/README "Exact repeats", docs/LEVERS.md 84) - on a Core in the server's
# form, a prompt sent again resumes from its first read's end entry (P - 1 tokens cached) with that read's tokens and
# state, greedy and sampled with a seed, and the no-cache read's; with the lever off it reads the rest again. Prints
# the time to the first token of a repeat, on and off. Loads the model: run through tools\gpu.ps1.
add_executable(engine_repeat_tests repeat_tests.cpp ../forward/common.h)
target_link_libraries(engine_repeat_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(engine_repeat_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# Only this test's driver table injects failures. The shipped library uses the runtime's entry points.
add_executable(engine_vmm_fault_tests vmm_fault_tests.cpp ../../src/gpu/vmm.cpp)
target_compile_definitions(engine_vmm_fault_tests PRIVATE FP4_TEST_VMM)
target_link_libraries(engine_vmm_fault_tests PRIVATE fp4_gpu CUDA::cuda_driver)
