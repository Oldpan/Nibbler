# kern_prod_tests: fp4_kern_prod against a CPU double sum on real checkpoint matrices, row identity (design A1),
# PDL chains, and speed against the byte model. kt.h is shared with tests/kern/moe and tests/kern/head.
add_executable(kern_prod_tests prod_tests.cu kt.h)
target_link_libraries(kern_prod_tests PRIVATE fp4_kern_prod)
target_compile_options(kern_prod_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_prod_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

add_executable(kern_w17_tests w17_tests.cu)
target_link_libraries(kern_w17_tests PRIVATE fp4_kern_prod)
