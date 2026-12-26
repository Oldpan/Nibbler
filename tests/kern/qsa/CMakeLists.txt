# kern_qsa_tests: the QSA kernels against spec 03's test vectors (fixture.bin from make_fixture.py), float64
# references and exact CPU twins at contexts of 1 to 100,000 tokens, window rows against single rows bit for bit,
# then us per layer for N = 1 and 8 rows.
add_executable(kern_qsa_tests qsa_tests.cu)
target_link_libraries(kern_qsa_tests PRIVATE fp4_kern_qsa fp4_kern_prod)
target_compile_options(kern_qsa_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_qsa_tests PRIVATE FP4_QSA_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixture.bin")
