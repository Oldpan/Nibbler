# fp4_kern_prod: the canonical matrix product of design A1 (K0 BF16, K3 NVFP4 in fragment order) for 1..32 rows,
# as a host launch (prod.h) and as a device building block for other kernel families (prod_core.cuh).
# --fmad=false: no device code may contract differently in two kernels (design A1, "Compiler").
find_package(CUDAToolkit REQUIRED)
add_library(fp4_kern_prod STATIC prod.cu layout.cpp k8.cu k8tma.cu mx8.cu sc5.cu w17_fp4.cu prod.h prod_core.cuh tile_core.cuh rows_core.cuh ptx.cuh k8.h k8_core.cuh mx8.h sc5.h w17_fp4.h)
target_link_libraries(fp4_kern_prod PUBLIC CUDA::cudart_static)
target_compile_options(fp4_kern_prod PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
