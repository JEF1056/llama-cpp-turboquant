// Hand-maintained D=640 (GLM-4.7 Flash) instantiation; 192/576 live in *-f16-f16-*.cu.

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(640, 512, 4, 16, GGML_TYPE_F16, GGML_TYPE_F16);
