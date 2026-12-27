# Third-Party Notices

This project contains code adapted from third-party open-source software.
The original copyright notices and license terms are reproduced below.

## exllamav3 1.7.0

- **Project:** exllamav3 (`exllamav3_ext`)
- **Version:** 1.7.0+cu128.torch2.10.0
- **Copyright:** Copyright (c) 2025 Turboderp
- **License:** MIT
- **Source:** https://github.com/turboderp-org/exllamav3

Adapted patterns (re-implemented for the standalone zero-dependency
`t-rex-engine` runtime; no PyTorch/libtorch bindings, `comp_units/` matrix
plumbing, `mul1` quantization format, or ROCm backend are included):

1. **CPU MoE thread pool, wide int8 row splitting and streaming GEMV**
   (reference: `exllamav3_ext/cpu/moe_mul1.cpp`).
   `src/cpu/moe_pool.*` adapts the persistent worker pool
   (Windows `WaitOnAddress`/`WakeByAddressAll`, Linux futex wake),
   high/low int8 "wide" row preparation (`WIDE_LEVELS = 127 * 128`) with
   `prepare_rows`/`fold_rows`, and the k-major streaming GEMV structure.
   The weight decode is retargeted to the `NCQ-v2-CPTC16` 16x16 codebook
   (`cptc_xor128`, `c_CPTC_T128_I8` antisymmetry) instead of `mul1`.

2. **Zero-SM-occupancy GPU/CPU flag handoff** (reference:
   `exllamav3_ext/cpu/moe_handoff.cu`).
   `src/kernels/moe_handoff.*` adapts `MemOps` dynamic resolution of
   `cuStreamWaitValue32_v2`/`cuStreamWriteValue32_v2` from `nvcuda.dll` /
   `libcuda.so.1`, plus `moe_flag_write_kernel`/`moe_flag_wait_kernel`
   fallbacks with exponential `__nanosleep` and an abort flag.

3. **Pipelined `cp.async` 16x16 MMA tile loop and cooperative multi-expert
   MoE patterns** (reference: `quant/exl3_gemm_inner.cuh`,
   `quant/exl3_gemm_kernel.cuh`, `quant/exl3_moe_coop_dp4a.cu`,
   `quant/exl3_moe_coop_kernel.cuh`).
   The multi-stage `cp.async` shared-memory pipeline and `mma.m16n8k16` /
   `mma.m16n8k32` tile structure are adapted into the engine's Tensor-Core
   prefill kernels and grouped CPTC16 MoE kernels
   (`src/kernels/df11_int8_ops.cu`, `cptc16_moe_ops.cu`,
   `ptx.cuh`).

4. **Warp `H128` Hadamard helpers** (reference:
   `quant/hadamard_inner.cuh`).
   `src/kernels/hadamard.cuh` adapts `shuffle_had_f4x32`,
   `shuffle_had_f2x32`, `shuffle_had_h2x32` and `had_hf_r_128_inner`
   (packed `uint64_t` `__shfl_xor_sync` plus branchless sign-bit XOR).

5. **Multi-architecture PTX and codebook portability** (reference:
   `ptx.cuh`, `quant/codebook.cuh`).
   `src/kernels/ptx.cuh` adapts the FP16 `m16n8k16` MMA with the
   `sm_75` two-`m16n8k8` fallback; `src/kernels/codebook.cuh`
   follows the plain `x * w` multiply and `__dp4a` byte-sum guidance
   (no inline `mad.lo`, no `vabsdiff4`) for modern CUDA on Ampere through
   Blackwell.

### MIT License

```text
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## JSON for Modern C++ (`nlohmann/json`) 3.12.0

- **Project:** nlohmann/json (`src/third_party/json.hpp`)
- **Version:** 3.12.0
- **Copyright:** Copyright (c) 2013-2025 Niels Lohmann (https://nlohmann.me)
- **License:** MIT
- **Source:** https://github.com/nlohmann/json

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
