# Third-Party Notices and Attribution

This directory (`wave7/cptc-accel/`) is a study-only, isolated offline encoder package for
Local Inference Lab's Wave 6B CPTC comparison. It does not modify any installed package or
ongoing pilot directory.

## 1. ExLlamaV3 1.6.8 (MIT License)

The fused LUT-based Viterbi CUDA kernels in `csrc/kernels_exl3_lut.cu` (`quantize_tiles_lut_generic_impl`
and `quantize_tiles_lut_optimized_impl`), the thread/occupancy geometry helpers, and the dynamic
`nvcuda.dll` CUDA Driver API loader pattern in `csrc/cptc_viterbi_host.cpp` are adapted from
ExLlamaV3 1.6.8 (`exllamav3_ext/quant/quantize_tiles_kernel.cuh`,
`exllamav3_ext/quant/quantize_tiles_optimized.cuh`, `exllamav3_ext/quant/quantize.cu`, and
`exllamav3_ext/cuda_drv.cpp`), modified to accept an explicit caller-supplied 65,536-entry FP16 LUT
on every path (forward step 0, forward steps 1..L-1, register preload, and backward reconstruction)
without any global codebook-ID cache.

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

## 2. ModelCloud GPTQModel (Apache License 2.0)

The benchmark comparison kernel `cptc_gptq_cached_impl` in `csrc/kernels_exl3_lut.cu`
(corresponding to the non-parity, non-exact `Cached=true` path of `encode_kernel<Bits, true, false, false>`)
is ported for offline benchmark comparison from:

- Repository: `https://github.com/ModelCloud/GPTQModel`
- Commit: `adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4`
- File: `gptqmodel_ext/cptc/cptc_kernels.cu`
- SPDX-FileCopyrightText: `2026 ModelCloud.ai`
- SPDX-License-Identifier: `Apache-2.0`

The CPTC L=16 trellis coefficients and default Q=6, L=16 Gaussian E2M5 tables referenced via
`wave7/tools/cptc_lib.py` originate from `gptqmodel/quantization/cptc.py` at the same commit
(Apache-2.0), following arXiv:2611.22019.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files
except in compliance with the License. You may obtain a copy of the License at:
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the
License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the License for the specific language governing permissions
and limitations under the License.
