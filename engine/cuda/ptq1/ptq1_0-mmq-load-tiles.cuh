// RAPIDLI-PTQ1: MMQ tile loader for PrismML's PTQ1_0. Copied into ggml-cuda by engine/cuda/patch_zzptq1.py and included
// at the end of mmq-load-tiles.cuh. The trits are expanded to signed bytes {-1, 0, 1} in weight order, the block's
// scale is repeated for its four 32-weight sub-blocks: the tile is then a Q8_0 tile (as for Q1_0 and Q2_0) and the Q8_0
// vec_dot (dp4a or tensor cores) reads it.
//
// 8 threads per block, one source word each (lane 7 idles): lanes 0..3 take qs word g = lane, whose trit t is weights
// 16*t + 4*g .. + 3 (int 4*t + g of the tile row); lanes 4, 5 take qs[16..23] word g = lane - 4, whose trit t is weights
// 80 + 8*t + 4*g .. + 3 (int 20 + 2*t + g); lane 6 takes qh[0], qh[1] (weights 120 + 2*n + h, ints 30 and 31).
// The same 5-step trit walk on every lane (after PrismML's loader), so a warp does not diverge.
#pragma once

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_ptq1_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
    constexpr int row_stride = sram_stride;
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
    constexpr int row_stride = 2*MMQ_TILE_NE_K + 1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int blocks_per_iter   = MMQ_ITER_K / QK_PTQ1_0;
    constexpr int threads_per_block = 8;
    constexpr int threads_per_row   = blocks_per_iter * threads_per_block;
    constexpr int nrows             = warp_size / threads_per_row;
    static_assert(nrows >= 1 && warp_size % threads_per_row == 0, "PTQ1_0 loader: bad tile geometry");

    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / threads_per_block;
    const int lane = txi % threads_per_block;

    const bool qs_lane    = lane < 6;
    const int  dst_base   = lane < 4 ? lane : 16 + lane;   // lanes 4, 5 -> ints 20, 21
    const int  dst_stride = lane < 4 ? 4 : 2;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_ptq1_0 * bxi = (const block_ptq1_0 *) x + kbx0 + i*stride + kbx;
        int * row = x_qs + i*row_stride + kbx*(QK_PTQ1_0/4);

        const uint32_t packed = get_int_b4(bxi->qs, lane < 7 ? lane : 6); // word 6: qh[0], qh[1], d
        uint32_t v_lo = __byte_perm(packed, 0, 0x4140);                   // bytes 0, 1 in 16-bit lanes
        uint32_t v_hi = qs_lane ? __byte_perm(packed, 0, 0x4342) : v_lo;  // bytes 2, 3 (lane 6: 0, 1 again)

        int q[5];
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            q[t] = (int) ((__byte_perm(w_lo, w_hi, 0x7531) + 0x7F7F7F7Fu) ^ 0x80808080u); // digits {0,1,2} -> {-1,0,1}
            if (qs_lane) {
                row[dst_base + t*dst_stride] = q[t];
            }
        }
        if (lane == 6) {
            // q[n] = {qh0 trit n, qh1 trit n, qh0 trit n, qh1 trit n}; weights 120.. are qh0 n, qh1 n, qh0 n+1, qh1 n+1
            row[30] = __byte_perm(q[0], q[1], 0x5410);
            row[31] = __byte_perm(q[2], q[3], 0x5410);
        }
    }

    constexpr int scale_entries_per_block = QK_PTQ1_0 / QK8_1;
    constexpr int scale_entries_per_row   = blocks_per_iter * scale_entries_per_block;

    const int ksx         = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_ptq1_0 * bxi = (const block_ptq1_0 *) x + kbx0 + i*stride + scale_block;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                           + ksx] = bxi->d;
#else
        x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + ksx] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}
