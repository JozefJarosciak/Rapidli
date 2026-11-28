// RAPIDLI-PTQ1: PrismML's PTQ1_0 (ternary, one fp16 scale per 128 weights) times q8_1, for the vector kernel (MMVQ).
// Copied into ggml-cuda by engine/cuda/patch_zzptq1.py and included at the end of vecdotq.cuh.
//
// Block (28 bytes, 7 words): qs[24] five trits a byte, qh[2] four trits a byte, d. The trits are base-3 interleaved
// (see dequantize_row_ptq1_0): weight 16*t + m is trit t of qs[m] (m < 16), weight 80 + 8*t + m is trit t of qs[16 + m]
// (m < 8), weight 120 + 2*n + h is trit n of qh[h]. Trit t of byte b is ((b*3^t mod 256)*3) >> 8, a digit in {0,1,2}.
//
// qi = 4, vdr = 1: four threads share a block, thread iqs takes the 32 weights of q8_1 block iqs, like Q1_0 / Q2_0, so the
// q8_1 loads have the same pattern as theirs. Each word of 4 weights comes from one source word of the block and one
// power of 3 (two for the qh words); both are picked per sub-block with selects, so the four threads never diverge.
#pragma once

#define VDR_PTQ1_0_Q8_1_MMVQ 1  // one 32-weight sub-block (one q8_1 block) per call
#define VDR_PTQ1_0_Q8_1_MMQ  2  // expanded to signed bytes in the MMQ tile loader

// 4 digits of one source word -> 4 signed weights {-1, 0, 1} as bytes.
// v_lo/v_hi hold bytes 0,1 / 2,3 (sel_hi 0x4342) of src in the low bytes of 16-bit lanes; for the qh word both take
// bytes 0,1 (sel_hi 0x4140) with two different powers, giving trits n and n + 1 of qh[0] and qh[1].
static __device__ __forceinline__ int ptq1_0_digits4(const uint32_t src, const uint32_t sel_hi, const uint32_t p_lo, const uint32_t p_hi) {
    const uint32_t v_lo = __byte_perm(src, 0, 0x4140);
    const uint32_t v_hi = __byte_perm(src, 0, sel_hi);
    const uint32_t w_lo = ((v_lo * p_lo) & 0x00FF00FFu) * 3u;   // 255*81 < 2^16: no carry between the lanes
    const uint32_t w_hi = ((v_hi * p_hi) & 0x00FF00FFu) * 3u;
    const uint32_t dg   = __byte_perm(w_lo, w_hi, 0x7531);      // the digits are in bytes 1 and 3 of each
    return (int) ((dg + 0x7F7F7F7Fu) ^ 0x80808080u);            // {0,1,2} -> {-1,0,1}, no carry between bytes
}

static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const int * bw = (const int *) ((const block_ptq1_0 *) vbq + kbx); // 28-byte blocks: 4-byte aligned
    const uint32_t q0 = bw[0], q1 = bw[1], q2 = bw[2], q3 = bw[3], q4 = bw[4], q5 = bw[5], q6 = bw[6];

    const int  k  = iqs;      // sub-block 0..3: weights 32*k .. 32*k + 31
    const bool k2 = k >= 2;
    const bool k3 = k == 3;
    const int  sh = 8*k;      // byte k of the power tables below

    // powers of 3 per output word w (byte k = sub-block k):
    //   k = 0: t = 0 0 0 0 1 1 1 1      sources q0 q1 q2 q3 q0 q1 q2 q3
    //   k = 1: t = 2 2 2 2 3 3 3 3      sources q0 q1 q2 q3 q0 q1 q2 q3
    //   k = 2: t = 4 4 4 4 0 0 1 1      sources q0 q1 q2 q3 q4 q5 q4 q5
    //   k = 3: t = 2 2 3 3 4 4 qh qh    sources q4 q5 q4 q5 q4 q5 q6 q6 (qh: trits 0,1 then 2,3)
#define PTQ1_P(c) (((c) >> sh) & 0xFFu)
    const uint32_t sel6 = k3 ? 0x4140u : 0x4342u;

    const int * u = (const int *) bq8_1[k].qs;

    int sumi = 0;
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q4 : q0, 0x4342u, PTQ1_P(0x09510901u), PTQ1_P(0x09510901u)), u[0], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q5 : q1, 0x4342u, PTQ1_P(0x09510901u), PTQ1_P(0x09510901u)), u[1], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q4 : q2, 0x4342u, PTQ1_P(0x1B510901u), PTQ1_P(0x1B510901u)), u[2], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q5 : q3, 0x4342u, PTQ1_P(0x1B510901u), PTQ1_P(0x1B510901u)), u[3], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k2 ? q4 : q0, 0x4342u, PTQ1_P(0x51011B03u), PTQ1_P(0x51011B03u)), u[4], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k2 ? q5 : q1, 0x4342u, PTQ1_P(0x51011B03u), PTQ1_P(0x51011B03u)), u[5], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q6 : (k2 ? q4 : q2), sel6, PTQ1_P(0x01031B03u), PTQ1_P(0x03031B03u)), u[6], sumi);
    sumi = ggml_cuda_dp4a(ptq1_0_digits4(k3 ? q6 : (k2 ? q5 : q3), sel6, PTQ1_P(0x09031B03u), PTQ1_P(0x1B031B03u)), u[7], sumi);
#undef PTQ1_P

    const float d = __half2float(__ushort_as_half((unsigned short) (q6 >> 16)));
    return d * __low2float(bq8_1[k].ds) * sumi;
}
