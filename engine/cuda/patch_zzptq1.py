"""Patch for ggml (llama-src: ggml-base, ggml-cpu, ggml-cuda), after the other patches here (hence the zz): PrismML's PTQ1_0
weight type, so Ternary-Bonsai-2.5-27B-PTQ1_0 loads and runs on the card.

PTQ1_0 (PrismML's fork, type id 143, "Prism-private ternary, group 128"): blocks of 128 weights in {-1, 0, 1} times one
fp16 scale, 28 bytes (1.75 bits a weight): qs[24] five base-3 trits a byte (TQ1_0's packing, 16 bytes then 8), qh[2]
four trits a byte, d. The id is the one PrismML's files store, so GGML_TYPE_COUNT goes from 67 to 144 (68..142 unused,
like the other gaps: their blck_size is 0 and gguf refuses them).

  ggml-base   type traits (dequantize_row_ptq1_0, quantize_row_ptq1_0_ref, as PrismML's), ftype, row validation
  ggml-cpu    from_float, vec_dot with Q8_0 (PrismML's generic one, and its AVX2 / AVX-512 VNNI one for x86), the op
              lists (get_rows for the token embeddings, which stay on the processor)
  ggml-cuda   MMVQ (1-8 tokens): ptq1/ptq1_0-vecdot.cuh, four threads a block like Q1_0 / Q2_0, branch-free trit decode;
              MMQ (9+ tokens, prompts): ptq1/ptq1_0-mmq-load-tiles.cuh expands the trits to a Q8_0 tile (tensor cores),
              the same tile shapes as Q1_0, and like Q2_0 the wide tiles (136-160) and 4 MMVQ rows a block for 2-8 tokens;
              get_rows, dequantize to f16/f32, supports_op.
Not ported: PrismML's planar q8_1 layouts and dedicated PTQ1_0 mat-vec kernels, the L2 prefetch hint, the fused
Hadamard-quantize for PTQ1_0 consumers (our own fused FWHT -> q8_1 of patch_zfwhtq8.py works for any MMVQ type).

Copies ptq1/*.cuh into ggml-cuda and ptq1/mmq-instance-ptq1_0.cu into ggml-cuda/template-instances (a new file there:
configure the build again, build_cuda.bat configure). Each file is patched once (marker RAPIDLI-PTQ1); a file already
patched is left as it is, so the script can run again.
  python patch_zzptq1.py"""
import io, os, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLAMA_SRC") or os.path.join(HERE, "..", "llama-src")
G = os.path.join(ROOT, "ggml")
MARK = "RAPIDLI-PTQ1"


def edit(rel, pairs, append=None):
    p = os.path.join(G, rel)
    s = io.open(p, encoding="utf8").read().replace("\r\n", "\n")
    if MARK in s:
        print("already patched:", rel)
        return
    for a, b, n in pairs:
        assert s.count(a) == n, (rel, s.count(a), n, a[:80])
        s = s.replace(a, b)
    if append:
        s = s.rstrip("\n") + "\n" + append
    assert MARK in s, rel
    io.open(p, "w", encoding="utf8", newline="\n").write(s)
    print("patched:", rel)


def after(a, add, n=1):
    return (a, a + add, n)


# ---------------------------------------------------------------------------------------------- ggml-base

edit("include/ggml.h", [
    ("        GGML_TYPE_COUNT   = 67,\n",
     "        GGML_TYPE_PTQ1_0   = 143, // RAPIDLI-PTQ1: PrismML's ternary, group 128 (the id its files store)\n"
     "        GGML_TYPE_COUNT   = 144,\n", 1),
    after("        GGML_FTYPE_MOSTLY_IQ1_XXXS = 42, // except 1d tensors\n",
          "        GGML_FTYPE_MOSTLY_PTQ1_0   = 129, // except 1d tensors (PrismML's value)\n"),
])

edit("src/ggml-common.h", [
    after("#define QI2_0 (QK2_0 / 32)\n#define QR2_0 1\n",
          "\n#define QI_PTQ1_0 (QK_PTQ1_0 / 32) // RAPIDLI-PTQ1\n#define QR_PTQ1_0 1\n"),
    after('static_assert(sizeof(block_q2_0) == sizeof(ggml_half) + QK2_0 / 4, "wrong q2_0 block size/padding");\n', """
// RAPIDLI-PTQ1: PrismML's PTQ1_0 (type 143): ternary at group size 128. TQ1_0's base-3 trit packing (5 trits a byte in
// qs, a chunk of 16 bytes then one of 8, then 4 trits a byte in qh), one fp16 scale per 128 weights: 28 bytes, 1.75 bpw.
#define QK_PTQ1_0 128
typedef struct {
    uint8_t qs[(QK_PTQ1_0 - 4*QK_PTQ1_0/64)/5]; // 24 B, 5 trits per byte -> 120 values
    uint8_t qh[QK_PTQ1_0/64];                   //  2 B, 4 trits per byte ->   8 values
    ggml_half d;                                // scale
} block_ptq1_0;
static_assert(sizeof(block_ptq1_0) == sizeof(ggml_half) + QK_PTQ1_0/64 + (QK_PTQ1_0 - 4*QK_PTQ1_0/64)/5, "wrong ptq1_0 block size/padding");
"""),
])

edit("src/ggml-quants.h", [
    after("GGML_API void quantize_row_q2_0_ref(const float * GGML_RESTRICT x, block_q2_0 * GGML_RESTRICT y, int64_t k);\n",
          "GGML_API void quantize_row_ptq1_0_ref(const float * GGML_RESTRICT x, block_ptq1_0 * GGML_RESTRICT y, int64_t k); // RAPIDLI-PTQ1\n"),
    after("GGML_API void dequantize_row_q2_0(const block_q2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n",
          "GGML_API void dequantize_row_ptq1_0(const block_ptq1_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"),
    after("GGML_API size_t quantize_q2_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n",
          "GGML_API size_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"),
])

PTQ1_QUANTS_C = r"""// ====================== PTQ1_0 (PrismML ternary, group 128) ====================== RAPIDLI-PTQ1
// From PrismML's fork (ggml-quants.c, 43f31f4). Base-3 trit packing identical to TQ1_0, but at block 128 so one fp16
// scale covers 128 weights. qs is 24 bytes, which TQ1_0's fixed 32-then-16 byte staging cannot cover, so the stages are
// generalised to 32/16/8 (here: one stage of 16 bytes, then one of 8).
static const size_t ptq1_0_stages[3] = {32, 16, 8};

void quantize_row_ptq1_0_ref(const float * GGML_RESTRICT x, block_ptq1_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_PTQ1_0 == 0);
    const int64_t nb = k / QK_PTQ1_0;

    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK_PTQ1_0; j++) {
            amax = fmaxf(amax, fabsf(x[j]));
        }

        const float d  = amax;
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_FP32_TO_FP16(d);

        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = ptq1_0_stages[s];
            for (; j + c <= sizeof(y->qs); j += c) {
                for (size_t m = 0; m < c; ++m) {
                    uint8_t q = 0;
                    for (size_t n = 0; n < 5; ++n) {
                        int xi = lroundf(x[m + n*c] * id) + 1; // -1, 0, 1 -> 0, 1, 2
                        q *= 3;
                        q += xi;
                    }
                    // ceiling division (243 == pow(3, 5))
                    q = ((uint16_t)q * 256 + (243 - 1)) / 243;
                    y[i].qs[j + m] = q;
                }
                x += 5*c;
            }
        }
        // 4 elements per byte
        for (size_t h = 0; h < sizeof(y->qh); ++h) {
            uint8_t q = 0;
            for (size_t m = 0; m < 4; ++m) {
                int xi = lroundf(x[h + m*sizeof(y->qh)] * id) + 1;
                q *= 3;
                q += xi;
            }
            // shift the first value to the most significant trit
            q *= 3;
            q = ((uint16_t)q * 256 + (243 - 1)) / 243;
            y[i].qh[h] = q;
        }
        x += 4*sizeof(y->qh);
    }
}

void dequantize_row_ptq1_0(const block_ptq1_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_PTQ1_0 == 0);
    const int64_t nb = k / QK_PTQ1_0;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);

        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = ptq1_0_stages[s];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < c; ++m) {
                        uint8_t q = x[i].qs[j + m] * pow3[n];
                        int16_t xi = ((uint16_t) q * 3) >> 8;
                        *y++ = (float) (xi - 1) * d;
                    }
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                uint8_t q = x[i].qh[h] * pow3[n];
                int16_t xi = ((uint16_t) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
        }
    }
}

size_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void)quant_weights; // ternary codes come from the weights themselves; an imatrix has no role
    const size_t row_size = ggml_row_size(GGML_TYPE_PTQ1_0, n_per_row);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_ptq1_0_ref(src, (block_ptq1_0 *)qrow, n_per_row);
        src  += n_per_row;
        qrow += row_size;
    }
    return nrow * row_size;
}

"""

edit("src/ggml-quants.c", [
    ("size_t quantize_q4_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {\n",
     PTQ1_QUANTS_C + "size_t quantize_q4_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {\n", 1),
    after("        case GGML_TYPE_Q2_0:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_q2_0, data, nb);\n            } break;\n",
          "        case GGML_TYPE_PTQ1_0:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_ptq1_0, data, nb);\n            } break;\n"),
])

edit("src/ggml.c", [
    after("""    [GGML_TYPE_Q2_0] = {
        .type_name                = "q2_0",
        .blck_size                = QK2_0,
        .type_size                = sizeof(block_q2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_0_ref,
    },
""", """    [GGML_TYPE_PTQ1_0] = { // RAPIDLI-PTQ1
        .type_name                = "ptq1_0",
        .blck_size                = QK_PTQ1_0,
        .type_size                = sizeof(block_ptq1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_ptq1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_ptq1_0_ref,
    },
"""),
    after("        case GGML_FTYPE_MOSTLY_Q2_0:          wtype = GGML_TYPE_Q2_0;  break;\n",
          "        case GGML_FTYPE_MOSTLY_PTQ1_0:        wtype = GGML_TYPE_PTQ1_0; break;\n"),
    after("        case GGML_TYPE_Q2_0:    result = quantize_q2_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n",
          "        case GGML_TYPE_PTQ1_0:  result = quantize_ptq1_0 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"),
])

# ---------------------------------------------------------------------------------------------- ggml-cpu

edit("src/ggml-cpu/ggml-cpu.c", [
    after("""    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
""", """    [GGML_TYPE_PTQ1_0] = { // RAPIDLI-PTQ1
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
"""),
])

edit("src/ggml-cpu/ops.cpp", [
    ("        case GGML_TYPE_Q1_0:\n", "        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1\n", 7),
])

edit("src/ggml-cpu/quants.h", [
    after("void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n",
          "void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k); // RAPIDLI-PTQ1\n"),
    after("void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n",
          "void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"),
    after("void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n",
          "void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"),
])

PTQ1_GENERIC_C = r"""// RAPIDLI-PTQ1: PTQ1_0 x Q8_0 (PrismML's generic one). The trits are stored base-3 interleaved rather than in element
// order, so decode a block into element order first using the same traversal as dequantize_row_ptq1_0. Four Q8_0
// blocks cover one 128-wide PTQ1_0 block.
void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        int8_t q[QK_PTQ1_0];
        int o = 0;

        size_t j = 0;
        for (size_t st = 0; st < 3; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = x[i].qs[j + m] * pow3[nn];
                        const int16_t xi = ((uint16_t) v * 3) >> 8;
                        q[o++] = (int8_t) (xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t v  = x[i].qh[h] * pow3[nn];
                const int16_t xi = ((uint16_t) v * 3) >> 8;
                q[o++] = (int8_t) (xi - 1);
            }
        }
        assert(o == QK_PTQ1_0);

        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;
            for (int b = 0; b < 32; ++b) {
                sumi_block += (int) q[k*32 + b] * (int) yb->qs[b];
            }
            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

"""

edit("src/ggml-cpu/quants.c", [
    after("void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n    quantize_row_q2_0_ref(x, y, k);\n}\n",
          "\nvoid quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { // RAPIDLI-PTQ1\n    quantize_row_ptq1_0_ref(x, y, k);\n}\n"),
    ("void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {\n",
     PTQ1_GENERIC_C + "void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {\n", 1),
])

PTQ1_X86_C = r"""
// RAPIDLI-PTQ1: PTQ1_0 x Q8_0, from PrismML's fork (arch/x86/quants.c, 43f31f4): the AVX-512 VNNI and AVX2 paths; the
// other x86 variants (SSE, AVX) use the generic one. Element order of a block (see dequantize_row_ptq1_0): trit nn of
// qs[0..15] -> 16*nn + m, trit nn of qs[16..23] -> 80 + 8*nn + m, trit nn of qh[h] -> 120 + 2*nn + h. Trit nn of byte
// b is ((b*3^nn mod 256)*3)>>8. Each 128-bit lane holds one source run times one power of 3, so the unpack needs one
// in-lane shuffle and no cross-lane permute. AVX-512: 64 weights (two q8_0 sub-blocks) per vector; AVX2: one q8_0
// sub-block per vector.
#if defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512DQ__)
// per-byte x*c mod 256, c is the same for both bytes of each 16-bit lane
static inline __m512i ptq1_0_mul_u8(__m512i x, __m512i c) {
    const __m512i lo = _mm512_mullo_epi16(x, c);
    const __m512i hi = _mm512_mullo_epi16(_mm512_and_si512(x, _mm512_set1_epi16((short) 0xFF00)), c);
    return _mm512_mask_blend_epi8(0xAAAAAAAAAAAAAAAAull, lo, hi);
}

// trit (3*v)>>8 in {0,1,2}: 1 from v >= 86, 2 from v >= 171
static inline __m512i ptq1_0_trit(__m512i v) {
    const __mmask64 m1 = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8(86));
    const __mmask64 m2 = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8((char) 171));
    return _mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(m1, _mm512_set1_epi8(1)), m2, _mm512_set1_epi8(2));
}
#elif defined(__AVX2__)
// per-byte x*c mod 256, c is the same for both bytes of each 16-bit lane
static inline __m256i ptq1_0_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short) 0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}

// trit (3*v)>>8 in {0,1,2}: unsigned v >= 86 and v >= 171 as signed compares of v ^ 0x80 (masks are -1)
static inline __m256i ptq1_0_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char) 0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}

// sum((t-1)*y) in 8 int32 lanes
static inline __m256i ptq1_0_dot(__m256i t, __m256i y) {
    const __m256i s16 = _mm256_sub_epi16(_mm256_maddubs_epi16(t, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}
#endif

void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

#if defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512DQ__)
    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    // powers of 3 per 16-bit lane: weights 0..63 (qs[0..15] x 1, 3, 9, 27)
    const __m512i c0 = _mm512_setr_epi32(
        0x00010001, 0x00010001, 0x00010001, 0x00010001, 0x00030003, 0x00030003, 0x00030003, 0x00030003,
        0x00090009, 0x00090009, 0x00090009, 0x00090009, 0x001B001B, 0x001B001B, 0x001B001B, 0x001B001B);
    // weights 64..127 (qs[0..15] x 81 | qs[16..23] x 1, 3 | x 9, 27 | x 81, qh x 1, 3, 9, 27)
    const __m512i c1 = _mm512_setr_epi32(
        0x00510051, 0x00510051, 0x00510051, 0x00510051, 0x00010001, 0x00010001, 0x00030003, 0x00030003,
        0x00090009, 0x00090009, 0x001B001B, 0x001B001B, 0x00510051, 0x00510051, 0x00030001, 0x001B0009);
    // source of weights 64..127: lane 0 = qs[0..15], lanes 1..3 = block bytes 12..27 (qs[16..23] at 4..11, qh at 12..13)
    const __m512i sh1 = _mm512_set_epi8(
        13, 12, 13, 12, 13, 12, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,
        11, 10,  9,  8,  7,  6,  5,  4, 11, 10,  9,  8,  7,  6,  5,  4,
        11, 10,  9,  8,  7,  6,  5,  4, 11, 10,  9,  8,  7,  6,  5,  4,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
    const __m512i ones = _mm512_set1_epi8(1);

    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t * GGML_RESTRICT xb = (const uint8_t *) &x[i];
        const __m128i a = _mm_loadu_si128((const __m128i *) xb);
        const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m512i s0 = _mm512_broadcast_i32x4(a);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(b), 0x000F, a), sh1);
        const __m512i t0 = ptq1_0_trit(ptq1_0_mul_u8(s0, c0));
        const __m512i t1 = ptq1_0_trit(ptq1_0_mul_u8(s1, c1));

        const block_q8_0 * GGML_RESTRICT yb = &y[4*i];
        const __m512i y0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[0].qs)),
                                              _mm256_loadu_si256((const __m256i *) yb[1].qs), 1);
        const __m512i y1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[2].qs)),
                                              _mm256_loadu_si256((const __m256i *) yb[3].qs), 1);
        // sum((t-1)*y) = sum(t*y) - sum(y), lanes 0..7 and 8..15 hold the two sub-blocks
        const __m512i p0 = _mm512_sub_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), t0, y0),
                                            _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, y0));
        const __m512i p1 = _mm512_sub_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), t1, y1),
                                            _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, y1));
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m512 sc0 = _mm512_insertf32x8(_mm512_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[0].d)), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[1].d)), 1);
        const __m512 sc1 = _mm512_insertf32x8(_mm512_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[2].d)), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[3].d)), 1);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), sc0, acc);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), sc1, acc);
    }
    *s = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    // powers of 3 per 16-bit lane, one vector per q8_0 sub-block (see the AVX-512 path for the layout)
    const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
    const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
    const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
    // sources of sub-blocks 2 and 3 (block bytes 12..27: qs[16..23] at 4..11, qh at 12..13)
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);

    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t * GGML_RESTRICT xb = (const uint8_t *) &x[i];
        const __m128i a = _mm_loadu_si128((const __m128i *) xb);
        const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m256i aa = _mm256_broadcastsi128_si256(a);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);

        const block_q8_0 * GGML_RESTRICT yb = &y[4*i];
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m256i p0 = ptq1_0_dot(ptq1_0_trit(ptq1_0_mul_u8(aa, c0)), _mm256_loadu_si256((const __m256i *) yb[0].qs));
        const __m256i p1 = ptq1_0_dot(ptq1_0_trit(ptq1_0_mul_u8(aa, c1)), _mm256_loadu_si256((const __m256i *) yb[1].qs));
        const __m256i p2 = ptq1_0_dot(ptq1_0_trit(ptq1_0_mul_u8(ab, c2)), _mm256_loadu_si256((const __m256i *) yb[2].qs));
        const __m256i p3 = ptq1_0_dot(ptq1_0_trit(ptq1_0_mul_u8(bb, c3)), _mm256_loadu_si256((const __m256i *) yb[3].qs));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[0].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[1].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[2].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(d0*GGML_CPU_FP16_TO_FP32(yb[3].d)), acc);
    }
    *s = hsum_float_8(acc);
#else
    UNUSED(nb);
    ggml_vec_dot_ptq1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}
"""

edit("src/ggml-cpu/arch/x86/quants.c", [
    after("    ggml_vec_dot_q2_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);\n#endif\n}\n", PTQ1_X86_C),
])

edit("src/ggml-cpu/arch-fallback.h", [], append="""
// RAPIDLI-PTQ1: PTQ1_0 x Q8_0 has its own vec_dot on x86 only (arch/x86/quants.c); everywhere else the generic one
#if defined(GGML_CPU_GENERIC) || !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
#define ggml_vec_dot_ptq1_0_q8_0_generic ggml_vec_dot_ptq1_0_q8_0
#endif
""")

# ---------------------------------------------------------------------------------------------- ggml-cuda

C = "src/ggml-cuda/"
for f in ("ptq1_0-vecdot.cuh", "ptq1_0-mmq-load-tiles.cuh"):
    shutil.copyfile(os.path.join(HERE, "ptq1", f), os.path.join(G, C + f))
shutil.copyfile(os.path.join(HERE, "ptq1", "mmq-instance-ptq1_0.cu"), os.path.join(G, C + "template-instances", "mmq-instance-ptq1_0.cu"))
print("copied: ptq1_0-vecdot.cuh, ptq1_0-mmq-load-tiles.cuh, template-instances/mmq-instance-ptq1_0.cu")

edit(C + "common.cuh", [
    after("""template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};
""", """
template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> { // RAPIDLI-PTQ1
    static constexpr int qk = QK_PTQ1_0;
    static constexpr int qr = QR_PTQ1_0;
    static constexpr int qi = QI_PTQ1_0;
    static constexpr int bs = sizeof(block_ptq1_0);
};
"""),
])

edit(C + "dequantize.cuh", [], append=r"""
// RAPIDLI-PTQ1: PrismML's PTQ1_0, one weight at a time (get_rows, dequantize to f16/f32). The trits follow the CPU
// codec: a 16-byte chunk of qs, then an 8-byte chunk, then qh at four trits per byte; t = (v*3)>>8 with v = (v*3)&0xFF.
static __device__ __forceinline__ int ptq1_0_trit(const block_ptq1_0 * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {                       // qs[0..15], chunk of 16
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {               // qs[16..23], chunk of 8
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {                            // qh[0..1], four trits per byte
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }

    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_ptq1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_ptq1_0 * x = (const block_ptq1_0 *) vx;

    const float d = x[ib].d;

    v.x = ptq1_0_trit(&x[ib], iqs + 0) * d;
    v.y = ptq1_0_trit(&x[ib], iqs + 1) * d;
}
""")

edit(C + "vecdotq.cuh", [], append='\n#include "ptq1_0-vecdot.cuh" // RAPIDLI-PTQ1\n')
edit(C + "mmq-load-tiles.cuh", [], append='\n#include "ptq1_0-mmq-load-tiles.cuh" // RAPIDLI-PTQ1\n')

edit(C + "mmvq.cu", [
    after("        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;\n",
          "        case GGML_TYPE_PTQ1_0:  return vec_dot_ptq1_0_q8_1; // RAPIDLI-PTQ1\n"),
    after("        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;\n",
          "        case GGML_TYPE_PTQ1_0:  return VDR_PTQ1_0_Q8_1_MMVQ;\n"),
    # 2 rows a block for one token, as Q1_0
    ("    switch (type) {\n        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_Q2_K:\n",
     "    switch (type) {\n        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_Q2_K:\n", 1),
    # 4 rows a block for 2 to 8 tokens, as Q2_0 (patch_zmmvqrows.py)
    ("return (type == GGML_TYPE_Q2_0 && table_id == MMVQ_PARAMETERS_GENERIC) ? 4 : 2;   // RAPIDLI-MMVQROWS",
     "return ((type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0) && table_id == MMVQ_PARAMETERS_GENERIC) ? 4 : 2;   // RAPIDLI-MMVQROWS", 1),
    ("        case GGML_TYPE_Q2_0:\n            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>\n",
     "        case GGML_TYPE_PTQ1_0:\n            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PTQ1_0>\n"
     "                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,\n"
     "                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,\n"
     "                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);\n"
     "            break;\n"
     "        case GGML_TYPE_Q2_0:\n            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>\n", 1),
])

edit(C + "mmq.cuh", [
    ("        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_Q2_0:\n            return MMQ_Q8_1_DS_LAYOUT_D4;\n",
     "        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_Q2_0:\n        case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1\n            return MMQ_Q8_1_DS_LAYOUT_D4;\n", 1),
    after("        case GGML_TYPE_Q2_0:    return MMQ_DP4A_TXS_Q8_0;\n",
          "        case GGML_TYPE_PTQ1_0:  return MMQ_DP4A_TXS_Q8_0;\n"),
    ("            case GGML_TYPE_Q2_0:\n                return ggml_cuda_mmq_util_funcs(\n                    VDR_Q2_0_Q8_1_MMQ,\n",
     "            case GGML_TYPE_PTQ1_0:\n                return ggml_cuda_mmq_util_funcs(\n                    VDR_PTQ1_0_Q8_1_MMQ,\n"
     "                    ggml_cuda_mmq_load_tiles_ptq1_0<type, J, fallback>,\n"
     "                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,\n"
     "                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);\n"
     "            case GGML_TYPE_Q2_0:\n                return ggml_cuda_mmq_util_funcs(\n                    VDR_Q2_0_Q8_1_MMQ,\n", 1),
    ("        case GGML_TYPE_Q2_0:\n            return ggml_cuda_mmq_util_funcs(\n                -1,\n                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,\n",
     "        case GGML_TYPE_PTQ1_0:\n            return ggml_cuda_mmq_util_funcs(\n                -1,\n"
     "                ggml_cuda_mmq_load_tiles_ptq1_0<type, J, fallback>,\n"
     "                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,\n"
     "                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);\n"
     "        case GGML_TYPE_Q2_0:\n            return ggml_cuda_mmq_util_funcs(\n                -1,\n                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,\n", 1),
    after("extern DECL_MMQ_CASE(GGML_TYPE_Q2_0);\n", "extern DECL_MMQ_CASE(GGML_TYPE_PTQ1_0);\n"),
    # the wide tiles of patch_mmq_wide.py
    ("if constexpr (type == GGML_TYPE_Q2_0 && !fallback)", "if constexpr ((type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0) && !fallback)", 4),
])

edit(C + "mmq.cu", [
    after("        case GGML_TYPE_Q2_0:\n            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);\n            break;\n",
          "        case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1\n            mul_mat_q_case<GGML_TYPE_PTQ1_0, GGML_PREC_Q8>(ctx, args, stream);\n            break;\n"),
    ("        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_Q2_0:\n        case GGML_TYPE_Q4_0:\n",
     "        case GGML_TYPE_Q1_0:\n        case GGML_TYPE_Q2_0:\n        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_Q4_0:\n", 1),
    ('const int J_max = (type == GGML_TYPE_Q2_0 && getenv("GGML_CUDA_MMQ_NARROW") == nullptr) ? 160 : 128;',
     'const int J_max = ((type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0) && getenv("GGML_CUDA_MMQ_NARROW") == nullptr) ? 160 : 128;', 1),
])

# MMQ configurations: PTQ1_0 gets Q1_0's tiles (the same Q8_0 tile, 128 weights a block) on every architecture, and on
# Ampere/Ada also Q2_0's wide ones of patch_mmq_wide.py
cfg_dir = os.path.join(G, C)
for f in sorted(os.listdir(cfg_dir)):
    if not (f.startswith("mmq-config-") and f.endswith(".cuh")):
        continue
    p = os.path.join(cfg_dir, f)
    s = io.open(p, encoding="utf8").read().replace("\r\n", "\n")
    if MARK in s:
        print("already patched:", C + f)
        continue
    lines = s.split("\n")
    q1 = [i for i, l in enumerate(lines) if "CASE(GGML_TYPE_Q1_0," in l]
    if not q1:
        print("no Q1_0 tiles, left as it is:", C + f)
        continue
    assert q1 == list(range(q1[0], q1[-1] + 1)), f
    new = [lines[i].replace("CASE(GGML_TYPE_Q1_0,", "CASE(GGML_TYPE_PTQ1_0,") for i in q1]
    wide = [l.replace("CASE(GGML_TYPE_Q2_0,", "CASE(GGML_TYPE_PTQ1_0,") for l in lines if "CASE(GGML_TYPE_Q2_0," in l and "RAPIDLI-WIDE" in l]
    if f == "mmq-config-ampere.cuh":
        assert len(wide) == 4, "patch_mmq_wide.py first"
        new += wide
    new[0] += "   // RAPIDLI-PTQ1"
    lines[q1[-1] + 1:q1[-1] + 1] = new
    io.open(p, "w", encoding="utf8", newline="\n").write("\n".join(lines))
    print("patched:", C + f, len(new), "tiles")

edit(C + "convert.cu", [
    after("        case GGML_TYPE_Q2_0:\n            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;\n",
          "        case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1\n            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;\n", 3),
    after("        case GGML_TYPE_Q2_0:\n            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;\n",
          "        case GGML_TYPE_PTQ1_0:\n            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;\n", 3),
])

edit(C + "getrows.cu", [
    after("""        case GGML_TYPE_Q2_0:
            get_rows_cuda_q<QK2_0, QR2_0, dequantize_q2_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
""", """        case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1
            get_rows_cuda_q<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
"""),
])

edit(C + "ggml-cuda.cu", [
    # supports_op: MUL_MAT / MUL_MAT_ID and GET_ROWS
    ("                    case GGML_TYPE_Q1_0:\n", "                    case GGML_TYPE_Q1_0:\n                    case GGML_TYPE_PTQ1_0: // RAPIDLI-PTQ1\n", 2),
])

print("PTQ1_0 patched in", os.path.abspath(G))
