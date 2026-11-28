"""Patch for our copy of llama.cpp (src/ and the headers include/llama.h, ggml/include/ggml.h), after the other patches
(hence the z's): PrismML's PTQ1_0 weight type (ternary, group 128, type id 143), which engine/cuda/patch_zzptq1.py adds
to ggml. Ternary-Bonsai-2.5-27B-PTQ1_0 stores general.file_type = 143 (PrismML's LLAMA_FTYPE_MOSTLY_PTQ1_0).

  ggml/include/ggml.h   GGML_TYPE_PTQ1_0 = 143, GGML_TYPE_COUNT 67 -> 144, GGML_FTYPE_MOSTLY_PTQ1_0 (as in llama-src)
  include/llama.h       LLAMA_FTYPE_MOSTLY_PTQ1_0 = 143
  src/llama-model-loader.cpp   its name, and the file type guessed from the tensors

The headers here are not copied again by rebuild.sh, so each file is patched once (marker RAPIDLI-PTQ1) and a file
already patched is left as it is.
  python patch_zzzzzptq1.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
MARK = "RAPIDLI-PTQ1"


def edit(rel, pairs):
    p = os.path.join(HERE, rel)
    s = open(p, encoding="utf8").read().replace(chr(13) + NL, NL)
    if MARK in s:
        print("already patched:", rel)
        return
    for a, b in pairs:
        assert s.count(a) == 1, (rel, s.count(a), a[:80])
        s = s.replace(a, b)
    assert MARK in s, rel
    open(p, "w", encoding="utf8", newline=NL).write(s)
    print("patched:", rel)


edit(os.path.join("ggml", "include", "ggml.h"), [
    ("        GGML_TYPE_COUNT   = 67,\n",
     "        GGML_TYPE_PTQ1_0   = 143, // RAPIDLI-PTQ1: PrismML's ternary, group 128 (the id its files store)\n"
     "        GGML_TYPE_COUNT   = 144,\n"),
    ("        GGML_FTYPE_MOSTLY_IQ1_XXXS = 42, // except 1d tensors\n",
     "        GGML_FTYPE_MOSTLY_IQ1_XXXS = 42, // except 1d tensors\n"
     "        GGML_FTYPE_MOSTLY_PTQ1_0   = 129, // except 1d tensors (PrismML's value)\n"),
])

edit(os.path.join("include", "llama.h"), [
    ("        LLAMA_FTYPE_MOSTLY_IQ1_XXXS      = 66, // except 1d tensors\n",
     "        LLAMA_FTYPE_MOSTLY_IQ1_XXXS      = 66, // except 1d tensors\n"
     "        LLAMA_FTYPE_MOSTLY_PTQ1_0        = 143, // except 1d tensors; RAPIDLI-PTQ1: PrismML's ternary, group 128 (its value)\n"),
])

edit(os.path.join("src", "llama-model-loader.cpp"), [
    ('        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;\n',
     '        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;\n'
     '        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary (group 128)"; break; // RAPIDLI-PTQ1\n'),
    ("            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;\n",
     "            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;\n"
     "            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;\n"),
])
