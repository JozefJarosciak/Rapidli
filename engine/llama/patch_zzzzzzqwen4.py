"""Patch for llama.dll: the tokenizer of Qwen4 (tokenizer.ggml.pre = "qwen4": unsloth/Qwen4-35B-A3B-GGUF, arch
qwen4exp, the architecture of Qwen3.8-Flash-Next that this release already runs). The release this engine is built on
(b12631) does not know the name and the model stopped loading with "unknown pre-tokenizer type: 'qwen4'" (12 Dec 2026).
Later releases (b13146) read it as the Qwen 3.5 pre-tokenizer with whole-word lookup before the merges (a word that is
itself a token is that token, as for Llama 3) and no cleaning of spaces; the same here.
  python patch_zzzzzzqwen4.py"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))


def edit(name, pairs=()):
    p = os.path.join(HERE, "src", name)
    s = open(p, encoding="utf8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (name, a[:60], s.count(a))
        s = s.replace(a, b)
    open(p, "w", encoding="utf8", newline="\n").write(s)


if 'tokenizer_pre == "qwen4"' not in open(os.path.join(HERE, "src", "llama-vocab.cpp"), encoding="utf8").read():
    edit("llama-vocab.cpp", [
        ("""                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
""",
         """                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
            } else if (
                    tokenizer_pre == "qwen4") {
                // Rapidli (patch_zzzzzzqwen4.py): Qwen4, as later releases read it
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;
"""),
    ])
    print("patch_zzzzzzqwen4: llama-vocab.cpp reads the qwen4 pre-tokenizer")
else:
    print("patch_zzzzzzqwen4: this source already reads the qwen4 pre-tokenizer")
