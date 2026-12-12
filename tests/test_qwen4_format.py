"""Qwen4's chat format and files, without an engine: its template is told from Qwen 3.x's, a prompt opens with its
reasoning-effort turn and its empty think block, the API's document does the same, other formats are as before, and a
projector kept one folder above a quantization's own folder is found.
usage: py tests/test_qwen4_format.py"""
import os, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import fan as F          # noqa: E402
import models            # noqa: E402
import plain as P        # noqa: E402

bad = []


def check(name, ok, got=""):
    print(("PASS " if ok else "FAIL ") + name + (f" | {got!r}"[:200] if not ok else ""))
    if not ok:
        bad.append(name)


# the lines of Qwen4's own template that the format is told by (unsloth/Qwen4-35B-A3B-GGUF, 12 Dec 2026)
Q4 = ("{%- set reasoning_effort = reasoning_effort | default(none) -%}\n{%- set enable_thinking = enable_thinking | default(none) -%}\n"
      "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n{{- '<|im_end|>\\n' -}}\n"
      "{{- '<|im_start|>assistant\\n' -}}{{- '<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}")
Q3 = "{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %} reasoning_effort"

check("Qwen4's template is its own kind", F.template_of(Q4) == ("qwen4", True), F.template_of(Q4))
check("Qwen 3.x's template stays chatml", F.template_of(Q3) == ("chatml", True), F.template_of(Q3))
check("Qwen4 offers the thinking levels", F.thinking_levels(Q4) == ["off", "low", "medium", "high"], F.thinking_levels(Q4))

F.set_template("qwen4", True)
head = F.chat_head("SYS") + "Q" + F.CHAT_TAIL
check("a prompt opens with the effort turn, then the system turn",
      head.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nQ"), head)
check("an answer without thinking opens with the empty block as Qwen4 writes it", head.endswith("<|im_start|>assistant\n<think></think>"), head)
check("no system text: the effort turn alone", F.system_block("") == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", F.system_block(""))
check("a thinking answer names its effort", F.system_block("X", "xhigh").startswith("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"), F.system_block("X", "xhigh"))
check("the page's levels as Qwen4's efforts", (F.Q4_LEVEL["low"], F.Q4_LEVEL["medium"], F.Q4_LEVEL["high"]) == ("low", "high", "xhigh"))
d = P.Doc()
d.add("system", "S"); d.add("user", "hi")
t = d.text + d.reply()
check("the API's document: effort turn first, once", t.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n")
      and t.count("Reasoning effort") == 1, t)
check("the API's document: the answer right after the empty block", t.endswith("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"), t)
d2 = P.Doc.from_state(d.state()); d2.add("assistant", "yo"); d2.add("user", "again")
check("a kept document does not repeat the effort turn", (d2.text + d2.reply()).count("Reasoning effort") == 1)

F.set_template("chatml", True)
head = F.chat_head("SYS") + "Q" + F.CHAT_TAIL
check("chatml as before", head == "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>" and F.system_block("") == "", head)
d = P.Doc(); d.add("user", "hi")
check("chatml document as before", d.text + d.reply() == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", d.text + d.reply())

# the projector of a repository that keeps each quantization in its own folder
with tempfile.TemporaryDirectory() as root:
    q = os.path.join(root, "UD-Q3_K_XL"); os.makedirs(q)
    other = os.path.join(root, "notes"); os.makedirs(other)
    for p in (os.path.join(root, "mmproj-F16.gguf"), os.path.join(q, "Model-UD-Q3_K_XL-00001-of-00002.gguf"), os.path.join(other, "Model-Q4_K_M.gguf")):
        open(p, "wb").close()
    got = models.projectors(os.path.join(q, "Model-UD-Q3_K_XL-00001-of-00002.gguf"))
    check("a projector above the quantization's folder is found", got == [os.path.join(root, "mmproj-F16.gguf")], got)
    got = models.projectors(os.path.join(other, "Model-Q4_K_M.gguf"))
    check("not from above a folder that is not the quantization's", got == [], got)
    open(os.path.join(q, "mmproj-Q8_0.gguf"), "wb").close()
    got = models.projectors(os.path.join(q, "Model-UD-Q3_K_XL-00001-of-00002.gguf"))
    check("a projector in the model's own folder comes first", got == [os.path.join(q, "mmproj-Q8_0.gguf")], got)

print("ALL PASS" if not bad else f"{len(bad)} FAILED: {bad}")
sys.exit(1 if bad else 0)
