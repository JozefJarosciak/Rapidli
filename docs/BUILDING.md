# Building the engine

The engine is `engine/bin/rapidli-engine` (`.exe` on Windows) with its libraries: a patched `llama` library, `ggml`
with its CUDA backend, and `mtmd` for vision. The built files are not in the repository. Build them, or take them from
a release.

Everything is built from one source: llama.cpp in Unsloth's fork, `unslothai/llama.cpp` at commit
`59f66204f52c1a69fdae7a90ae9d75de7a7b683d`, Unsloth's release
[`b12631-mix-acc0843`](https://github.com/unslothai/llama.cpp/releases/tag/b12631-mix-acc0843) of upstream b12631.
Unsloth publishes that source as a release download only (`llama.cpp-source-commit-59f6620….tar.gz`, sha256
`468127662ae8bdba4281c25ffe87e383a3db9b9e42f3179c7f3925db0e432d85`; the release's
`llama.cpp-source-b12631-mix-acc0843.tar.gz` is the same file): the commit is not in the fork's git history, so a
`git checkout` of it fails. The engine uses functions that only this fork has (`llama_batch_ext_*`, the MTP drafting
context) and two that Rapidli's patches add (`llama_fq_fork`, `llama_fq_set_sampling`), so mainline llama.cpp will
not build it as it is.

Until 23 Nov 2026 the engine was built on the fork's release `b12347-mix-241a0f3` (commit `c2cf5f98`). The move to
b12631 brought Inkling 2's looped layout (Unsloth's Inkling-2-Mini GGUFs did not load before: "key not found in model:
inkling2.d_rel"). The patches needed three changes for it: `patch_direct.py` (the recurrent-state input has a new
caller, Inkling 2's memory, and upstream clears the zero cell with `ggml_fill_inplace`), `patch_zzmoepin.py` (a comment
upstream added above its anchor) and `engine/cuda/patch_zmmvqrows.py` (the line for one token also names RDNA1).
`engine.cpp` built unchanged. On an RTX 4090 the new engine was faster with every model measured
(`tests/lane_speed.py 800`, three runs each): Qwen3.8-35B-A3B IQ3_M 1 / 8 / 32 lanes 175 / 818 / 1,625 -> 191 / 858 /
~1,700 tok/s, Ternary-Bonsai-2-27B Q2_0 80 / 485 / 1,180 -> 85 / 500 / 1,250.

## Linux

```
engine/build-linux.sh
```

It downloads that source (and checks its sha256), applies the patches in `engine/llama` and `engine/cuda`, builds llama.cpp with CUDA as shared
libraries (only `llama`, `ggml` and `mtmd`), compiles `engine.cpp` and puts everything into `engine/bin`. Needs curl,
cmake, a C++17 compiler, python3 and the CUDA toolkit (`nvcc` on the PATH or in `/usr/local/cuda/bin`; 12.8 or
newer for an RTX 50 card or gcc 14). Without `CUDA_ARCH` it builds for the card in the computer; for a build that
other computers will use, set `CUDA_ARCH="75;86;89;120"` (RTX 20 to RTX 50). The CUDA files
take most of the time: about 15 minutes on 20 cores.

`LLAMA_SRC=/path/to/tree` uses a source tree you already have instead of cloning. The script keeps the tree's original
files in `.orig`, patches a fresh copy of them at every run and copies over only the files that changed, so it can be
run again after a change to a patch without compiling everything once more.

A source tree an older version of the script downloaded (`engine/llama-src`, for b12347) is refused with a message:
remove it and run the script again. The patches it applies are the ones the Windows build below uses; the `engine/cuda`
ones go over the whole of `ggml` (PTQ1_0 changes ggml-base and ggml-cpu too), and a tree from the script of 0.9.2,
which kept only `ggml-cuda` in `.orig`, is taken on as it is.

Run on 19 Nov 2026 (b12347) under Ubuntu 22.04 in WSL 2 with g++ 11.4, CMake 3.22 and CUDA 12.6 on an RTX 4090: the engine
built, `start.sh` loaded Ternary-Bonsai-2-27B Q2_0 in 24 s and fitted its lanes, and `tests/lane_speed.py` measured
70 tokens a second on one lane and 1,231 with 32 lanes. A model file on a Windows drive (`/mnt/c/...`) loads very
slowly from WSL (a 16 GB model took more than four minutes): keep models on the Linux disk.

## Windows

Most Windows users do not build: the release download has `engine\bin` ready. Building it needs Visual Studio 2022
Build Tools (x64), the CUDA 13 toolkit, CMake and Ninja, Python with the `py` launcher and Git for Windows (for `sh`).
The scripts take llama.cpp's source, headers and vendor code, and the fork's prebuilt `ggml` and `mtmd`, from one
folder that `LLAMA_DIR` names: the source above, with the fork's Windows build of the same release in its
`build\bin\Release`. (An Unsloth Studio install, `%USERPROFILE%\.unsloth\llama.cpp`, the default, has that layout, but
only one of the same release works: with another one the patches stop at their first text check.) Nothing in that
folder is changed by the llama build.

```
rem the source and the fork's Windows build of the same release, checked (Windows' own tar.exe: Git's reads "C:" as a host)
set R=https://github.com/unslothai/llama.cpp/releases/download/b12631-mix-acc0843
curl -fLo llama-src.tar.gz %R%/llama.cpp-source-commit-59f66204f52c1a69fdae7a90ae9d75de7a7b683d.tar.gz
certutil -hashfile llama-src.tar.gz SHA256     must print 468127662ae8bdba4281c25ffe87e383a3db9b9e42f3179c7f3925db0e432d85
curl -fLo llama-win.zip %R%/app-b12631-mix-acc0843-windows-x64-cuda13-older.zip
certutil -hashfile llama-win.zip SHA256        must print dda2ac69d585959f22b1e8bf5486650c4c3fde9c85bec4bd22768ae3c3428289
mkdir C:\src\llama-src && %SystemRoot%\System32\tar.exe -xzf llama-src.tar.gz -C C:\src\llama-src --strip-components=1
mkdir C:\src\llama-src\build\bin\Release && %SystemRoot%\System32\tar.exe -xf llama-win.zip -C C:\src\llama-src\build\bin\Release
set LLAMA_DIR=C:\src\llama-src
```

Then, with `LLAMA_DIR` set:

```
sh engine/llama/rebuild.sh        a fresh copy of the fork's src, every patch in name order, build.bat,
                                  and the result installed as engine\bin\llama.dll
engine\llama\make_mtmd_lib.bat    the import library for mtmd.dll (vision) from its exports (copy the release's
                                  mtmd.dll into engine\bin first)
engine\src\build.bat              compiles engine.cpp and installs rapidli-engine.exe into engine\bin
                                  ("ENGINE BUILD OK"; delete engine\src\obj\httplib.obj after a change of release)
```

`rebuild.sh` was run on 19 Nov 2026 from the repository's files alone (a copy with no `lib`, `obj`, `bin` or `src`
folder): BUILD OK, a `llama.dll` of 3,316,736 bytes that exports `llama_fq_fork` and `llama_fq_set_sampling`. Two runs
give the same code byte for byte, so a change to a patch can be checked by comparing the libraries. On b12631 (23 Nov
2026): a `llama.dll` of 3,419,648 bytes, built in about 2 minutes.

`mtmd.dll` in `engine\bin` is the fork's own build. `ggml-cuda.dll` is built from the fork's source with the patches in
`engine/cuda`, and since 0.9.3 so are `ggml.dll`, `ggml-base.dll` and the `ggml-cpu-*.dll` variants:
`patch_zzptq1.py` adds PrismML's PTQ1_0 weight type to ggml-base and ggml-cpu as well as to the CUDA backend. The
patches change the source tree, so keep a copy of its `ggml` folder to run them again on:

```
set LLAMA_SRC=C:\src\llama-src
for %p in (engine\cuda\patch_*.py) do py -X utf8 %p     every patch once, in name order, on the fresh source
engine\cuda\build_cuda.bat configure  CUDA_ARCH chooses the cards to build for (default 75;86;89;120: RTX 20 to RTX 50)
cmake --build engine\cuda\out --target ggml ggml-base ggml-cpu-x64 ggml-cpu-sse42 ggml-cpu-sandybridge ggml-cpu-haswell ggml-cpu-skylakex ggml-cpu-icelake ggml-cpu-alderlake ggml-cpu-cannonlake ggml-cpu-cascadelake
```

`build_cuda.bat` finds CMake on the PATH or in Visual Studio (its "C++ CMake tools"), and needs Ninja on the PATH
(the `cmake --build` line needs the same: run it in the console `vcvars64.bat` set up). With CUDA 13.0 for 75;86;89;120
it took about 5 minutes on 24 threads for b12347 and 27 minutes for b12631 (more kernels, among them NVFP4's).

`llama.dll` must then be linked against these ggml libraries rather than the fork's: build it with
`set GGML_BIN=%CD%\engine\cuda\out\bin` before `rebuild.sh` (`build.bat` reads their exports from there). Copy
`ggml-cuda.dll`, `ggml.dll`, `ggml-base.dll` and the `ggml-cpu-*.dll` files from `engine\cuda\out\bin`, `llama.dll`
from `engine\llama\bin`, and `mtmd.dll` from `%LLAMA_DIR%\build\bin\Release` into `engine\bin`. Do not mix them with
the libraries of 0.9.2 or of the fork: the two disagree on `GGML_TYPE_COUNT` (144 against 67).

The CUDA libraries (cuBLAS) are not copied into `engine\bin` by the build: the engine then finds them through
`CUDA_PATH`, which the CUDA installer sets. A release adds them (see [A release](#a-release)).

## The patches

| Patch (`engine/llama`) | What it does |
|---|---|
| `patch_direct.py` | each lane's recurrent (gated-delta-net) state is read straight from the state cache instead of being gathered and scattered every pass |
| `patch_f16.py` | the recurrent state kept in 16-bit floats (half the bytes per lane) |
| `patch_i8.py` | the recurrent state kept as 8-bit codes (`LLAMA_RS_I8=1`; more lanes) |
| `patch_greedy.py` | one sampling operation for all lanes instead of a sampler chain per lane (`LLAMA_FAST_GREEDY=1`) |
| `patch_pin.py` | a new sequence takes the state cell with its own number (`LLAMA_RS_DIRECT=1`) |
| `patch_passlog.py` | a log line per pass (`LLAMA_PASS_LOG=<file>`), for finding where time goes |
| `patch_zfork.py` | `llama_fq_fork`: one sequence's state copied to many lanes (cell tags + recurrent rows); falls back to `llama_memory_seq_cp` for other memory types |
| `patch_zspec.py` | the 8-bit in-place state becomes a property of a context: the lanes keep it, the drafting context (with rollback snapshots) keeps a full or 16-bit state (`LLAMA_RS_SPEC_F16`) |
| `patch_zzconv.py` | qwen35: the convolution of a gated-delta-net layer comes right after its input in the graph, before the state is stored, so that ggml-cuda can fuse the three (same operations, another order) |
| `patch_zzidx.py` | `llama_fq_fork` also copies the indexer cache of a memory that has one (`llama_memory_hybrid_idx`: Qwen3.8-Flash-Next), so lanes forked from a parked prompt keep their pooled keys |
| `patch_zzmoelog.py` | the MoE cache's figures while it runs (`LLAMA_MOE_CACHE_LOG=<n>`), and `LLAMA_MOE_CACHE_MAX_BATCH`: passes of up to that many tokens use the cache (llama.cpp: 32) |
| `patch_zzi8more.py` | the 8-bit recurrent state (`patch_i8.py`) also for qwen35moe (Qwen3.6/3.8-35B-A3B), qwen4exp (Qwen3.8-Flash-Next) and qwen3next |
| `patch_zzmoepin.py` | the MoE cache's host experts are registered as pinned memory once per process (read only; `LLAMA_MOE_PIN=0` turns it off): misses are uploaded at ~23 instead of ~10 GB/s |
| `patch_zzzzgqa.py` | Inkling 2, one token per lane over the kv_rows lists: the 3 query heads that share a K/V head are the 3 queries of one attention, so each K/V head's cells (the shared prompt among them) are read once for the three. 83 lanes: 1,259 -> 1,331 tok/s with a short shared prompt, 783 -> 1,006 with a 2,400-token one (`LLAMA_REL_ROWS_NOGROUP=1`: as before) |
| `patch_ztopp.py` | `llama_fq_set_sampling_p`: a lane's sampling with top-p, put into the fourth number of the row's sampling parameters (0 = none); `llama_fq_set_sampling` sets it off. rapidli-engine looks the function up when it starts, so it also runs on a `llama.dll` without it (then top_p is accepted and not applied; `/stats` says `"top_p": false`). Needs `engine/cuda/patch_ztopp.py` |
| `patch_zzzrows.py` | Inkling 2: the lanes' attention over each sequence's own cells (kv_rows) with the relative-position bias in a per-head mask, instead of a bias over the whole shared cache; a prompt read whose cells are out of order takes the same path. 62 lanes of Inkling-2-Mini Q2_K_XL: 231 -> 888 tok/s (`LLAMA_REL_ROWS_DISABLE=1`: as before; needs `engine/cuda/patch_zrowsmask.py`) |
| `patch_zzzzzzqwen4.py` | the tokenizer of Qwen4 (`tokenizer.ggml.pre = "qwen4"`): the Qwen 3.5 pre-tokenizer with whole-word lookup before the merges, as later llama.cpp releases read it (b12631 stopped with "unknown pre-tokenizer type") |
| `patch_zzzzzptq1.py` | PrismML's PTQ1_0 weight type (ternary, groups of 128, type 143) in our copies of `ggml.h` and `llama.h` and in the model loader (its file type and name). Needs `engine/cuda/patch_zzptq1.py` |

| Patch (`engine/cuda`) | What it does |
|---|---|
| `patch_convfuse.py` | the gated-delta-net convolution, its silu and the store of its state as one kernel that never writes the joined input (same numbers; `GGML_CUDA_CONV_FUSE=0`: one by one) |
| `patch_f16.py` | the gated-delta-net kernel reads and writes a 16-bit state |
| `patch_zmmidslice.py` | a mixture of experts' products (MUL_MAT_ID) of 9 to 64 tokens on the vector kernel, 8 tokens at a time, when the tokens rarely share an expert (`GGML_CUDA_MMID_SLICE=0`: as before) |
| `patch_fwhtsigns.py` | the sign flip before a Hadamard-rotated matrix multiplication done inside the Hadamard kernel (same numbers; `GGML_CUDA_FWHT_SIGNS=0`: two kernels) |
| `patch_zfwhtq8.py` | the Hadamard kernel also writes its output as the q8_1 blocks the vector kernel reads, which then skips its own quantize kernel (same bytes; `GGML_CUDA_FWHT_Q8=0`: off) |
| `patch_zmmvqrows.py` | the vector kernel takes 4 rows of a Q2_0 matrix per block for 2 to 8 tokens (the same sums; 8 lanes 17 -> 15 ms) |
| `patch_i8.py` | the state stored as 8-bit codes and updated in place (experimental: it changes the answers) |
| `patch_memset.py` | the state of a starting lane is cleared in one go instead of with a wait per tensor (`GGML_CUDA_LAZY_MEMSET`) |
| `patch_mmq_wide.py` | matrix tiles of up to 160 columns for Q2_0, so a pass of up to 160 lanes unpacks each weight tile once (`GGML_CUDA_MMQ_NARROW=1`: at most 128) |
| `patch_mmvq_switch.py` | `GGML_CUDA_MMVQ_Q2_0=<n>`: up to which batch Q2_0 uses the vector kernel (default 8, as measured best) |
| `patch_optime.py` | a timer per operation (`GGML_CUDA_OPTIME`), for finding where a pass goes |
| `patch_sample.py` | one fused sampling kernel for all lanes' rows of logits |
| `patch_zrowsmask.py` | the kv_rows flash attention takes a mask with a head dimension (for `patch_zzzrows.py`; other models' masks have none) |
| `patch_zfuse2.py` | `ADD -> SCALE` and `TANH -> MUL` (plain F32 tensors of one shape) as one kernel each, the same arithmetic: ~290 fewer kernels in an Inkling 2 pass of one token, 12.0 -> 11.7 ms (`GGML_CUDA_DISABLE_RAPIDLI_FUSE2=1`: one by one) |
| `patch_zconcat.py` | a concat of non-contiguous tensors with a first dimension under 64 runs one thread per element (the same bytes): Inkling 2's block states and short-convolution histories, 124 lanes 1,196 -> 1,497 tok/s |
| `patch_zmmvf32.py` | an F32 matrix on up to 8 columns uses the matrix-vector kernel (MMVF) instead of the tiled `mul_mat_f` above 3 columns, on NVIDIA GPUs with tensor cores: Inkling 2's f32 router and loop controls, 4 lanes 18.3 -> 16.5 ms a pass, 8 lanes 22.1 -> 20.8 ms (`GGML_CUDA_MMVF_F32_MAX=3`: stock) |
| `patch_ztopp.py` | top-p in the fused sampling kernel: for a row that asks for it, the logit threshold that keeps `top_p` of the probability mass (before the temperature, after min-p) is found by 24 halvings of [max - 40, max], each a block sum over the row; the draw is the same Gumbel-max over the tokens at or above it. Rows without top-p (every row of an older `llama.dll`) sample exactly as before |
| `patch_zzptq1.py` | PrismML's PTQ1_0 (type 143, 1.75 bits a weight: 128 trits and one fp16 scale in 28 bytes), ported from PrismML's llama.cpp: ggml-base (type traits, row checks), ggml-cpu (dot product with Q8_0, generic and AVX2 / AVX-512 VNNI), ggml-cuda (`ptq1/`: the vector kernel for 1-8 tokens, the tile loader for prompts, get_rows, dequantize). Ternary-Bonsai-2.5-27B's PTQ1_0 file: 1.5 GB less of the card than its Q2_0, the same weights, a pass about 4% slower. Needs `build_cuda.bat configure` (a new template instance) |
| `patch_zmmvfsplit.py` | experiment, off unless `GGML_CUDA_MMVF_F32_SPLIT=1`: an F32 matrix on 9-16 columns runs MMVF on two slices of 8. Inkling 2 Q2_K_XL, 16 lanes: 28.9 -> 28.1 ms a pass; 24 lanes unaffected; not yet measured on other models |

(`engine/cuda/wip_zrowsdist.py` and `engine/llama/wip_zzzrowsdist.py` are an experiment, not applied: the Inkling
bias looked up in the kernel from a distance mask, so that all lanes can be one slice over the union of their cells.
It is correct, but only 8% faster with a 2,400-token shared prompt and 25% slower with a short one (83 lanes); see the
script's notes.)

## A release

A release download holds `engine/bin` for one platform. Put llama.cpp's `LICENSE` and `THIRD_PARTY_LICENSES.txt` next
to the binaries (see `THIRD_PARTY_NOTICES.md`). Pack it from a list, not the whole folder (which collects backups):
Windows: `rapidli-engine.exe`, `llama.dll`, `mtmd.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu-*.dll`,
`ggml-cuda.dll`; Linux: `rapidli-engine` and the `lib*.so*` files. Leave out the tools the engine does not use
(`llama-server`, `llama-bench`, `llama-quantize`, the `*-impl.dll` files) and any `*.bak*`.

Add the CUDA libraries of the toolkit the engine was built with, so that users need only the driver, and the
toolkit's `EULA.txt` as `LICENSE.cuda.txt`. Windows: `cublas64_13.dll` and `cublasLt64_13.dll` from
`%CUDA_PATH%\bin\x64` (the runtime is linked in; the engine's own folder comes first on its PATH). Linux:
`libcudart.so.12`, `libcublas.so.12` and `libcublasLt.so.12` (the versioned files, with these names as links) from
`/usr/local/cuda/lib64` (the engine's RUNPATH is `$ORIGIN`). Check with `ldd` (Linux) or by loading `ggml-cuda.dll`
with only `engine\bin` on the PATH that they come from the archive.
