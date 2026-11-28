# Rapidli: Rapid Local Inference

**A local AI chat that writes one answer with up to 248 lanes at once, on your own NVIDIA graphics card.**

Rapidli plans an answer first, then writes every part of it side by side in the same pass over the model. A long
article, a module of 32 functions or a page of 64 animations comes back several times faster than one stream of tokens
could write it, from the same model file you already have.

### Watch the 1-minute demo

https://github.com/user-attachments/assets/08ff6784-08fd-47d6-8cf0-544aa5170138

<sub>Real time unless marked as a time-lapse, one RTX 4090: long articles, a 62 GB model on a 24 GB card, 64 animations, 12 artworks and 12 games, each from one prompt.</sub>

![Rapidli writing a long article on 157 lanes at 2,334 tokens a second](docs/images/35b-158-lanes.jpg)
<sub>Real time, one RTX 4090. Qwen3.8-35B-A3B (15 GB) writes a 24,747-token article in 17.6 s: 158 lanes, an engine-measured peak of 2,353 tokens a second.</sub>

| **2,353 tok/s** | **5,024 tok/s** | **1,116 tok/s** | **474 tok/s** |
|:---:|:---:|:---:|:---:|
| a 35B model, 158 lanes, one long article | a 2B model, peak second | [Inkling 2 Mini](#inkling-2), 83 lanes, one long article | a **62 GB** model on a **24 GB** card: the rest sits in system RAM |

Every figure on this page is Rapidli's own measurement. The engine times its own passes, and the live meter, the
figure under each answer and the Top 10 all show that same number. These are tokens per second for all lanes together
writing **one** answer. One lane alone writes about 45 to 220 tokens a second on the same card, depending on the model and on drafting.

---

## Contents

1. [How it differs](#how-it-differs)
2. [How it works](#how-it-works)
   - [The parts](#the-parts)
3. [Who it is for](#who-it-is-for)
4. [Screenshots](#screenshots)
   - [Speed](#speed)
   - [What it makes](#what-it-makes)
5. [Inkling 2](#inkling-2)
6. [What you need](#what-you-need)
7. [Install](#install)
   - [Windows](#windows)
   - [Linux](#linux)
   - [macOS (help wanted)](#macos-help-wanted)
8. [First start](#first-start)
9. [Features](#features)
10. [The API](#the-api)
    - [For programs that send many related requests](#for-programs-that-send-many-related-requests)
11. [Tested on](#tested-on)
12. [Limits](#limits)
13. [Trouble](#trouble)
14. [Contributing](#contributing)
15. [Licence](#licence)

## How it differs

Most local chat apps write an answer one token after another. Their "parallel" settings serve several *separate*
requests at once, so a single long answer still comes out at the speed of a single stream. Rapidli works differently:

| | A typical local chat app | Rapidli |
|---|---|---|
| **One long answer** | one stream, one token per pass | planned once, then written by many lanes in the same pass (the weights are read once for all of them) |
| **How many lanes** | a number you set by hand | measured on load: it fits as many lanes as your card holds, checks nothing spilled into system memory, and fits again when other programs take or free graphics memory |
| **Models larger than the card** | a dense model gets layers moved to the processor (slow); a mixture-of-experts model gets its experts computed on the processor | a mixture-of-experts model keeps its most-used experts cached **on the card**; the rest sit in pinned system RAM and are copied over when needed |
| **Short answers** | one token per pass | drafted several tokens ahead (by the model's own MTP head, or by copying from the text) and checked in one pass |
| **The speed you see** | an estimate | timed by the engine itself, per second, shown live |
| **Your models** | its own model library | finds the GGUF files you already downloaded with LM Studio, Ollama, Jan, GPT4All, llama.cpp or the Hugging Face cache |
| **Code it writes** | one file, written top to bottom | a page of 12 to 64 functions writes every function on its own lanes, checks each in a headless browser and keeps the version that works; the result runs beside the chat |

The engine is a small C++ server on top of [llama.cpp](https://github.com/ggml-org/llama.cpp) (Unsloth's fork) with
Rapidli's own patches to its CUDA kernels and memory. The app is plain Python (standard library only) and one web
page. Everything runs on your computer.

## How it works

![How an answer is written: read once, planned by one lane, every paragraph on a lane of its own, joined; one pass of the graphics card serves every lane](app/web/about-speed.svg)

The same picture is in the app under **About**. A long answer goes through four steps:

1. **Read once.** Your question and the conversation are read once and parked in the engine. Every lane starts from a
   copy of that state, so no lane reads the prompt again.
2. **Plan.** One lane writes a brief answer and an outline, then the points of each part.
3. **Write.** Every paragraph (or function, scene, table) gets a lane of its own, and all of them are written in the
   same passes. Reading the weights is the slow part of a pass, and every lane shares it.
4. **Join.** The parts are put in order, repeated points are dropped, and the answer is saved with the chat.

A short answer is one lane, drafted a few tokens ahead (by the model's MTP head, or by copying from the text) and
checked in one pass.

### The parts

```mermaid
flowchart TB
    UI["<b>Web page</b><br/>chat · loom · engine panel · Run"]
    API["<b>Your tools</b><br/>OpenAI-style API"]
    APP["<b>Rapidli app</b> · Python<br/>route: one lane or a plan<br/>plan · a lane per part · join<br/>code lanes · look-ups · fitting"]
    ENG["<b>Engine</b> · C++ on llama.cpp<br/>one pass for many lanes<br/>parked states · drafting"]
    GPU[("<b>NVIDIA card</b><br/>weights · lane caches · expert cache")]
    RAM[("<b>PC memory</b><br/>experts that do not fit the card")]
    ZIM[("<b>Offline Wikipedia</b><br/>Kiwix .zim files")]
    NET(["<b>Internet, only when asked</b><br/>web search · Hugging Face"])

    UI <--> APP
    API <--> APP
    APP <-->|HTTP on 127.0.0.1| ENG
    APP --> ZIM
    APP -.-> NET
    ENG <--> GPU
    RAM -.->|copied when needed| GPU
```

| Part | Where | What it does |
|---|---|---|
| Web page | `app/web/index.html` | The chat, the loom (one bar per lane), the engine panel, Settings, Run (code in a sandbox beside the chat) |
| Server | `app/rapidli.py` | Serves the page and the API, keeps the chats, decides how an answer is written, starts and watches the engine |
| Answers | `app/fan.py`, `app/sizing.py`, `app/lint.py` | The length from your words, the plan, a lane for every part, the join and the tidy-up |
| Code | `app/codelanes.py`, `app/pagelanes.py`, `app/codecheck.py`, `app/smoke.py` | Many functions or a whole page on many lanes: candidates side by side, compiled or run in a headless browser, the working one kept |
| Fitting | `app/fit.py`, `app/system.py` | Measures what a lane costs, starts as many as fit, refits when other programs take or free the card |
| Models | `app/models.py`, `app/downloads.py`, `app/fetch.py` | Finds GGUF files from other apps; Get models searches Hugging Face and downloads over several connections |
| Look-ups | `app/kiwix.py`, `app/search.py` | Offline Wikipedia (Kiwix) and web search, read and cited |
| Engine | `engine/src`, `engine/llama`, `engine/cuda` | A C++ server on llama.cpp (Unsloth's fork): many lanes in one pass, parked states, drafting, experts in RAM; Rapidli's patches to llama.cpp and its CUDA kernels ([docs/BUILDING.md](docs/BUILDING.md)) |

## Who it is for

- **People with a gaming or workstation NVIDIA card** who want long answers, articles, reports and stories in seconds,
  privately, without a subscription.
- **Developers** who want a fast local model behind an OpenAI-compatible API, or who generate code and pages in bulk.
- **Owners of a big mixture-of-experts model that doesn't fit their card**, but whose computer has enough RAM.
- **Anyone curious about parallel decoding**: the engine, its patches and every measurement are in this repository.

## Screenshots

### Speed

| | |
|---|---|
| ![A 2B model peaking at 4,775 tok/s on screen, 5,024 at its best second](docs/images/2b-peak.jpg) | ![A 62 GB model on a 24 GB card writing 32 functions at 467 tok/s](docs/images/flash-62gb.jpg) |
| **A small model:** Ternary-Bonsai-2-2B (0.5 GB). 248 lanes fit, and the best second reached **5,024 tok/s**. | **A model larger than the card:** Qwen3.8-Flash-Next (61.9 GB) on 24 GB of graphics memory and 64 GB of RAM. A 32-function Python module in 22.7 s, 32 of 32 pass the check, peak **474 tok/s**. |
| ![Top 10: fastest best seconds](docs/images/top10-peak.jpg) | ![Top 10: fastest whole answers](docs/images/top10-tokens.jpg) |
| **Settings › Top 10, best second.** It keeps the record answers with their question and settings; a click asks again. | **Top 10, over the whole answer.** Long articles of 14,000 to 23,000 tokens, averaged from the first token to the last. |

### What it makes

| | |
|---|---|
| ![64 animated effects written in one answer, running beside the chat](docs/images/run-64-effects.jpg) | ![The 64 effects full screen](docs/images/effects-full.jpg) |
| **One prompt, 64 animated effects.** 1,813 lines of HTML in 64 s on 66 lanes, with every function checked. **Run** shows it beside the conversation, with its console and an "Ask to fix". | Full screen. 57 of the 64 effects passed the check; the rest are shown as they are. |
| ![12 arcade games being written on 61 lanes](docs/images/arcade-lanes.jpg) | ![The 12 arcade games, playable](docs/images/arcade-games.jpg) |
| **12 playable mini-games**, several candidates per game written side by side. The loom shows every lane. | The result: one HTML file, playable in the app. |
| ![A Mermaid diagram drawn in the chat](docs/images/diagram.jpg) | ![A generative art gallery](docs/images/art-gallery.jpg) |
| **Diagrams:** Mermaid charts drawn in the answer; open them full screen to drag and zoom. | **A generative art gallery:** 12 algorithms written in 19 s. |
| ![Get models: search Hugging Face, see what fits](docs/images/get-models.jpg) | ![Offline Wikipedia](docs/images/offline-wikipedia.jpg) |
| **Get models:** search Hugging Face, see each file's size and whether it fits your card, and download over several connections. | **Offline Wikipedia:** 400,000 articles (1 GB) are offered on the first start and looked up before the web. |

## Inkling 2

Rapidli runs **Inkling 2 Mini**, the mixture-of-experts model from Thinking Machines Lab, in
[Unsloth's GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). Inkling's layers are *looped*: 24 blocks are
stored and 48 run, with attention in every one of them. Rapidli writes one Inkling answer on up to 108 lanes at once.

![Inkling-2-Mini writing a long article on 83 lanes at 1,116 tokens a second](docs/images/inkling-peak.jpg)
<sub>Real time, one RTX 4090. Inkling-2-Mini UD-Q2_K_XL (9.1 GB) writes a Longest article about the history of aviation: 83 of 108 lanes at once, peak 1,116 tokens a second; the whole article, 7,077 tokens, in 16.7 s.</sub>

**Results** (RTX 4090, 24 GB; measured by the engine):

| Inkling-2-Mini | UD-Q2_K_XL (9.1 GB) | UD-Q4_K_M |
|---|---|---|
| Lanes that fit | 108 at an 8k conversation context, 58-59 at 32k | 29 at 8k |
| One lane | 82-85 tok/s, the same as stock llama.cpp's one stream (81.5) | 75 tok/s (stock llama.cpp: 75.1) |
| All lanes writing together | 1,340 tok/s on 58 lanes, 1,497 on 124 | 786 tok/s on 29 lanes |
| A Longest article | 7,077 tokens in 16.7 s on 83 lanes (424 tok/s over the whole answer), **peak 1,116 tok/s** | not measured |
| A Long article | about 1,700 words in 11 s | a long answer at 230 tok/s |

A whole answer runs slower than the all-lanes figure because the plan is written by one lane first and the parts end
at different times: on average 5 to 17 lanes write in each pass of a long answer, and a pass costs 11.7 ms for one lane,
20.8 ms for 8 lanes and 43 ms for 58.

**Quality.** In a blind review of Long articles (5 topics, three models, two rounds of reviewers), Inkling-2-Mini Q2_K_XL
scored **6.0 and 6.1 of 10**, level with Qwen3.8-35B-A3B (6.0 / 6.8) and ahead of Ternary-Bonsai-2-27B (4.4 / 4.9).

**What it took.** The engine moved to llama.cpp release b12631, which reads Inkling's looped layout, and new patches
were written for it; each is in [docs/BUILDING.md](docs/BUILDING.md) and [CHANGELOG.md](CHANGELOG.md):

| Change | Before | After |
|---|---|---|
| Each lane attends to its own cells, the relative-position bias in a per-head mask (`patch_zzzrows.py`) | 62 lanes 231 tok/s | 888 tok/s |
| The 3 query heads of a K/V head read its cells once (`patch_zzzzgqa.py`) | 83 lanes, 2,400-token prompt: 783 tok/s | 1,006 tok/s |
| A concat kernel that left most threads idle, 24% of a pass (`patch_zconcat.py`) | 124 lanes 1,196 tok/s | 1,497 tok/s |
| F32 router and loop controls on the matrix-vector kernel (`patch_zmmvf32.py`) | 8 lanes 22.1 ms a pass | 20.8 ms |
| Two pairs of small kernels fused, bit-identical (`patch_zfuse2.py`) | 1 lane 12.0 ms a token | 11.7 ms |
| Fitting counts each run of the looped blocks | 21 lanes at 32k | 58-59 |

Qwen and Bonsai models run at the same speed as before these changes.

**Good to know**

- Get it in **Settings › Models › Get models**: search "Inkling". On a 24 GB card UD-Q2_K_XL is the faster file
  (looped layers read the experts again on every loop, so a smaller file gives more lanes and shorter passes).
- Inkling answers without thinking (effort 0). "Think per part" works as with any model; a thinking level of its own
  is not offered yet.
- No drafting for short answers: Inkling has no MTP head, and its DSpark drafter (`dspark-…gguf`) does not load in this
  engine yet, so it is hidden from the model list.
- Its vision projector (`mmproj-F16.gguf`) loads beside the model; questions about images have not been tested with
  Inkling yet.

## What you need

| | |
|---|---|
| **Graphics card** | **NVIDIA**, RTX 20 series or newer (Turing, compute capability 7.5+): RTX 20, 30, 40 and 50 series, and the matching workstation cards. The Windows release has native code for RTX 20, 30, 40 and 50; the Linux release for RTX 20, 30 and 40 (an RTX 50 on Linux needs a build with CUDA 12.8+). Only an RTX 4090 has been measured. AMD, Intel and Apple GPUs are **not supported yet** (the engine uses CUDA kernels of its own). |
| **Graphics memory** | Any amount. Rapidli measures what a lane costs and fits as many as your card holds, so a smaller card runs the same models with fewer lanes and lower totals. The model file should fit the card with room to spare, unless it is a mixture of experts (below). Get models marks which files fit yours. |
| **System memory (RAM)** | Enough for the app (a few GB). For a **mixture-of-experts model larger than the card**, the experts that don't fit stay in RAM, so you need free RAM of roughly the model size minus the part on the card: the 61.9 GB model above ran with 64 GB. A **dense** model larger than the card is not supported (it is refused with "does not fit"). |
| **Operating system** | Windows 11 (tested; Windows 10 should work) or Linux (64-bit; built and started under WSL 2 only, untested on a native install). macOS: [help wanted](#macos-help-wanted). |
| **Software** | The NVIDIA driver (580 or newer on Windows, 525 or newer on Linux) and Python 3.10 or newer. The CUDA libraries the engine uses come with the engine download: no CUDA Toolkit needed. |
| **Models** | Any GGUF chat model that llama.cpp (Unsloth's fork) loads. Measured families include Qwen3.6/3.8 (dense and mixture of experts, with MTP drafting), Inkling 2 Mini (Thinking Machines Lab), Ternary-Bonsai, and Gemma 4 / Nemotron. Beyond llama.cpp's own weight types, the engine reads PrismML's ternary PTQ1_0 (Ternary-Bonsai-2.5's smallest file); their PQ2_0 is not read yet. |

## Install

### Windows

1. Install a current **[NVIDIA driver](https://www.nvidia.com/drivers)** (580 or newer). The CUDA libraries
   come with the engine download, so the CUDA Toolkit is not needed.
2. Install **[Python 3.10 or newer](https://www.python.org/downloads/)** (keep "py launcher" ticked).
3. Get Rapidli: `git clone https://github.com/JozefJarosciak/Rapidli.git`, or download the source ZIP from this page.
4. From the **[Releases](https://github.com/JozefJarosciak/Rapidli/releases)** page, download
   `rapidli-engine-windows-x64.zip` and unzip it into a new folder `engine\bin` (so that `engine\bin\rapidli-engine.exe` exists).
   It has native code for RTX 20, 30, 40 and 50 cards (only an RTX 4090 has been tested).
5. Optional but recommended: `py -m pip install -r requirements.txt` (offline Wikipedia, better web search, PDF
   text; without them Rapidli runs and falls back).
6. Double-click **`start.bat`**. Your browser opens http://127.0.0.1:11842. `stop.bat` stops Rapidli and its engine.
   `start.bat` says what is missing if Python or the engine is not found.

Building the engine yourself on Windows is possible but involved: see [docs/BUILDING.md](docs/BUILDING.md).

### Linux

> **Tested on Windows only.** The Linux engine below was built and started under WSL 2 (Ubuntu 22.04) on the same PC;
> it has not been tested on a Linux installed directly on a machine. Please report how it goes.

**Option A: the built engine** (RTX 20/30/40, x86-64 with AVX2, glibc 2.35+ such as Ubuntu 22.04 or newer):

```sh
# 1. the NVIDIA driver, 525 or newer (nvidia-smi shows it); the CUDA libraries come with the engine download
# 2. Python 3.10+ (and venv for the optional packages), e.g. on Ubuntu/Debian:
sudo apt install git python3 python3-venv
# 3. Rapidli, and the engine from the Releases page unpacked into engine/bin
git clone https://github.com/JozefJarosciak/Rapidli.git
cd Rapidli
mkdir -p engine/bin && tar -xzf ~/Downloads/rapidli-engine-linux-x64.tar.gz -C engine/bin
# 4. optional packages, in a virtual environment
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# 5. start (stop with ./stop.sh)
RAPIDLI_PYTHON=.venv/bin/python ./start.sh
```

**Option B: build the engine** for your own card and processor (needed for an RTX 50, which also needs CUDA 12.8+;
about 15 minutes on 20 cores). In step 3, instead of unpacking the archive:

```sh
sudo apt install build-essential cmake curl
engine/build-linux.sh          # downloads the pinned llama.cpp source (checksum-checked), applies the patches, builds engine/bin
```

Open http://127.0.0.1:11842 if no browser opens. `start.sh` says what is missing (Python, the engine, the driver).
Under WSL 2, keep the models on the Linux disk: a model on a Windows drive (`/mnt/c/...`) loads very slowly.

### macOS (help wanted)

Rapidli does not run on a Mac yet, and we have no Mac to try it on. **If you have a Mac with Apple silicon (M1 or
newer), 20 minutes of your time would help a lot.** No coding needed, just two commands:

**1. Do the app's tests pass?** (about 5 minutes)

```sh
git clone https://github.com/JozefJarosciak/Rapidli && cd Rapidli
sh tests/run_offline.sh        # needs Python 3.10 or newer (brew install python)
```

**2. How fast is your Mac when it writes many things at once?** (about 15 minutes)
Rapidli is fast because it writes many parts of an answer at the same time. This measures how well a Mac does that,
with plain llama.cpp:

```sh
brew install llama.cpp
llama-batched-bench -m /path/to/model.gguf -c 32768 -npp 256 -ntg 128 -npl 1,8,32,64
```

Any GGUF model you have will do (a 4-bit 8B model is a good start).

**Then [open a Mac report](https://github.com/JozefJarosciak/Rapidli/issues/new?template=mac_report.md)** and paste
what both commands printed, with your Mac's chip and memory. That's all: it tells us whether a Mac version is worth
building, and how many lanes it could run.

*Why there is no Mac version yet:* the app (Python and the page) is portable, but the engine's speed comes from its
own CUDA kernels and patches, and Macs have no NVIDIA cards. A port means building the engine on llama.cpp's **Metal**
backend, without the CUDA-only patches at first. Macs do have one big plus: up to 512 GB of memory shared with the
graphics chip, enough for models far larger than any graphics card holds. If you'd like to try the port itself,
[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains what the engine relies on, and
[docs/BUILDING.md](docs/BUILDING.md) lists every patch and what it changes.

## First start

1. **Offline Wikipedia.** Rapidli offers the Simple English Wikipedia (1 GB, from the [Kiwix](https://kiwix.org)
   library) with one click. Skip it if you like; Settings › Offline Wikipedia has other editions and languages.
2. **A model.** Rapidli looks for GGUF chat models in the Hugging Face cache, in the folders of LM Studio, Ollama,
   Jan, GPT4All and llama.cpp, in `models` and Downloads folders, and in any folder you add (Settings › Models). With
   none, open **Settings › Models › Get models**, pick one marked "fits", and download it.
3. **The model loads** at start: the one used last, or the first time one that was found. Choose another with the
   model button in the composer. The first load fits its lanes (about half a minute); later loads start from what
   was measured.
4. **Ask.** Long answers ("write a long article about…", "a report on…") use the most lanes. Pick the length per
   message (Auto, Short, Medium, Long, Extra long, Longest). Open **The engine right now** to watch every lane, the live
   tokens a second and the card's memory.

**Keyboard:** Enter sends, Shift+Enter makes a new line, Esc stops an answer.

## Features

| | |
|---|---|
| **Many lanes for one answer** | A long answer is planned once (an outline, the points of each part); then every part, scene or function is written by a lane of its own. Stories keep one plan for voice, cast and order of events. |
| **Lanes fitted to the card** | On load, Rapidli measures what a lane costs and what the card has free, starts with as many lanes as fit, and checks that nothing spilled into system memory (a spill makes every pass 3 to 10 times slower). It backs off when memory spilled, and fits again when other programs take or free graphics memory. |
| **Big mixture-of-experts models** | A mixture of experts larger than the card keeps everything every token needs, plus a cache of the most-used experts, on the card; the other experts sit in pinned system RAM and are copied over at about 23 GB/s when needed. |
| **Drafted short answers** | A short answer is drafted a few tokens ahead (by the model's MTP head when it has one, or by copying from the conversation) and checked by the full model in one pass. |
| **Run code** | Code in an answer runs beside the conversation: an HTML page, JavaScript, SVG, Python, SQL, CSV, Mermaid, React or TypeScript, with its console and an "Ask to fix" for its errors. It runs in a sandbox that can read and change nothing of the app. A table of figures has Chart. |
| **Pages of many functions** | Ask for a gallery, a set of games or a module of functions: each function gets several candidates on lanes of their own, each is checked, and the best one is kept. |
| **Any model you already have** | GGUF chat models from the Hugging Face cache and from LM Studio, Ollama, Jan, GPT4All and llama.cpp folders, found at every start. Vision models work when their projector (`mmproj-*.gguf`) sits next to them: paste or drop images. A program that needs the card's memory for lanes can load the projector on the processor instead (`vision_cpu`: none of the card, a picture in about 15 s instead of 0.5). **Eject** in the model menu unloads the model and frees the card; **Delete** in Settings › Models removes a model's files from the PC after a confirmation that lists each file and its size. |
| **Get models** | Search Hugging Face (trending, most downloaded, liked, recently updated), see a model's figures and files and which quantization fits your card, and download it resumably over several connections. `HF_ENDPOINT` names a mirror. |
| **Offline Wikipedia** | Kiwix `.zim` files, looked up first for questions about facts: in a few hundredths of a second, with nothing to rate-limit. Several editions and languages at once. |
| **Pictures** | Ask to see something ("show me the cover of this book", "what does a quokka look like?") with Search on, and Rapidli finds pictures on the web, keeps them with the chat and shows them above the answer; a click opens one full size, and its site is linked under it. |
| **Speak instead of typing** | The microphone button in the message box: your words appear as you speak, recognized on this PC by NVIDIA's Parakeet (25 European languages, with punctuation) on the processor, so the graphics card stays for the model. A red strip with the time and a level meter shows that it records. Each pause ends a piece; when you stop, the pieces are read again together for the punctuation, and questions end in question marks. Say "send" (or "send it", "submit") as the last sentence to send it hands-free: the microphone then comes back by itself when the answer is written, for the next question, until you say "stop recording" (or click it, or stay quiet for 30 s). Enter stops and sends, Esc stops. Needs `onnx-asr` and `onnxruntime` (in `requirements.txt`); the speech model (0.67 GB) downloads at the first use. |
| **Web search** | Several search engines through `ddgs`, with DuckDuckGo's page and Wikipedia as fallbacks. The best pages are read and cited as [1], [2]. |
| **The loom and the engine panel** | While an answer is written, the message shows its phases (Read → Plan → Write ×N → Join) and one bar per lane. The side panel shows live tokens a second with a 90-second chart, busy lanes, what each lane is writing and the card's memory split. |
| **Conversations** | Kept as JSON in `data/chats`. A long conversation is read once and parked on the card, so a follow-up reads only the new turn. Edit a question, write an answer again, switch versions, put chats in folders. Deleted chats go to a trash for 30 days. |
| **Several questions at once** | Ask in another chat while an answer is being written: side by side on the free lanes (up to 4 answers), or one after another. |
| **Top 10** | The fastest answers by tokens a second, best second, first words, length and lanes, each with its question and settings. A click asks it again. |
| **API** | Load and unload models, and ask with every choice of the composer: length, thinking, offline Wikipedia, web search, deep research. `POST /v1/chat/completions` (OpenAI-style, streamed or not) and Rapidli's own `POST /api/v1/ask`. For copilots and agents: plain mode, contexts read once and used by many requests, priorities, batches and JSON replies. Off until switched on; with a key. The full documentation opens in Settings › API. |

**What leaves your computer:** your conversations never do. Rapidli goes online only for what you ask of it: web
search sends the search words to the search engines (and, when you ask to see something, fetches the pictures it found); Get models and Offline Wikipedia ask huggingface.co and
library.kiwix.org for their lists and downloads; diagrams and Run load their libraries (Mermaid, Pyodide, React…)
from the jsDelivr CDN the first time. The page itself uses system fonts and loads nothing else. Rapidli listens on
127.0.0.1 only; with the API's "Other computers" on, the API (and nothing else) is reachable from your network, always
with the key.

## The API

Switch it on in Settings › API, which shows the key and ready-made examples.

```sh
curl http://127.0.0.1:11842/v1/chat/completions -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Write a long article about heat pumps."}]}'
```

For tools that speak the OpenAI API, use the base URL `http://127.0.0.1:11842/v1`; the model loaded now answers.
Rapidli's own routes load and unload models and take the composer's choices for each question:

```sh
curl http://127.0.0.1:11842/api/v1/models/load -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "Qwen3.8-35B-A3B-IQ3_M", "wait": true}'
curl http://127.0.0.1:11842/api/v1/ask -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"question": "How do heat pumps work in cold climates?", "size": "detailed", "think": "parts", "wiki": true, "web": true, "deep": false}'
```

The answer comes with the speed, the lanes and the route. Every route, option and answer: [docs/API.md](docs/API.md),
also shown in the app (Settings › API › Open the full API documentation).

### For programs that send many related requests

Live copilots, agents and document tools ask many questions about the same text, often at once. For them
([docs/API.md › Many related requests](docs/API.md#many-related-requests)):

| | |
|---|---|
| **Plain mode** | `"mode": "plain"` on `/v1/chat/completions`: the messages as they are, the whole system prompt at the front in the model's own chat format, one lane per request, streamed token by token. `max_tokens`, `temperature`, `top_p`, `stop` and `seed` are honoured, a reply can be longer than a lane, `finish_reason` and `usage` are real, errors come as error events, closing the connection frees the lane at once (also while the prompt is read), images are read when the model sees them, and nothing is kept as a chat. Not held back by the limit on answers at once. |
| **Contexts** | `POST /api/v1/contexts` reads a long text once (a system prompt, a document, a transcript); every request that names it reads only its own new messages. Text is appended as it grows, a context can be forked, and running requests keep the state they started from. The app never lets one go on its own; one that expired answers `404`. |
| **Priority** | `"priority": "high"`: that prompt is read first; within one priority a prompt is read to its end before the next, so the first request starts writing as soon as its own prompt is read. |
| **Batches** | `POST /api/v1/batch`: many replies from one context on one connection, each cancellable by its id. |
| **Load options** | `POST /api/v1/models/load` with `lanes` (a maximum), `context`, `margin_mb`, `vision`, `vision_cpu` and `drafting`, for that load only. |
| **Status** | `GET /api/v1/status`: free lanes, the context limit and use, free places for contexts, vision, the chat format, the card's memory, a load's progress; `GET /api/v1/status/events` sends it whenever it changes. |
| **JSON** | `response_format` (`json_object`, `json_schema`): the reply is checked, and written again when it does not parse or match. |

```sh
curl http://127.0.0.1:11842/api/v1/contexts -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "system", "content": "Answer questions about this contract: ..."}]}'
# -> {"id": "ctx-…", "tokens": 5210, "limit": 32768, ...}
curl -N http://127.0.0.1:11842/v1/chat/completions -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"context": "ctx-…", "stream": true, "priority": "high", "messages": [{"role": "user", "content": "Who signed it?"}]}'
```

## Tested on

All measurements were taken on one machine:

| | |
|---|---|
| Graphics card | NVIDIA GeForce RTX 4090, 24 GB (driver 610.88, CUDA 13) |
| Processor | Intel Core i9-14900KF |
| Memory | 64 GB |
| System | Windows 11 Pro; the Linux build under Ubuntu 22.04 in WSL 2 (CUDA 12.6) |

| Model | File | Where it ran | Result |
|---|---|---|---|
| Qwen3.8-35B-A3B IQ3_M (mixture of experts) | 15.2 GB | on the card, 187 lanes | a Longest article: 24,747 tokens in 17.6 s (1,406 tok/s over the answer) on 158 lanes, **peak 2,353 tok/s**; best whole answer 1,478 tok/s (22,273 tokens in 15.1 s, 139 lanes) |
| Qwen3.8-35B-A3B IQ3_M, code | 15.2 GB | on the card | 64 animated effects: 1,813 lines in 63.6 s on 66 lanes, peak 1,967 tok/s · 12 artworks in 18.8 s · 12 games in 40.4 s |
| Ternary-Bonsai-2-2B Q2_0 | 0.5 GB | on the card, 248 lanes | a Longest article: 5,273 tokens in 6.9 s on 65 lanes, **peak 5,024 tok/s** |
| Ternary-Bonsai-2-27B Q2_0 | 7.1 GB | on the card, 156 lanes | the engine alone: 1 lane 90 tok/s, 32 lanes 1,310, 128 lanes 2,330, 156 lanes 2,400; Longest articles 6,400 to 17,500 words in 16.8 to 20.5 s |
| Qwen3.8-27B UD-Q4_K_M (dense, MTP head) | 15.3 GB | on the card, 72 lanes | one lane 86 to 90 tok/s with MTP drafting (45 to 51 without); a long report 911 to 915 tok/s |
| Inkling-2-Mini UD-Q2_K_XL (mixture of experts, looped layers) | 9.1 GB | on the card, 108 lanes at an 8k context (59 at 32k) | a Longest article: 7,077 tokens in 16.7 s on 83 lanes, **peak 1,116 tok/s**; the lanes alone 1,340 tok/s ([more](#inkling-2)) |
| Qwen3.8-Flash-Next Q2_0 (mixture of experts) | **61.9 GB** | 3.4 GB + a 12.5 GB expert cache on the card, the rest in RAM, 32 lanes | a 32-function Python module in 22.7 s (32/32 pass), **peak 474 tok/s**; long articles 186 to 201 tok/s steady |
| NVIDIA-Nemotron-3.5-Bolt-E4B BF16 (Gemma 4) | 14.0 GB | on the card | 250 lanes fitted |

More in [docs/RESULTS.md](docs/RESULTS.md); how each speed-up was found, including what did not help, is in
[docs/SPEED-NOTES.md](docs/SPEED-NOTES.md). Numbers from other cards are very welcome: open a
[speed report](.github/ISSUE_TEMPLATE/speed_report.md) with the output of `python tests/lane_speed.py`.

## Limits

- **NVIDIA only**, for now (see [What you need](#what-you-need)).
- **Lanes can't read each other's text.** A planned answer keeps its outline, names and order, but two neighbouring
  parts can repeat an idea or open alike. "Write with one lane" in an answer's menu writes it the ordinary way, to
  compare.
- **Short answers gain little.** One short answer is written by one lane (drafted when possible); the big totals are
  for long answers and code with many parts.
- **The totals depend on the card and the model.** The figures above are from a 24 GB RTX 4090; a smaller card fits
  fewer lanes.
- **A dense model must fit the card.** Only mixture-of-experts models can run from system RAM.

## Trouble

- **"The model is not ready":** it is still loading; the bar above the composer says what it is doing.
- **Slow answers (under 20 tok/s on one lane):** another program took graphics memory and the lanes spilled into
  system memory. Rapidli notices and fits again; you can also press **Fit again** in the model menu.
- **Few lanes:** other programs hold graphics memory. The line under the model's name and the engine panel name them;
  close them and press Fit again.
- **No model found:** add the folder your models are in under Settings › Models, or use Settings › Models › Get models.
- **Rapidli does not start:** see `data/logs/rapidli.err.log` and `data/logs/engine-11832.log`. On Windows, check that
  `engine\bin\rapidli-engine.exe` and `engine\bin\cublas64_13.dll` exist and the NVIDIA driver is 580 or newer. On Linux, "the engine is not installed"
  means the release archive is not unpacked into `engine/bin` (or `engine/build-linux.sh` has not been run).
- **Ports:** Rapidli uses 11842 (the app) and 11832 (its engine), both on 127.0.0.1.

## Contributing

Bug reports, speed reports from other cards, a macOS (Metal) port and support for other GPUs are all welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md). The tests that need no model run on every push, on Windows and Linux:

```sh
sh tests/run_offline.sh        # Linux or macOS
tests\run_offline.bat          # Windows
```

With Rapidli running and a model loaded, `python tests/lane_speed.py` measures the engine alone (1, 8 and 32 lanes),
`python tests/perf_bench.py TAG` measures answers through the app, and `python tests/probes.py TAG smoke` runs one
turn of every kind in under two minutes. Each test file's first lines say what it needs.

| Folder | |
|---|---|
| `app/` | the app: `rapidli.py` (server, page, API), `fan.py` (plans and lanes), `codelanes.py` (pages of many functions), `fit.py` (fitting lanes to the card), `plat.py` (Windows/Linux differences), `models.py`, `downloads.py`, `kiwix.py`, `search.py`, `web/index.html` |
| `engine/` | `src/engine.cpp` (the engine), `llama/` and `cuda/` (Rapidli's patches over llama.cpp and its CUDA backend), `build-linux.sh` |
| `docs/` | [HOW-IT-WORKS](docs/HOW-IT-WORKS.md), [API](docs/API.md), [BUILDING](docs/BUILDING.md), [RESULTS](docs/RESULTS.md), [SPEED-NOTES](docs/SPEED-NOTES.md), [MULTILANE-CODE](docs/MULTILANE-CODE.md) |
| `tests/` | offline tests and speed measurements |
| `data/`, `models/`, `kiwix/` | your chats, settings, logs, downloaded models and Wikipedia files (created on first run; never committed) |

## Licence

MIT, see [LICENSE](LICENSE). Rapidli builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) in
[Unsloth's fork](https://github.com/unslothai/llama.cpp), and offers offline Wikipedia from
[Kiwix](https://kiwix.org). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
