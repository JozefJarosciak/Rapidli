"""Downloads of GGUF models from Hugging Face, started by the user on the Settings screen.

  files(repo, token)            -> the GGUF files of a repository with their sizes (the Hugging Face API)
  start(repo, file, folder)     -> a download in the background (resumes a .part left over); status() lists them
  cancel(id)
A model lands in <folder>/<owner>--<name>/<file>; Rapidli's model list looks there too."""
import json, os, re, threading, time, urllib.parse, urllib.request, uuid
import fetch

# the hub: huggingface.co, or the mirror named by HF_ENDPOINT (the variable Hugging Face's own tools read)
HUB = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
API = HUB + "/api/models/"
_jobs = {}
_lock = threading.Lock()


def _headers(token):
    h = {"User-Agent": "Rapidli/1.0"}
    if token:
        h["Authorization"] = "Bearer " + token
    return h


def files(repo, token=""):
    repo = repo.strip().strip("/")
    if repo.startswith("https://huggingface.co/"):
        repo = "/".join(repo.split("/")[3:5])
    if repo.count("/") != 1:
        raise ValueError('a repository is written as "owner/name", e.g. unsloth/Qwen3.5-2B-GGUF')
    url = API + urllib.parse.quote(repo, safe="/") + "/tree/main?recursive=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(token)), timeout=20) as r:
        items = json.loads(r.read())
    out = []
    for it in items:
        p = it.get("path", "")
        if it.get("type") == "file" and p.lower().endswith(".gguf") and not not_read(p):
            size = (it.get("lfs") or {}).get("size") or it.get("size") or 0
            out.append({"file": p, "bytes": size, "gb": round(size / 2**30, 2), "mmproj": "mmproj" in p.lower(),
                        "sha256": (it.get("lfs") or {}).get("oid") or ""})
    out.sort(key=lambda x: (x["mmproj"], x["file"]))
    return {"repo": repo, "files": out}


def _run(job, token):
    url = HUB + "/" + urllib.parse.quote(job["repo"], safe="/") + "/resolve/main/" + urllib.parse.quote(job["file"])
    # the file's sha256 as Hugging Face keeps it: the download is checked against it before it is kept (a stopped
    # download was once kept whole with nearly all of it zeros); without it, at least that it begins as a GGUF file
    sha = ""
    try:
        sha = next((f["sha256"] for f in files(job["repo"], token)["files"] if f["file"] == job["file"]), "")
    except Exception:
        pass
    fetch.download(url, job["path"], job, headers=_headers(token), connections=job.get("want", 6), sha256=sha or None, magic=b"GGUF")


def start(repo, file, folder, token="", connections=6):
    repo, file = str(repo).strip().strip("/"), str(file).strip()
    # (the names come from the page: a file stays inside the model's own folder)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or any(x in (".", "..") for x in repo.split("/")):
        raise ValueError("not a Hugging Face model name")
    parts = file.split("/")
    if not file or "\\" in file or ":" in file or any(x in ("", ".", "..") for x in parts):
        raise ValueError("not a file of the model")
    bad = not_read(file) or (", ".join(unreadable(repo, file, token)) if "mmproj" not in file.lower() else "")
    if bad:
        raise ValueError(f"{os.path.basename(file)} is stored as {bad}, which Rapidli's engine cannot read: it is not downloaded. "
                         + ("PTQ1_0 needs the engine of Rapidli 0.9.3 or newer (engine/bin from the latest release). " if "PTQ1_0" in bad else "")
                         + "Choose another file of the model (Q2_0, Q4_K_M, ...).")
    path = os.path.join(folder, repo.replace("/", "--"), *parts)
    with _lock:
        for j in _jobs.values():
            if j["path"] == path and j["state"] in ("starting", "downloading"):
                return j["id"]
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "repo": repo, "file": file, "path": path, "state": "starting", "done": 0, "total": 0, "mb_s": 0, "cancel": False,
               "error": "", "at": time.time(), "want": connections, "connections": 0}
        if os.path.exists(path):
            job.update(state="done", done=os.path.getsize(path), total=os.path.getsize(path))
        _jobs[jid] = job
    if job["state"] != "done":
        threading.Thread(target=_run, args=(job, token), daemon=True).start()
    return jid


def cancel(jid):
    j = _jobs.get(jid)
    if j:
        j["cancel"] = True
    return bool(j)


def status():
    return [{k: v for k, v in j.items() if k not in ("cancel", "want")} for j in sorted(_jobs.values(), key=lambda x: -x["at"])]


def partial(folder):
    """Downloads left unfinished (Rapidli was stopped, or one failed): the .part files in the download folder that no
    download is working on now, with how much of each is fetched. They vanished from the list when Rapidli restarted,
    while their .part stayed on the disk (23 Nov)."""
    out = []
    if not folder or not os.path.isdir(folder):
        return out
    busy = {os.path.normcase(j["path"]) for j in _jobs.values() if j["state"] in ("starting", "downloading", "checking")}
    for top in sorted(os.listdir(folder)):
        d = os.path.join(folder, top)
        if "--" not in top or not os.path.isdir(d):
            continue
        for root, _, names in os.walk(d):
            for n in names:
                if not n.lower().endswith(".gguf.part"):
                    continue
                part = os.path.join(root, n)
                path = part[:-5]
                if os.path.normcase(path) in busy:
                    continue
                size, got, total = os.path.getsize(part), None, 0
                try:                              # (pieces fetched over several connections: their notes say how much)
                    st = json.load(open(part + ".json", encoding="utf8"))
                    total = int(st.get("total") or 0)
                    got = min(total, len(st.get("done") or []) * int(st.get("piece") or fetch.PIECE))
                except Exception:
                    pass
                rel = os.path.relpath(path, d).replace(os.sep, "/")
                out.append({"repo": top.replace("--", "/", 1), "file": rel, "path": path, "done": size if got is None else got,
                            "total": total, "at": os.path.getmtime(part)})
    return sorted(out, key=lambda x: -x["at"])


def remove_partial(folder, path):
    """Deletes an unfinished download's .part (and its notes). Only one that partial() lists."""
    want = os.path.normcase(os.path.abspath(str(path)))
    for x in partial(folder):
        if os.path.normcase(os.path.abspath(x["path"])) == want:
            for f in (x["path"] + ".part", x["path"] + ".part.json"):
                if os.path.exists(f):
                    os.remove(f)
            return True
    return False


# ---------------------------------------------------------------- finding models on Hugging Face
SORTS = {"trending": "trendingScore", "downloads": "downloads", "likes": "likes", "new": "lastModified"}
# what a GGUF repository is for, when it says so and it is not chat (image, speech and embedding models are left out)
NOT_CHAT_TASK = {"text-to-image", "image-to-image", "text-to-video", "image-to-video", "text-to-speech", "text-to-audio",
                 "automatic-speech-recognition", "feature-extraction", "sentence-similarity", "audio-to-audio", "image-to-3d",
                 "text-to-3d", "unconditional-image-generation", "video-to-video", "text-ranking", "audio-classification"}
QUANT = r"(?i)[-._]((?:i\d-)?(?:pt?q\d_\d|q\d+(?:_[a-z0-9]+)*|bf16|f16|f32|fp16|iq\d+(?:_[a-z0-9]+)*|tq\d(?:_\d)?))(?=[-._]|$)"


# Quantizations Rapidli's engine cannot read, by the name of a file: PrismML's PQ2_0 and PQ1_0 need their own llama.cpp,
# and their PTQ1_0 an engine of 0.9.3 on. Such files are not listed, and a download is refused when the file's table of
# tensors holds a weight type the engine does not read (unreadable()).
NOT_READ = re.compile(r"(?i)^pq\d_\d$")


def not_read(file):
    """The quantization in a file's name when the engine cannot read it ("PQ2_0"), else ""."""
    q = re.search(QUANT, os.path.basename(str(file))[:-5])
    if not q:
        return ""
    if NOT_READ.match(q.group(1)):
        return q.group(1).upper()
    if q.group(1).upper() == "PTQ1_0":
        import models
        return "" if models.PTQ1_0 in models.engine_types() else "PTQ1_0"
    return ""


def _get(url, token="", timeout=20):
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(token)), timeout=timeout) as r:
        return json.loads(r.read())


def repo_name(text):
    """"owner/name" from a name or a huggingface.co address, or None when the text is something to search for."""
    t = str(text or "").strip().strip("/")
    if t.startswith("https://huggingface.co/"):
        t = "/".join(t.split("/")[3:5])
    return t if t.count("/") == 1 and " " not in t and all(t.split("/")) else None


# architectures (general.architecture, as Hugging Face reports a repository's GGUF) that are mixtures of experts, and
# those whose files keep an MTP head (nextn layers) that Rapidli drafts with
MOE_ARCH = re.compile(r"(?i)moe|^(?:qwen3next|qwen4exp|deepseek2|gpt-oss|llama4|inkling2|dots1|bailingmoe|hunyuan|minimax|glm4moe)")
MTP_ARCH = re.compile(r"(?i)^(?:qwen35|qwen35moe|qwen3next|qwen4exp|glm4moe)$")


def models_not_chat(arch):
    """an architecture that is no chat model (a vision projector "clip", an embedding model, ...; models.NOT_CHAT)"""
    import models
    return bool(models.NOT_CHAT.match(str(arch)))


def abilities_guess(rid, tags=(), arch=""):
    """What a search result can likely do, from its name, tags and architecture (the files are not read for a list):
    {"mtp": "yes" | "likely" | "", "moe": bool}. "yes": the name says MTP, or a tag does on an architecture with MTP
    heads. "likely": an architecture (or, unknown, a family: Qwen 3.5-3.8, Qwen3-Next) whose files usually keep the head;
    a fine-tune can have dropped it (Ternary-Bonsai is qwen35 and has none), so the page reads the header when the model
    is opened (abilities). Not Inkling 2: its "mtp" tag means a DSpark drafter shipped beside it, which Rapidli's engine
    does not use, and its files have no MTP head."""
    name, tl, arch = rid.split("/")[-1], [str(t).lower() for t in tags or ()], str(arch or "")
    mtp_arch = bool(MTP_ARCH.match(arch)) if arch else bool(re.search(r"(?i)qwen3\.[568]|qwen3[-_.]?next", name))
    if arch.lower().startswith("inkling"):
        mtp = ""
    elif re.search(r"(?i)(?:^|[-_.])mtp(?:[-_.]|$)", name) or ("mtp" in tl and mtp_arch):
        mtp = "yes"
    else:
        mtp = "likely" if mtp_arch or "mtp" in tl else ""
    # (Qwen3-Next and Qwen3.8-Flash-Next are mixtures of experts without an "A3B" in the name)
    moe = bool((arch and MOE_ARCH.search(arch))
               or re.search(r"(?i)(?:^|[-_.])A\d+(?:\.\d+)?B(?:[-_.]|$)|(?:^|[-_.])(?:moe|next)(?:[-_.]|$)|mixtral|gpt-oss|deepseek-(?:v[23]|r1)", name)
               or "moe" in tl or "mixture-of-experts" in tl)
    return {"mtp": mtp, "moe": moe}


def search(q="", sort="trending", limit=30):
    """GGUF chat models on Hugging Face that match q (all of them when q is empty), most trending / downloaded / liked /
    recent first. Only the words typed are sent; no token. Each result carries what Hugging Face read from its GGUF
    files: the parameters ("params", which size and "fits" are judged by: a name like "Inkling-2-Mini" says none), the
    architecture and the context."""
    # (expand[]=gguf: the parameters, architecture and context of each repository's GGUF; with expand only the fields
    # named come back, so all that is used is named. The chat template that comes with them is not passed on)
    fields = ["gguf", "likes", "downloads", "lastModified", "createdAt", "tags", "pipeline_tag", "gated", "private"]
    url = (HUB + "/api/models?filter=gguf&direction=-1&limit=" + str(max(5, min(int(limit), 60)) + 10)
           + "&sort=" + SORTS.get(sort, "trendingScore") + "".join("&expand[]=" + f for f in fields)
           + ("&search=" + urllib.parse.quote(q.strip()[:80]) if q.strip() else ""))
    out = []
    for it in _get(url):
        rid = it.get("id") or it.get("modelId") or ""
        if "/" not in rid or it.get("private") or it.get("pipeline_tag") in NOT_CHAT_TASK:
            continue
        tags, gg = it.get("tags") or [], it.get("gguf") or {}
        # (some repositories report their vision projector's GGUF - "clip", 0.5B - instead of the model's: unknown then)
        if gg.get("architecture") and models_not_chat(gg.get("architecture")):
            gg = {}
        out.append({"repo": rid, "owner": rid.split("/")[0], "name": rid.split("/")[1], "likes": it.get("likes") or 0,
                    "downloads": it.get("downloads") or 0, "updated": it.get("lastModified") or it.get("createdAt") or "",
                    "task": it.get("pipeline_tag") or "", "gated": bool(it.get("gated")),
                    "vision": it.get("pipeline_tag") == "image-text-to-text" or "vision" in tags or "multimodal" in tags,
                    "params": int(gg.get("total") or 0), "arch": str(gg.get("architecture") or ""), "context": int(gg.get("context_length") or 0),
                    **abilities_guess(rid, tags, gg.get("architecture"))})
    return out[:max(5, min(int(limit), 60))]


class _Ranged:
    """read(n) and tell() over a file on Hugging Face, fetched in blocks with Range requests: enough to read a GGUF's
    header (its tensors' names and places) without downloading the file. At most LIMIT bytes."""
    BLOCK, LIMIT = 4 << 20, 96 << 20

    def __init__(self, url, token=""):
        self.url, self.token, self.buf, self.pos = url, token, b"", 0

    def read(self, n):
        while self.pos + n > len(self.buf):
            if len(self.buf) >= self.LIMIT:
                raise EOFError("the header is larger than %d MB" % (self.LIMIT >> 20))
            h = dict(_headers(self.token), Range=f"bytes={len(self.buf)}-{len(self.buf) + self.BLOCK - 1}")
            with urllib.request.urlopen(urllib.request.Request(self.url, headers=h), timeout=30) as r:
                got = r.read()
            if not got:
                raise EOFError
            self.buf += got
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        """(models.header skips arrays with seek(n, 1); what is skipped is fetched when a later read reaches past it)"""
        self.pos = self.pos + n if whence == 1 else n
        return self.pos


SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hf-splits.json")
_splits_lock = threading.Lock()


def file_split(repo, file, token=""):
    """Where a model on Hugging Face would go: {"experts", "table", "rest"} in bytes (see models.tensor_split), read from
    the headers of all its parts (a few MB each; a split model is named by its first part). Kept in data/hf-splits.json
    by repository, file and size."""
    import re
    import models
    repo = repo_name(repo)
    if not repo:
        raise ValueError('a repository is written as "owner/name"')
    it = _get(API + urllib.parse.quote(repo, safe="/") + "?blobs=true", token)
    sizes = {s.get("rfilename", ""): (s.get("lfs") or {}).get("size") or s.get("size") or 0 for s in it.get("siblings") or []}
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", file)
    parts = [file[:m.start()] + f"-{k:05d}-of-{m.group(2)}.gguf" for k in range(1, int(m.group(2)) + 1)] if m else [file]
    if any(p not in sizes for p in parts):
        raise ValueError("the repository does not have all parts of " + file)
    key = f"{repo}|{file}|{sum(sizes[p] for p in parts)}"
    with _splits_lock:
        try:
            kept = json.load(open(SPLITS, encoding="utf8"))
        except Exception:
            kept = {}
    if key in kept:
        return kept[key]
    out = {"experts": 0, "table": 0, "rest": 0}
    for p in parts:
        url = HUB + "/" + urllib.parse.quote(repo, safe="/") + "/resolve/main/" + urllib.parse.quote(p)
        for k, v in models.tensor_split(_Ranged(url, token), sizes[p]).items():
            out[k] += v
    with _splits_lock:
        try:
            kept = json.load(open(SPLITS, encoding="utf8"))
        except Exception:
            kept = {}
        kept[key] = out
        os.makedirs(os.path.dirname(SPLITS), exist_ok=True)
        json.dump(kept, open(SPLITS, "w", encoding="utf8"), indent=1)
    return out


ABILITIES = os.path.join(os.path.dirname(SPLITS), "hf-abilities.json")


def unreadable(repo, file, token=""):
    """The weight types in a GGUF file on Hugging Face that the engine does not read, by name ("PTQ1_0", "type 150"), from
    its table of tensors (ranged reads of its start, a few MB); [] when it reads them all or that cannot be told (the
    engine says why at the load then). The types beyond llama.cpp's own are kept in data/hf-abilities.json, and compared
    with what the installed engine reads at each call (an engine of 0.9.3 on also reads PTQ1_0)."""
    import models

    def names(types):
        return [models.TYPE_NAMES.get(t, f"type {t}") for t in sorted(set(types) - models.engine_types())]
    key = f"wtypes|{repo}|{file}"
    with _splits_lock:
        try:
            kept = json.load(open(ABILITIES, encoding="utf8"))
        except Exception:
            kept = {}
    if key in kept:
        return names(kept[key])
    seen = set()
    try:
        url = HUB + "/" + urllib.parse.quote(repo, safe="/") + "/resolve/main/" + urllib.parse.quote(file)
        models.tensor_split(_Ranged(url, token), 0, None, seen)
    except Exception:
        return []
    out = sorted(seen - models.BASE_TYPES)
    with _splits_lock:
        try:
            kept = json.load(open(ABILITIES, encoding="utf8"))
        except Exception:
            kept = {}
        kept[key] = out
        os.makedirs(os.path.dirname(ABILITIES), exist_ok=True)
        json.dump(kept, open(ABILITIES, "w", encoding="utf8"), indent=1)
    return names(out)


def abilities(repo, file, token=""):
    """What a GGUF file on Hugging Face can do, read from its header (its first part's, a few MB, ranged reads):
    {"mtp": bool (an MTP head: Rapidli drafts with it), "experts": n (a mixture of experts), "arch", "context"}.
    Kept in data/hf-abilities.json by repository and file."""
    import re
    import models
    repo = repo_name(repo)
    if not repo or not str(file).lower().endswith(".gguf"):
        raise ValueError('a repository ("owner/name") and one of its GGUF files')
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", file)
    first = file[:m.start()] + f"-00001-of-{m.group(2)}.gguf" if m else file
    key = f"{repo}|{first}"
    with _splits_lock:
        try:
            kept = json.load(open(ABILITIES, encoding="utf8"))
        except Exception:
            kept = {}
    if key in kept:
        return kept[key]
    url = HUB + "/" + urllib.parse.quote(repo, safe="/") + "/resolve/main/" + urllib.parse.quote(first)
    meta = models.header(_Ranged(url, token), want_template=False)
    arch = str(meta.get("general.architecture", ""))
    a = lambda k: meta.get(f"{arch}.{k}")
    out = {"mtp": int(a("nextn_predict_layers") or 0) > 0, "experts": int(a("expert_count") or 0), "arch": arch,
           "context": int(a("context_length") or 0)}
    with _splits_lock:
        try:
            kept = json.load(open(ABILITIES, encoding="utf8"))
        except Exception:
            kept = {}
        kept[key] = out
        os.makedirs(os.path.dirname(ABILITIES), exist_ok=True)
        json.dump(kept, open(ABILITIES, "w", encoding="utf8"), indent=1)
    return out


def detail(repo, token=""):
    """One repository: its figures, tags and GGUF files (sizes, quantization; the parts of a split model as one entry)."""
    import re
    repo = repo_name(repo)
    if not repo:
        raise ValueError('a repository is written as "owner/name", e.g. unsloth/Qwen3.5-2B-GGUF')
    it = _get(API + urllib.parse.quote(repo, safe="/") + "?blobs=true", token)
    card, gg = it.get("cardData") or {}, it.get("gguf") or {}
    files, split = [], {}
    for s in it.get("siblings") or []:
        p = s.get("rfilename", "")
        if not p.lower().endswith(".gguf"):
            continue
        size = (s.get("lfs") or {}).get("size") or s.get("size") or 0
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p)
        if m:                                     # a model in several files: listed once, by its first part
            key = p[:m.start()]
            e = split.setdefault(key, {"file": None, "bytes": 0, "parts": int(m.group(2))})
            e["bytes"] += size
            if m.group(1) == "00001":
                e["file"] = p
            continue
        files.append({"file": p, "bytes": size})
    files += [{"file": e["file"], "bytes": e["bytes"], "parts": e["parts"]} for e in split.values() if e["file"]]
    for f in files:
        q = re.search(QUANT, os.path.basename(f["file"])[:-5])
        f.update(gb=round(f["bytes"] / 2**30, 2), mmproj="mmproj" in f["file"].lower(), quant=(q.group(1).upper() if q else ""))
    hidden = [{"file": f["file"], "quant": f["quant"]} for f in files if not_read(f["file"])]
    files = [f for f in files if not not_read(f["file"])]
    files.sort(key=lambda x: (x["mmproj"], x["bytes"]))
    lic = card.get("license")
    base = card.get("base_model")
    return {"repo": repo, "likes": it.get("likes") or 0, "downloads": it.get("downloads") or 0, "updated": it.get("lastModified") or "",
            "created": it.get("createdAt") or "", "task": it.get("pipeline_tag") or "", "gated": bool(it.get("gated")),
            "license": lic if isinstance(lic, str) else (lic[0] if lic else ""), "base": base if isinstance(base, str) else (base[0] if base else ""),
            "params": gg.get("total"), "arch": gg.get("architecture") or "", "context": gg.get("context_length"),
            "tags": [t for t in (it.get("tags") or []) if ":" not in t and t not in ("gguf", "region:us")][:14],
            "files": files, "hidden": hidden, "url": HUB + "/" + repo}
