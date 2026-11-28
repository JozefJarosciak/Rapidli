"""The API for programs that send many related requests (app/plain.py, docs/API.md): contexts, plain mode, priorities,
batches, response_format, load options and the status, against a fake engine that answers as rapidli-engine does (its
/completion with "stream", "hold", "session", "tag"; /cancel; /release; /tokenize; /stats; /media). Needs nothing
running: the app's server is started on a free port with the API on and no key, and the settings file is not read.

    python tests/test_plain_api.py"""
import copy, http.client, json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
sys.argv = sys.argv[:1]
import fan as F        # noqa: E402
import plain as P      # noqa: E402
import settings        # noqa: E402
import rapidli as R    # noqa: E402

FAILED = []


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (" | " + str(detail)[:300] if detail and not ok else ""), flush=True)
    if not ok:
        FAILED.append(label)


# ------------------------------------------------------------------------------------------------ the fake engine
class Fake:
    lane = 400                 # tokens a lane holds (ctx_lane)
    read_delay = 0.0           # seconds before the first written token (a long prompt being read)
    reply = None               # a function body -> the text the "model" writes (word by word); None: "w0 w1 w2 ..."
    vision = True              # False: the model was loaded without its projector
    v5 = True                  # False: an engine before version 5 (its /stats has no "busy")


FE = {"sessions": {}, "next": 0, "released": [], "bodies": [], "cancelled": set(), "cancel_calls": [], "lock": threading.Lock()}


def toks(text):
    return len(text) // 4 + 1


class EngineH(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def js(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/stats":
            with FE["lock"]:
                n = len(FE["sessions"])
            st = {"lanes": 16, "ctx_lane": Fake.lane, "ctx_extra": 8192, "session_slots": 20, "vault": 20, "sessions": n,
                  "busy": 0, "queued": 0, "vision": Fake.vision, "top_p": True, "spec": 0}
            if not Fake.v5:
                for k in ("busy", "queued", "top_p"):
                    st.pop(k)
            return self.js(st)
        self.js({"error": "no"}, 404)

    def new_session(self, name, text):
        with FE["lock"]:
            sid = FE["next"]
            FE["next"] += 1
            FE["sessions"][sid] = {"name": name, "text": text}
        return sid

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with FE["lock"]:
            FE["bodies"].append((self.path, b))
        if self.path == "/tokenize":
            return self.js({"n": toks(b.get("text", ""))})
        if self.path == "/release":
            with FE["lock"]:
                ok = FE["sessions"].pop(b.get("session"), None) is not None
                FE["released"].append(b.get("session"))
            return self.js({"ok": ok})
        if self.path == "/cancel":
            with FE["lock"]:
                FE["cancelled"].add(b.get("tag"))
                FE["cancel_calls"].append((b.get("tag"), time.time()))
            return self.js({"cancelled": 1})
        if self.path == "/media":
            base = b.get("session", -1)
            pre = FE["sessions"].get(base, {}).get("text", "") if base >= 0 else ""
            return self.js({"session": self.new_session(b.get("name", ""), pre + b.get("prefix", "") + "<IMG>"), "tokens": 300})
        if self.path != "/completion":
            return self.js({"error": "no"}, 404)
        base = b.get("session", -1)
        if base >= 0 and base not in FE["sessions"]:
            return self.js({"error": "no such session"}, 400)
        pre = FE["sessions"][base]["text"] if base >= 0 else ""
        if b.get("lookup_only"):
            got = next((k for k, v in FE["sessions"].items() if v["name"] == b.get("name")), -1)
            return self.js({"session": got, "cached": got >= 0})
        if b.get("read_only"):
            t0 = time.time()
            while time.time() - t0 < Fake.read_delay:     # (a long prompt being read: a tag can cancel it)
                if b.get("tag") and b["tag"] in FE["cancelled"]:
                    return self.js({"session": -1, "stop": "cancelled", "content": "", "tokens_evaluated": 0, "tokens_predicted": 0})
                time.sleep(0.01)
            name = b.get("name") or ""
            if name:
                got = next((k for k, v in FE["sessions"].items() if v["name"] == name), -1)
                if got >= 0:
                    return self.js({"session": got, "cached": True, "content": "", "stop": "read"})
            return self.js({"session": self.new_session(name, pre + b.get("prompt", "")), "stop": "read", "content": "",
                            "tokens_evaluated": toks(b.get("prompt", "")), "tokens_predicted": 0})
        # an answer, streamed
        prompt = b.get("prompt", "")
        room = Fake.lane - toks(prompt) - 1
        n = max(1, min(int(b.get("n_predict", 200)), room))
        full = Fake.reply(b, pre + prompt) if Fake.reply else " ".join(f"w{i}" for i in range(2000))
        done_before = pre.count("\x02")                  # (a continuation goes on where the parked text stopped)
        words = full.split(" ")[done_before:]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        tag = b.get("tag")
        t0 = time.time()
        stop, written = "eos", []
        while time.time() - t0 < Fake.read_delay:
            if tag in FE["cancelled"]:
                stop = "cancelled"
                break
            time.sleep(0.01)
        if stop != "cancelled":
            stop = "eos"
            for i, w in enumerate(words):
                if tag in FE["cancelled"]:
                    stop = "cancelled"
                    break
                if len(written) >= n:
                    stop = "limit"
                    break
                piece = (" " if written or done_before else "") + w
                written.append(piece)
                try:
                    self.wfile.write(b"data: " + json.dumps({"rows": [[0, piece]]}).encode() + b"\n\n")
                    self.wfile.flush()
                except Exception:
                    return
                time.sleep(0.002)
            else:
                stop = "eos"
        fin = {"content": "".join(written), "stop": stop, "tokens_predicted": len(written), "tokens_evaluated": toks(prompt)}
        if b.get("hold") and stop == "limit":
            fin["session"] = self.new_session("", pre + prompt + "\x02" * len(written))
        try:
            self.wfile.write(b"data: " + json.dumps({"done": [fin]}).encode() + b"\n\ndata: [DONE]\n\n")
        except Exception:
            pass


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


EPORT = free_port()
esrv = ThreadingHTTPServer(("127.0.0.1", EPORT), EngineH)
threading.Thread(target=esrv.serve_forever, daemon=True).start()

# the app, on the fake engine, with the API on and no key (and no settings file read or written)
CFG = copy.deepcopy(settings.DEFAULTS)
CFG["api"].update(enabled=True, require_key=False)
settings.load = lambda: copy.deepcopy(CFG)
R.settings.load = settings.load
saved = []
R.save_chat = lambda c: saved.append(c)
F.set_template("chatml", True)
R.STATE.update(engine_port=EPORT, status="ready", model={"id": "test", "file": "test.gguf", "bytes": 1, "path": "x"}, fit={"template": "chatml"})
R.STATE["fan"] = F.Fan(EPORT)
APORT = free_port()
asrv = ThreadingHTTPServer(("127.0.0.1", APORT), R.Handler)
threading.Thread(target=asrv.serve_forever, daemon=True).start()
time.sleep(0.2)


def call(method, path, body=None, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", APORT, timeout=30)
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    return r.status, (data if raw else json.loads(data or b"{}"))


def events(path, body):
    """-> the server-sent events of a POST, as parsed objects ("[DONE]" kept as the string)"""
    st, data = call("POST", path, body, raw=True)
    out = []
    for line in data.decode().split("\n"):
        if line.startswith("data: "):
            x = line[6:]
            out.append(x if x == "[DONE]" else json.loads(x))
    return st, out


def last_completion():
    return [b for p, b in FE["bodies"] if p == "/completion" and not b.get("read_only") and not b.get("lookup_only")][-1]


# ------------------------------------------------------------------------------------------------ the chat formats
d = P.Doc("chatml", True)
t = P.render(d, [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Be brief.\nAlways."}], {}, system_front=True)
check("chatml: the system prompt goes first, whole, as a system turn", t.startswith("<|im_start|>system\nBe brief.\nAlways.<|im_end|>\n<|im_start|>user\nHi"), t)
check("... the user's message stays open, and reply() closes it and opens the answer without thinking",
      d.reply() == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", d.reply())
d = P.Doc("inkling", False)
t = P.render(d, [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": "Q2"}], {})
check("inkling: system, then thinking effort 0, then the turns", t.startswith("<|message_system|><|content_text|>S<|end_message|>" + F.INK_EFFORT + "<|message_user|><|content_text|>Q<|end_message|><|message_model|><|content_text|>A"), t)
check("... and the reply opens the model's turn", (t + d.reply()).endswith("Q2<|end_message|><|message_model|><|content_text|>"), d.reply())
d = P.Doc("inkling", False)
P.render(d, [{"role": "user", "content": "Q"}], {})
check("inkling without a system message: the effort line comes first", d.text.startswith(F.INK_EFFORT), d.text[:80])
d = P.Doc("gemma4", False)
t = P.render(d, [{"role": "user", "content": "Q"}], {}) + d.reply()
check("gemma4: user turn, model turn", t == "<|turn>user\nQ<turn|>\n<|turn>model\n", t)
imgs = {}
c = P.content_of([{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}], imgs)
check("image_url parts become image marks with their bytes", F.IMG_RE.search(c) and list(imgs.values()) == [b"hello"], (c, imgs))

# ------------------------------------------------------------------------------------------------ contexts
st, c1 = call("POST", "/api/v1/contexts", {"messages": [{"role": "system", "content": "You help with the transcript."},
                                                         {"role": "user", "content": "Transcript:\nAlice: hello"}], "ttl_s": 60})
check("a context is made: 201 with id, tokens and limit", st == 201 and c1.get("id", "").startswith("ctx-") and c1.get("tokens") > 0 and c1.get("limit") == 8192, (st, c1))
s1 = P.CONTEXTS.items[c1["id"]].session
check("... its text was read once into a parked state", FE["sessions"].get(s1, {}).get("text", "").startswith("<|im_start|>system\nYou help"), FE["sessions"].get(s1))
st, g = call("GET", "/api/v1/contexts/" + c1["id"])
check("GET a context", st == 200 and g["id"] == c1["id"] and g["tokens"] == c1["tokens"], (st, g))
st, a = call("POST", f"/api/v1/contexts/{c1['id']}/append", {"text": "\nBob: hi Alice"})
s2 = P.CONTEXTS.items[c1["id"]].session
check("append: more tokens, a new parked state from the old one, the old one released",
      st == 200 and a["tokens"] > c1["tokens"] and s2 != s1 and s1 in FE["released"] and FE["sessions"][s2]["text"].endswith("Alice: hello\nBob: hi Alice"), (st, a, s1, s2))
st, fk = call("POST", f"/api/v1/contexts/{c1['id']}/fork", {})
check("fork: a second context on the same parked state, nothing read", st == 201 and P.CONTEXTS.items[fk["id"]].session == s2, (st, fk))
before = len(FE["released"])
F.Fan(EPORT).free_slots()
check("the app's clean-up (free_slots, heal) never releases a context's parked state", s2 not in FE["released"][before:] and s2 in FE["sessions"], FE["released"][before:])
call("POST", f"/api/v1/contexts/{fk['id']}/append", {"messages": [{"role": "user", "content": "Only the fork sees this."}]})
check("appending to the fork leaves the first context's state as it was", P.CONTEXTS.items[c1["id"]].session == s2 and s2 in FE["sessions"])

# a plain request from a context: reads only the new messages, leaves the context unchanged
n_before = len(FE["bodies"])
st, out = call("POST", "/v1/chat/completions", {"context": c1["id"], "messages": [{"role": "user", "content": "Who spoke last?"}], "max_tokens": 5})
body = last_completion()
check("a request with a context starts from its parked state and reads only its new messages",
      st == 200 and body.get("session") == s2 and body["prompt"].startswith("<|im_end|>\n<|im_start|>user\nWho spoke last?") and "Transcript" not in body["prompt"], (st, body))
check("... finish_reason length when max_tokens cut it, real token counts", out["choices"][0]["finish_reason"] == "length" and out["usage"]["completion_tokens"] == 5
      and out["usage"]["prompt_tokens"] > a["tokens"], out)
check("... and the context is unchanged", P.CONTEXTS.items[c1["id"]].session == s2 and s2 in FE["sessions"])
ctx1 = P.CONTEXTS.items[c1["id"]]
held, _, _ = P.CONTEXTS.take(ctx1)                 # a request has taken the state but not yet started from it ...
call("POST", f"/api/v1/contexts/{c1['id']}/append", {"text": "\nCarol: me too"})
check("a state a request has taken is not released by an append meanwhile", held not in FE["released"] and held in FE["sessions"])
P.CONTEXTS.let_go(held, P.Engine(EPORT))
check("... and is released once that request has its copy", held in FE["released"])
s2 = P.CONTEXTS.items[c1["id"]].session
st, out = call("DELETE", "/api/v1/contexts/" + c1["id"])
check("DELETE: the state stays while the fork... (no: the fork moved on) is released when nobody uses it", st == 200 and s2 in FE["released"], (st, out))
st, out = call("GET", "/api/v1/contexts/" + c1["id"])
check("a deleted context answers 404", st == 404, (st, out))
st, out = call("POST", "/v1/chat/completions", {"context": c1["id"], "messages": [{"role": "user", "content": "x"}]})
check("... also when a request names it, so that the client rebuilds it", st == 404, (st, out))
st, cx = call("POST", "/api/v1/contexts", {"messages": [{"role": "user", "content": "short-lived"}], "ttl_s": 1})
time.sleep(3.5)
st2, _ = call("GET", "/api/v1/contexts/" + cx["id"])
check("a context expires after ttl_s without use (404)", st == 201 and st2 == 404, (st, st2))
st, cy = call("POST", "/api/v1/contexts", {"messages": [{"role": "user", "content": "lost"}]})
P.CONTEXTS.clear()                                  # (what a model load does)
st2, _ = call("GET", "/api/v1/contexts/" + cy["id"])
check("a model load takes the contexts with it: 404", st2 == 404, st2)

# ------------------------------------------------------------------------------------------------ plain mode
st, ev = events("/v1/chat/completions", {"mode": "plain", "stream": True, "max_tokens": 40, "temperature": 0.7, "top_p": 0.9, "seed": 3,
                                         "stop": ["\n\n"], "priority": "high",
                                         "messages": [{"role": "system", "content": "SYSTEM " * 300}, {"role": "user", "content": "Hello"}]})
body = last_completion()
deltas = [e["choices"][0]["delta"].get("content", "") for e in ev if isinstance(e, dict) and e.get("choices")]
fin = [e for e in ev if isinstance(e, dict) and e.get("choices") and e["choices"][0]["finish_reason"]]
check("plain, streamed: token by token, then finish_reason and usage, then [DONE]",
      st == 200 and len(deltas) > 10 and fin and fin[0]["choices"][0]["finish_reason"] == "length" and fin[0]["usage"]["completion_tokens"] == 40 and ev[-1] == "[DONE]",
      (st, ev[-3:]))
check("... the whole system prompt, uncut, at the front", body["prompt"].startswith("<|im_start|>system\n" + "SYSTEM " * 300) or
      any(v["text"].startswith("<|im_start|>system\n" + "SYSTEM " * 300) for v in FE["sessions"].values()) or
      any(b.get("prompt", "").startswith("<|im_start|>system\n" + "SYSTEM " * 300) for p, b in FE["bodies"]), body["prompt"][:120])
check("... temperature, top_p, seed, stop and priority go to the engine", body.get("temperature") == 0.7 and body.get("top_p") == 0.9 and body.get("seed") == 3
      and body.get("stop") == ["\n\n"] and body.get("priority") == "high", body)
check("... and it is not saved as a chat", not saved)
check("... no planner or notes: one /completion, no /fork", not any(p == "/fork" for p, b in FE["bodies"]))

Fake.lane = 60                                       # a lane holds 60 tokens: a 150-token reply goes on from its parked state
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "max_tokens": 150, "messages": [{"role": "user", "content": "Write a lot."}]})
words = out["choices"][0]["message"]["content"].split(" ") if st == 200 else []
check("a reply longer than a lane goes on from the lane's parked state", st == 200 and words[:3] == ["w0", "w1", "w2"] and len(words) == 150
      and words[-1] == "w149" and out["usage"]["completion_tokens"] == 150 and out["choices"][0]["finish_reason"] == "length", (st, words[-3:], out.get("usage")))
check("... and the parked states it went through are released", not any(v["text"].count("\x02") for v in FE["sessions"].values()), FE["sessions"])
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": [{"role": "user", "content": "x " * 400}], "max_tokens": 5})
check("a prompt longer than a lane is read into a parked state first, then written from it", st == 200 and out["usage"]["completion_tokens"] == 5
      and last_completion().get("session", -1) >= 0, (st, out))
Fake.lane = 400
Fake.reply = lambda b, text: "short reply"
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": [{"role": "user", "content": "Hi"}], "store": True})
check("finish_reason stop when the model ends it; \"store\": true keeps it as a chat", st == 200 and out["choices"][0]["finish_reason"] == "stop"
      and out["choices"][0]["message"]["content"] == "short reply" and saved and saved[-1]["messages"][-1]["content"] == "short reply", (st, out))
Fake.reply = None

# a closed connection frees the lane at once, also while the prompt is being read
Fake.read_delay = 3.0
FE["cancel_calls"].clear()
s = socket.create_connection(("127.0.0.1", APORT))
req = json.dumps({"mode": "plain", "stream": True, "messages": [{"role": "user", "content": "slow"}]}).encode()
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:" + str(APORT).encode() + b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(req)).encode() + b"\r\n\r\n" + req)
time.sleep(0.6)
t_close = time.time()
s.close()
time.sleep(0.8)
calls = list(FE["cancel_calls"])
check("closing the connection while the prompt is read tells the engine at once (/cancel by tag)", calls and calls[0][1] - t_close < 0.6, calls)
# ... also a prompt longer than a lane, which is read into a parked state of its own first
Fake.lane = 60
FE["cancel_calls"].clear()
s = socket.create_connection(("127.0.0.1", APORT))
req = json.dumps({"mode": "plain", "stream": True, "messages": [{"role": "user", "content": "long " * 400}]}).encode()
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:" + str(APORT).encode() + b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(req)).encode() + b"\r\n\r\n" + req)
time.sleep(0.6)
t_close = time.time()
s.close()
time.sleep(0.8)
calls = list(FE["cancel_calls"])
reads = [b for p, b in FE["bodies"] if p == "/completion" and b.get("read_only") and b.get("tag")]
check("... also while a prompt longer than a lane is read into its own parked state (the read carries the tag)",
      calls and calls[0][1] - t_close < 0.6 and reads and calls[0][0] == reads[-1]["tag"], (calls, [r.get("tag") for r in reads]))
Fake.lane = 400
Fake.read_delay = 0.0

# errors come as an error event, never as answer text
st, ev = events("/v1/chat/completions", {"mode": "plain", "stream": True, "messages": [{"role": "user", "content": "x " * 40000}]})
check("a failure in a stream comes as an error event", any(isinstance(e, dict) and "error" in e for e in ev)
      and not any(isinstance(e, dict) and e.get("choices") and "error" in str(e["choices"][0]["delta"].get("content", "")) for e in ev), ev[:2])
Fake.v5 = False
n0 = len([1 for p, b in FE["bodies"] if p == "/completion"])
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": [{"role": "user", "content": "x"}]})
check("an engine older than version 5: 501 that says so, before anything is written", st == 501 and "version 5" in out["error"]["message"]
      and n0 == len([1 for p, b in FE["bodies"] if p == "/completion"]), (st, out))
Fake.v5 = True
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": [{"role": "user", "content": "x"}], "priority": "urgent"})
check("a wrong priority is refused (400)", st == 400, (st, out))

# plain requests are not held back by parallel_max (their own limit is plain_max)
CFG["api"]["parallel_max"] = 1
r1 = R.GATE.join(chat="busy", cap=1, source="api")
R.GATE.wait(r1)
st, out = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": [{"role": "user", "content": "x"}], "max_tokens": 3})
check("a plain request runs while an answer holds parallel_max's one place", st == 200, (st, out))
R.GATE.leave(r1) if hasattr(R.GATE, "leave") else R.GATE.done(r1)

# ------------------------------------------------------------------------------------------------ JSON replies
Fake.reply = lambda b, text: '"city": "Oslo", "n": 3} and then some chatter'
st, out = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Give JSON"}], "response_format": {"type": "json_object"}})
check("json_object: the reply is the object alone (opened with {, ended when it closes)", st == 200 and json.loads(out["choices"][0]["message"]["content"]) == {"city": "Oslo", "n": 3}, (st, out))
sch = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "required": ["city", "pop"], "properties": {"pop": {"type": "integer"}}}}}
st, out = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Give JSON"}], "response_format": sch})
check("json_schema: a reply that misses a required key is written again, then refused (422)", st == 422 and "pop" in out["error"]["message"], (st, out))
check("schema check: types, enum, items", P.schema_errors({"a": [1, "x"]}, {"properties": {"a": {"items": {"type": "integer"}}}}) != "" and
      P.schema_errors({"a": "b"}, {"properties": {"a": {"enum": ["b"]}}}) == "", "")
Fake.reply = None

# ------------------------------------------------------------------------------------------------ batches
st, cb = call("POST", "/api/v1/contexts", {"messages": [{"role": "user", "content": "A long document ..."}]})
Fake.reply = lambda b, text: " ".join(["x"] * 300)
holder = {}


def run_batch():
    holder["r"] = events("/api/v1/batch", {"context": cb["id"], "priority": "low", "requests": [
        {"id": "a", "messages": [{"role": "user", "content": "Summary?"}], "max_tokens": 5},
        {"id": "b", "messages": [{"role": "user", "content": "Title?"}], "max_tokens": 300},
        {"id": "c", "messages": [{"role": "user", "content": "Keywords?"}], "max_tokens": 4, "temperature": 0.2}]})
th = threading.Thread(target=run_batch)
th.start()
time.sleep(0.25)
bid = next(iter(R.BATCHES), None)
st2, cn = call("POST", f"/api/v1/batch/{bid}/cancel", {"id": "b"}) if bid else (None, None)
th.join(20)
st, ev = holder.get("r", (None, []))
dones = {e["id"]: e for e in ev if isinstance(e, dict) and e.get("done") and "id" in e}
check("batch: one connection, a first event with its id, deltas and a done per request, [DONE]",
      st == 200 and ev and ev[0].get("batch") == bid and set(dones) == {"a", "b", "c"} and ev[-1] == "[DONE]"
      and any(e.get("id") == "a" and "delta" in e for e in ev if isinstance(e, dict)), (st, ev[:2], list(dones)))
check("... cancelling one by its id ends only that one", st2 == 200 and cn.get("cancelled") == 1 and dones.get("b", {}).get("finish_reason") == "cancelled"
      and dones.get("a", {}).get("finish_reason") == "length" and dones["a"]["usage"]["completion_tokens"] == 5, (st2, cn, dones))
check("... the batch's priority goes to each request", all(b.get("priority") == "low" for p, b in FE["bodies"][-12:] if p == "/completion" and not b.get("read_only") and "session" in b))
Fake.reply = None

# ------------------------------------------------------------------------------------------------ load options, status
FT = R.fit
keep_fit = {k: getattr(FT, k) for k in ("load_fits", "probe_budget", "card", "workout", "pass_ms_warm", "all_ms", "spec_s", "holders", "all_ok", "moe_split")}
keep_eng = {k: getattr(FT.eng, k) for k in ("start", "stop", "pid")}
keep_open, trail, kept = FT.urllib.request.urlopen, [], {"lanes": 32}


class Refit(Exception):
    pass


def fake_budget(path, common, *a, **k):
    if "start" in [t[0] for t in trail]:          # (the second time: a refit)
        trail.append(("budget", dict(common)))
        raise Refit()
    return {"vault": 34}


FT.load_fits = lambda: {FT.fit_key(__file__, False, 16384, None, 1000, 32): {"lanes": kept["lanes"], "ctx_extra": 16384, "pass_ms_8": 15.0, "pass_ms_all": 25.0, "per_lane_mb": 65}}
FT.probe_budget, FT.card, FT.workout = fake_budget, (lambda: (9000, 24564)), (lambda *a, **k: 1.0)
FT.pass_ms_warm, FT.all_ms, FT.spec_s = (lambda *a, **k: 15.0), (lambda *a, **k: 25.0), (lambda *a, **k: None)
FT.holders, FT.all_ok, FT.moe_split = (lambda *a: []), (lambda *a: True), (lambda *a, **k: None)
FT.eng.start, FT.eng.pid = (lambda **k: trail.append(("start", k))), (lambda *a: 1)
FT.eng.stop = lambda *a: trail.append(("stop",))
FT.urllib.request.urlopen = lambda *a, **k: __import__("io").BytesIO(b"{}")
try:
    out = FT.fit(__file__, ctx_extra=16384, margin=1000, lanes_max=32, say=lambda *a: None)
    check("a kept fit at a program's lane maximum is not fitted again, however much the card has free", out.get("cached") and out["lanes"] == 32, out)
    kept["lanes"] = 19
    trail.clear()
    try:
        FT.fit(__file__, ctx_extra=16384, margin=1000, lanes_max=32, say=lambda *a: None)
    except Refit:
        pass
    check("... below it, it is: the engine stopped first, with the context and the parked states asked for",
          [t[0] for t in trail] == ["start", "stop", "budget"] and trail[2][1]["ctx_extra"] == 16384 and trail[2][1]["vault"] != 34, trail)
finally:
    for k, v in keep_fit.items():
        setattr(FT, k, v)
    for k, v in keep_eng.items():
        setattr(FT.eng, k, v)
    FT.urllib.request.urlopen = keep_open
img = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}]}]
Fake.vision = False
s0, r0 = call("POST", "/v1/chat/completions", {"mode": "plain", "messages": img, "max_tokens": 5})
check("an image for a model loaded without vision: 400, and how to load it", s0 == 400 and "without vision" in json.dumps(r0), (s0, r0))
s0, r0 = call("POST", "/api/v1/contexts", {"messages": img})
check("... in a context too", s0 == 400 and "without vision" in json.dumps(r0), (s0, r0))
Fake.vision = True
o, bad = R.load_options({"lanes": 32, "context": 16384, "margin_mb": 1500, "vision": False, "drafting": False})
check("load options are read", bad is None and o == {"lanes": 32, "context": 16384, "margin_mb": 1500, "vision": False, "drafting": False}, (o, bad))
check("... and wrong ones refused", R.load_options({"lanes": "many"})[1] and R.load_options({"context": 100})[1] and R.load_options({"vision": "yes"})[1])
import tempfile        # noqa: E402
with tempfile.TemporaryDirectory() as td:
    def put(n, k=1):
        open(os.path.join(td, n), "wb").write(b"x" * (k * 2**20))
        return os.path.join(td, n)
    vm = {"id": "t:vis", "file": "m.gguf", "path": put("m.gguf"), "bytes": 2**20, "repo": "t"}
    old_state, R.STATE_FILE = R.STATE_FILE, os.path.join(td, "state.json")
    old_load, engine_on = R.settings.load, {"v": True}
    R.settings.load = lambda *a, **k: {**old_load(*a, **k), "engine": {**old_load(*a, **k)["engine"], "vision": engine_on["v"]}}
    try:
        base = lambda x: os.path.basename(x or "") or None
        check("vision: a model without a projector", R.vision_pick(vm) is None and R.vision_info(vm)["vision_files"] == [] and not R.vision_info(vm)["vision_on"])
        put("m-mmproj-Q8_0.gguf", 2)
        put("m-mmproj-BF16.gguf", 3)
        check("... projectors downloaded later are found, the 16-bit one first", [x["file"] for x in R.vision_info(vm)["vision_files"]] == ["m-mmproj-BF16.gguf", "m-mmproj-Q8_0.gguf"]
              and R.vision_info(vm)["vision_files"][0]["mb"] == 3, R.vision_info(vm))
        check("... a load picks one, the other, or none", (base(R.vision_pick(vm, True)), base(R.vision_pick(vm, "M-mmproj-q8_0.gguf")), R.vision_pick(vm, False)) == ("m-mmproj-BF16.gguf", "m-mmproj-Q8_0.gguf", None))
        engine_on["v"] = False
        check("... without a choice of its own the setting decides", R.vision_pick(vm) is None)
        R.save_state({"vision": {"t:vis": "m-mmproj-Q8_0.gguf"}})
        check("... the model's own choice goes before the setting", base(R.vision_pick(vm)) == "m-mmproj-Q8_0.gguf")
        engine_on["v"] = True
        R.save_state({"vision": {"t:vis": False}})
        check("... also when it is off", R.vision_pick(vm) is None and R.vision_info(vm)["vision_on"] is False and base(R.vision_pick(vm, True)) == "m-mmproj-BF16.gguf")
        k = lambda n: R.fit.fit_key(vm["path"], mmproj=os.path.join(td, n))
        check("... a smaller projector keeps a fit of its own", "|vision" in k("m-mmproj-BF16.gguf") and "|vision:" not in k("m-mmproj-BF16.gguf") and "|vision:m-mmproj-q8_0.gguf" in k("m-mmproj-Q8_0.gguf"))
        old_models, old_now, old_lm = R.STATE["models"], {x: R.STATE.get(x) for x in ("model", "status", "fit", "load_opts", "load_opts_model")}, R.load_model
        loads = []
        R.load_model = lambda *a, **kw: loads.append(a)
        try:
            R.STATE["models"] = [vm]
            s1, r1 = call("POST", "/api/v1/models/load", {"model": "t:vis", "vision": "other-mmproj.gguf"})
            check("API load: a projector the model does not have is refused, with the ones it has", s1 == 400 and "m-mmproj-BF16.gguf" in json.dumps(r1) and not loads, (s1, r1))
            s2, r2 = call("POST", "/api/v1/models/load", {"model": "t:vis", "vision": "m-mmproj-Q8_0.gguf"})
            time.sleep(0.2)
            check("... one it has is loaded", s2 == 202 and loads and loads[-1][3] == {"vision": "m-mmproj-Q8_0.gguf"}, (s2, r2, loads))
            s3, r3 = call("GET", "/api/v1/models")
            mi = next(x for x in r3["models"] if x["id"] == "t:vis")
            check("API models: the projectors and what a load would use", mi["vision"] is True and len(mi["vision_files"]) == 2 and mi["vision_on"] is False and mi["vision_pick"] is None, mi)
            # the page's choice: kept for the model; the loaded model is loaded again with the program's other options
            R.STATE.update(model=vm, status="ready", fit={"vision": False}, load_opts={"lanes": 32, "vision": False}, load_opts_model="t:vis")
            loads.clear()
            s4, r4 = call("POST", "/api/vision", {"id": "t:vis", "vision": True})
            time.sleep(0.2)
            check("the app's choice loads the model again, keeping the lanes a program asked for", s4 == 200 and r4["reloading"] and loads and loads[-1][3] == {"lanes": 32}
                  and json.load(open(R.STATE_FILE, encoding="utf8"))["vision"]["t:vis"] is True, (s4, r4, loads))
            R.STATE.update(fit={"vision": True, "vision_file": "m-mmproj-BF16.gguf"})
            loads.clear()
            s5, r5 = call("POST", "/api/vision", {"id": "t:vis", "vision": True})
            check("... and not when it is already loaded so", s5 == 200 and not r5["reloading"] and not loads, (s5, r5))
            s6, r6 = call("POST", "/api/vision", {"id": "t:vis", "vision": "no.gguf"})
            check("... a projector it does not have is refused", s6 == 400, (s6, r6))
        finally:
            R.load_model = old_lm
            R.STATE.update(models=old_models, **old_now)
    finally:
        R.STATE_FILE, R.settings.load = old_state, old_load
check("a projector on the processor keeps a fit of its own", R.fit.fit_key(__file__, mmproj="x-mmproj-BF16.gguf", mmproj_cpu=True).count("|vision|cpu") == 1
      and "|cpu" not in R.fit.fit_key(__file__, mmproj="x-mmproj-BF16.gguf"))
check("load options: vision_cpu true or false, anything else refused", R.load_options({"vision_cpu": True}) == ({"vision_cpu": True}, None)
      and R.load_options({"vision_cpu": "yes"})[0] is None)
check("a lane maximum keeps its fit apart from the model's own", R.fit.fit_key(__file__, lanes_max=24).endswith("|max24") and "|max" not in R.fit.fit_key(__file__))
st, s = call("GET", "/api/v1/status")
check("status: free lanes, context limit and use, free context places, vision, template, GPU memory, load progress",
      st == 200 and s["lanes_free"] == 16 and s["context"]["limit"] == 8192 and s["context"]["contexts"] == 1
      and s["context_places"]["slots"] == 20 and s["vision"] is True and s["template"] == "chatml" and "gpu" in s and "load" in s and s["top_p"] is True, s)
R.STATE["refit"] = {"state": "pending", "at": time.time() + 10, "why": "other programs took more of the card"}
st, s = call("GET", "/api/v1/status")
R.STATE["refit"] = None
check("status: a refit said ahead, with its seconds and why", st == 200 and s["refit"] == "pending" and 8 < s["refit_in_s"] <= 10 and s["refit_why"], s.get("refit"))
st, s = call("GET", "/api/v1/status")
check("... and none otherwise", s["refit"] is None and s["refit_in_s"] is None, s.get("refit"))
c = http.client.HTTPConnection("127.0.0.1", APORT, timeout=10)
c.request("GET", "/api/v1/status/events")
r = c.getresponse()
line = r.fp.readline()
check("status events: the status at once as a server-sent event", r.status == 200 and line.startswith(b"data: {") and b'"lanes_free"' in line, line[:80])
c.close()

# a load stops plain requests first and waits for them
cancel = threading.Event()
R.GATE.plain_enter(cancel)
check("a plain request counts as the engine in use (a load waits)", R.GATE.locked())
R.GATE.stop_all()
check("... and stop_all ends it", cancel.is_set())
R.GATE.plain_exit(cancel)
check("... and the engine is free again after it", not R.GATE.locked())

# a weight type the engine does not read (PrismML's PQ2_0, type 142): refused with the reason, before the engine stops;
# their PTQ1_0 (143) is read since 28 Nov
import struct, models as MD   # noqa: E402


def tiny_gguf(path, types):
    def st(x):
        x = x.encode()
        return struct.pack("<Q", len(x)) + x
    out = b"GGUF" + struct.pack("<IQQ", 3, len(types), 1) + st("general.architecture") + struct.pack("<I", 8) + st("qwen35")
    for i, t in enumerate(types):
        out += st(f"blk.{i}.w") + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<I", t) + struct.pack("<Q", i * 32)
    open(path, "wb").write(out + b"\0" * (64 * len(types) + 64))


def fake_engine(d, ptq1):
    """An engine folder whose ggml-base library holds PTQ1_0 (the engine of 0.9.3 on) or not (an older one)."""
    os.makedirs(d, exist_ok=True)
    for f in ("ggml-base.dll", "libggml-base.so"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            os.remove(p)
    open(os.path.join(d, "ggml-base.dll" if os.name == "nt" else "libggml-base.so"), "wb").write(
        b"MZ\0\0q2_0\0" + (b"ptq1_0\0" if ptq1 else b"") + b"\0" * 64)
    os.environ["RAPIDLI_ENGINE_DIR"] = d


import downloads as DL   # noqa: E402
DL_not_read = DL.not_read
keep_engine_dir = os.environ.get("RAPIDLI_ENGINE_DIR")
with tempfile.TemporaryDirectory() as td:
    good, odd, ptq = os.path.join(td, "M-Q2_0.gguf"), os.path.join(td, "M-PQ2_0.gguf"), os.path.join(td, "M-PTQ1_0.gguf")
    tiny_gguf(good, [1, 41])
    tiny_gguf(odd, [1, 142])
    tiny_gguf(ptq, [1, 143])
    fake_engine(os.path.join(td, "new"), True)
    check("a model's weight types are read: none foreign", MD.foreign_types(good) == [])
    check("... PQ2_0's type 142 is", MD.foreign_types(odd) == [142], MD.foreign_types(odd))
    check("... PTQ1_0's type 143 is read by an engine that has it", MD.foreign_types(ptq) == [], MD.foreign_types(ptq))
    fake_engine(os.path.join(td, "old"), False)
    check("... and not by an older engine (0.9.2's)", MD.foreign_types(ptq) == [143], MD.foreign_types(ptq))
    why = R.cannot_load({"id": "r:M-PTQ1_0", "file": "M-PTQ1_0.gguf", "repo": "r", "path": ptq, "foreign": [143], "chat": True})
    check("... which says to get the newer engine", why and "0.9.3" in why, why)
    check("... its PTQ1_0 files are left out of Get models", DL_not_read("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf") == "PTQ1_0")
    fake_engine(os.path.join(td, "none"), False)
    os.remove(os.path.join(td, "none", "ggml-base.dll" if os.name == "nt" else "libggml-base.so"))
    check("... no engine installed: PTQ1_0 is not offered either", MD.PTQ1_0 not in MD.engine_types())
    fake_engine(os.path.join(td, "new"), True)
    check("... an engine put in while Rapidli runs is seen", MD.PTQ1_0 in MD.engine_types()
          and DL_not_read("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf") == "")
    keep_models, keep_state = R.STATE["models"], {k: R.STATE.get(k) for k in ("status", "model", "message", "load")}
    mo = {"id": "r:M-PQ2_0", "file": "M-PQ2_0.gguf", "repo": "r", "path": odd, "foreign": [142], "chat": True, "bytes": 1}
    mg = {"id": "r:M-Q2_0", "file": "M-Q2_0.gguf", "repo": "r", "path": good, "foreign": [], "chat": True, "bytes": 1}
    R.STATE["models"] = [mo, mg]
    try:
        why = R.cannot_load(mo)
        check("a model in a type the engine cannot read is refused with the type and what loads instead",
              why and "PQ2_0" in why and "M-Q2_0" in why, why)
        check("... one it reads is not", R.cannot_load(mg) is None)
        stopped = []
        keep_stop = R.eng.stop
        R.eng.stop = lambda *a: stopped.append(a)
        R.STATE.update(status="ready", model=mg)
        try:
            R.load_model(mo, opts=None)
        finally:
            R.eng.stop = keep_stop
        check("... the model in use keeps running (its engine is not stopped)", not stopped and R.STATE["status"] == "ready"
              and R.STATE["model"] is mg, (stopped, R.STATE["status"]))
    finally:
        R.STATE["models"] = keep_models
        R.STATE.update(keep_state)
    # Get models: files the engine cannot read are not listed, and their download is refused
    check("PrismML's PQ2_0 and PQ1_0 are known by their names", DL_not_read("Ternary-Bonsai-2.5-27B-PQ2_0.gguf") == "PQ2_0"
          and DL_not_read("M-PQ1_0.gguf") == "PQ1_0")
    check("... the usual quantizations and PTQ1_0 (with the newer engine) are not",
          not any(DL_not_read(f"M-{q}.gguf") for q in ("Q2_0", "Q4_K_M", "IQ2_XXS", "Q8_0", "BF16", "TQ1_0", "UD-Q4_K_XL", "PTQ1_0-mtp")))
    fake_engine(os.path.join(td, "old"), False)
    try:
        DL.start("o/r", "M-PTQ1_0-mtp.gguf", tempfile.gettempdir())
        refused = ""
    except ValueError as e:
        refused = str(e)
    check("... a PTQ1_0 download with an older engine is refused, saying which engine reads it", "0.9.3" in refused, refused)
if keep_engine_dir is None:
    os.environ.pop("RAPIDLI_ENGINE_DIR", None)
else:
    os.environ["RAPIDLI_ENGINE_DIR"] = keep_engine_dir
keep_unread = DL.unreadable
DL.unreadable = lambda repo, file, token="": ["type 150"] if "odd" in file else []
try:
    try:
        DL.start("o/r", "M-PQ2_0.gguf", tempfile.gettempdir())
        refused = ""
    except ValueError as e:
        refused = str(e)
    check("a download of a PQ2_0 file is refused with the reason", "PQ2_0" in refused and "cannot read" in refused, refused)
    try:
        DL.start("o/r", "M-odd-Q4_0.gguf", tempfile.gettempdir())
        refused = ""
    except ValueError as e:
        refused = str(e)
    check("... and one whose tensors hold a type the engine does not read, whatever its name", "type 150" in refused, refused)
finally:
    DL.unreadable = keep_unread
# The context menu's sizes: counted from the room on the card when a program held the lanes below what fits
import fit as FIT   # noqa: E402
o = {x["ctx"]: x["lanes"] for x in FIT.ctx_options(FIT.CONTEXTS, 16, 16384, 0.0656, 64.6, 176, 1848)}
check("a 16-lane load with room on the card offers 32k", o[32768] >= 8 and o[16384] == 16 and o[8192] > 24 and o[65536] == 0, o)
o = {x["ctx"]: x["lanes"] for x in FIT.ctx_options(FIT.CONTEXTS, 16, 16384, 0.0656, 64.6, 176, 0)}
check("... and without spare room, as before", o[8192] == 24 and o[32768] == 0, o)
# The watchdog: slow passes while long prompts are read are not taken for spilled memory
sp = R.spill_pace
check("8 long prompts at once, 87 ms against 16, 3.9 GB free: no reload", not sp(60, 60 * 87, 16, 3893, True))
check("... nor with 1.5 GB free while prompts are read", not sp(60, 60 * 96, 23, 1500, True))
check("a spill while only writing, 1.5 GB free: reloaded", sp(60, 60 * 96, 23, 1500, False))
check("... and a crawl while reading, 1.5 GB free", sp(60, 60 * 300, 23, 1500, True))
check("... but never with 3 GB or more free", not sp(60, 60 * 300, 23, 3000, False))

# A refit keeps the context asked for, counts its lanes from the fit's numbers, and is said ahead in the status
ac = FIT.asked_ctx
check("a probe cut 16k to 8k, 3.1 GB free beside it with a 3 GB margin: 16k kept", ac(16384, 8192, 0.0625, 3111, 3000) == 16384)
check("... with 1.8 GB free: 8k (half the margin stays free)", ac(16384, 8192, 0.0625, 1800, 3000) == 8192)
check("... 64k asked, 3 GB free: the largest size in between that fits, 32k", ac(65536, 8192, 0.0625, 3000, 1000) == 32768)
check("... nothing cut: the probe's", ac(16384, 16384, 0.0625, 100, 3000) == 16384)
rl = R.refit_lanes
check("refit lanes: 14 lanes, 3.4 GB short of the margin and 350 MB moved to the PC: 8", rl({"per_lane_mb": 64.6, "lanes": 14}, 1500, 4879, 350) == 8)
check("... 40 lanes, 1 GB short: 26", rl({"per_lane_mb": 64.6, "lanes": 40}, 2000, 3000) == 26)
check("... not short (slowed down all the same): a tenth fewer", rl({"per_lane_mb": 64.6, "lanes": 40}, 5000, 3000) == 36)
check("... 8 lanes, or no numbers, or experts in the PC's memory: a full refit", rl({"per_lane_mb": 64.6, "lanes": 8}, 0, 3000) is None
      and rl({"lanes": 40}, 0, 3000) is None and rl({"per_lane_mb": 64.6, "lanes": 40, "moe": {"x": 1}}, 0, 3000) is None)
_old = {k: R.STATE.get(k) for k in ("model", "status", "refit")}
_m = {"id": "t:refit"}
try:
    R.STATE.update(model=_m, status="ready")
    t0 = time.time()
    ok = R.refit_notice(_m, "why", wait=0.4)
    check("refit notice: pending for its seconds, then running", ok and time.time() - t0 >= 0.4 and R.STATE["refit"]["state"] == "running", R.STATE.get("refit"))
    threading.Timer(0.15, lambda: R.STATE.update(status="loading")).start()
    ok = R.refit_notice(_m, "why", wait=2)
    check("... none when the model is loaded meanwhile", not ok and R.STATE["refit"] is None)
finally:
    R.STATE.update(**_old)
# a restart loads the model with the options of the last load made through the API
import tempfile as _tf   # noqa: E402
_td = _tf.mkdtemp()
_keep = (R.STATE_FILE, R.model_list, R.engine_stats, R.load_model, R.settings.load, R.STATE["models"], R.STATE["status"])
_loads = []
try:
    R.STATE_FILE = os.path.join(_td, "state.json")
    R.model_list = lambda *a, **kw: None
    R.engine_stats = lambda *a, **kw: None
    R.load_model = lambda *a, **kw: _loads.append(a)
    R.settings.load = lambda: {"engine": {}}
    R.STATE["models"] = [{"id": "t:last", "path": os.path.join(_td, "last.gguf"), "label": "last"}]
    R.save_state({"model": "t:last", "load_opts": {"lanes": 16, "context": 16384, "margin_mb": 3000, "vision": True}})
    R.STATE["status"] = "starting"
    R.startup()
    time.sleep(0.2)
    check("startup: the last API load's model and options", _loads and _loads[-1][0]["id"] == "t:last"
          and _loads[-1][3] == {"lanes": 16, "context": 16384, "margin_mb": 3000, "vision": True}, _loads)
    R.save_state({"model": "t:last", "load_opts": None})
    R.STATE["status"] = "starting"
    _loads.clear()
    R.startup()
    time.sleep(0.2)
    check("... a load chosen in the app saved none: the settings", _loads and _loads[-1][3] is None, _loads)
finally:
    R.STATE_FILE, R.model_list, R.engine_stats, R.load_model, R.settings.load, R.STATE["models"], R.STATE["status"] = _keep

# speech input (app/listen.py): pieces of 16 kHz 16-bit speech -> text; refused when odd or too long, nothing for a click
import listen as L   # noqa: E402
for bad, label in ((b"\0", "an odd number of bytes"), (b"\0\0" * (L.MAX_S * L.RATE + 1), f"more than {L.MAX_S} s")):
    try:
        L.transcribe(bad)
        refused = False
    except ValueError:
        refused = True
    check(f"speech input: a piece of {label} is refused", refused)
check("... under a tenth of a second is nothing (no model needed)", L.transcribe(b"\0\0" * 800) == "")
_keep_av = L.available
L.available = lambda: "Speech input needs two Python packages"
check("... without its packages it says so and does not load", L.status() == {"available": False, "state": "off",
      "why": "Speech input needs two Python packages", "model": L.NAME, "install": L.INSTALL} and L.warm()["available"] is False)
check("... with the install command of this system", L.INSTALL.startswith("py " if os.name == "nt" else "python3 ")
      and L.INSTALL.endswith("pip install onnx-asr onnxruntime"), L.INSTALL)
try:
    L.transcribe(b"\0\0" * L.RATE)
    said = ""
except RuntimeError as e:
    said = str(e)
check("... and a piece sent then is answered with what to install", "Python packages" in said, said)
L.available = _keep_av
check("... a sentence that opens like a question gets its question mark",
      L.punctuate("Can you write a summary of the meeting. And list the action items.") == "Can you write a summary of the meeting? And list the action items."
      and L.punctuate("What is the capital of France. Thanks.") == "What is the capital of France? Thanks."
      and L.punctuate("Prečo to nefunguje.") == "Prečo to nefunguje?")
check("... exclamations, commands and clauses keep their full stops",
      all(L.punctuate(t) == t for t in ("What a day.", "When you are done, call me.", "Do it now.", "Have a look.", "Write me a story.", "Is it...")))
print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: " + "; ".join(FAILED))
sys.exit(1 if FAILED else 0)
