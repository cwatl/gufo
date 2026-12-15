#!/usr/bin/env python3
"""Check Gemma 4 12B on this Gufo package: every 12B file, with and without its MTP drafter.

Synthetic text only; nothing is sent anywhere except to Gufo on 127.0.0.1 (and, if no 12B
drafter is on this computer, one download of Unsloth's from Hugging Face). For each Gemma 4 12B
GGUF in LM Studio's folders or beside this script:
  1. Chat template: render the Gemma 4 extension's 23 golden conversations with the file's own
     template and compare them with the template the extension is qualified on (the one Gufo
     uses in place of an unqualified template). Needs jinja2; skipped without it.
  2. Without the drafter: read a ~10,000-token prompt, write a short reply, then a ~300-token
     column greedily and once sampled (Gemma's defaults).
  3. With the drafter: the same, plus whether the greedy column matches step 2's.
Speeds come from Gufo's own per-request log lines. Writes gemma12b-check-<time>.txt, the
templates (gemma12b-template-<file>.jinja) and Gufo's logs beside this file.
Python standard library, plus jinja2 for step 1.
"""
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVED = "gemma-4-12b-gufo-check"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LINES = []
DRAFTER_REPO = "unsloth/gemma-4-12b-it-GGUF"
DRAFTER_NAMES = ("mtp-gemma-4-12b-it.gguf", "MTP/mtp-gemma-4-12b-it-Q8_0.gguf", "mtp-gemma-4-12B-it.gguf")
DRAFTER_HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GufoTest"
GEMMA_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 7}


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


# ------------------------------------------------------------------ GGUF metadata
_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_metadata(path):
    """Header key/values of a GGUF file. Arrays longer than 64 become a '<n items>' note."""
    meta = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)
            _, count = struct.unpack("<QQ", f.read(16))

            def string():
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            def scalar(kind):
                fmt = _FMT[kind]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

            def value(kind):
                if kind in _FMT:
                    return scalar(kind)
                if kind == 8:
                    return string()
                if kind == 9:
                    inner, n = struct.unpack("<IQ", f.read(12))
                    if inner in _FMT:
                        if n <= 64:
                            return [scalar(inner) for _ in range(n)]
                        f.seek(n * struct.calcsize(_FMT[inner]), 1)
                    elif inner == 8:
                        if n <= 64:
                            return [string() for _ in range(n)]
                        for _ in range(n):
                            (m,) = struct.unpack("<Q", f.read(8))
                            f.seek(m, 1)
                    else:
                        raise ValueError(f"nested GGUF array type {inner}")
                    return f"<{n} items>"
                raise ValueError(f"unknown GGUF value type {kind}")

            for _ in range(count):
                key = string()
                (kind,) = struct.unpack("<I", f.read(4))
                meta[key] = value(kind)
    except (OSError, ValueError, struct.error) as exc:
        say(f"  (could not read {Path(path).name}'s metadata: {exc})")
        return None
    return meta


def describe(meta, prefix):
    keys = ("block_count", "embedding_length", "embedding_length_out", "feed_forward_length",
            "attention.head_count", "attention.head_count_kv", "attention.key_length",
            "attention.key_length_swa", "attention.sliding_window", "attention.shared_kv_layers",
            "nextn_predict_layers")
    parts = []
    for key in keys:
        if prefix + key in meta:
            v = meta[prefix + key]
            if isinstance(v, list) and len(set(v)) <= 3:
                v = "/".join(str(x) for x in sorted(set(v), key=v.index)) + f" ({len(v)} layers)"
            parts.append(f"{key}={v}")
    return ", ".join(parts)


# ------------------------------------------------------------------ finding files
def gufo_exe():
    # A Gufo package's own gufo.exe first: the check run from a new build tests that build.
    for candidate in (HERE / "gufo.exe", HERE.parent / "gufo.exe", HERE / "bin" / "gufo.exe"):
        if candidate.is_file():
            return candidate
    root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SessionScribe" / "Gufo" / "gufo.json"
    try:
        exe = Path(json.loads(root.read_text(encoding="utf-8"))["exe"])
        if exe.is_file():
            return exe
    except (OSError, ValueError, KeyError):
        pass
    raise SystemExit("No gufo.exe found beside this script or in SessionScribe's Gufo setup.")


def model_dirs():
    home = Path.home()
    dirs = [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models", HERE, DRAFTER_HOME]
    try:
        settings = json.loads((home / ".lmstudio" / "settings.json").read_text(encoding="utf-8"))
        if settings.get("downloadsFolder"):
            dirs.insert(0, Path(settings["downloadsFolder"]))
    except (OSError, ValueError):
        pass
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def find_files():
    """(12B targets, 12B drafters, Gemma 4 files with the qualified template), by GGUF metadata."""
    targets, drafters, others = [], [], []
    seen = set()
    for base in model_dirs():
        recurse = base not in (HERE, DRAFTER_HOME)
        for path in (Path(base).rglob("*.gguf") if recurse else Path(base).glob("*.gguf")):
            name = path.name.lower()
            if path.resolve() in seen or "gemma" not in name or name.startswith("mmproj"):
                continue
            seen.add(path.resolve())
            if "12b" not in name:
                others.append(path)
                continue
            meta = gguf_metadata(path)
            if not meta:
                continue
            arch = meta.get("general.architecture")
            if arch == "gemma4" and meta.get("gemma4.embedding_length") == 3840:
                targets.append((path, meta))
            elif arch == "gemma4-assistant" and meta.get("gemma4-assistant.embedding_length_out") == 3840:
                drafters.append((path, meta))
    return sorted(targets), sorted(drafters), sorted(others)


def download_drafter():
    """Unsloth's 12B MTP drafter (Q8_0, about 0.3 GB) into %LOCALAPPDATA%\\GufoTest."""
    try:
        sys.path.insert(0, str(HERE))
        from gufo_test import download  # resumes, checks Hugging Face's SHA-256 and size
    except ImportError:
        download = None
    for name in DRAFTER_NAMES:
        url = f"https://huggingface.co/{DRAFTER_REPO}/resolve/main/{name}"
        dest = DRAFTER_HOME / Path(name).name
        say(f"  downloading {DRAFTER_REPO}/{name} ...")
        try:
            if download:
                download(url, dest)
            else:
                with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
        except urllib.error.HTTPError as exc:
            say(f"  {name}: HTTP {exc.code}")
            continue
        except (OSError, SystemExit) as exc:
            say(f"  {name}: download failed ({exc})")
            continue
        meta = gguf_metadata(dest)
        if meta and meta.get("general.architecture") == "gemma4-assistant":
            return dest, meta
        say(f"  {dest.name} is not a gemma4-assistant GGUF")
    return None, None


# ------------------------------------------------------------------ chat template
def template_check(target, meta, reference):
    source = meta.get("tokenizer.chat_template")
    if not isinstance(source, str):
        say("  template: none in the file")
        return None
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    saved = HERE / f"gemma12b-template-{target.stem}.jinja"
    saved.write_text(source, encoding="utf-8", newline="\n")
    try:
        spec = json.loads((HERE / "gemma4_template_goldens.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        say(f"  template: sha256 {digest[:16]}…; saved as {saved.name}; gemma4_template_goldens.json missing")
        return None
    if digest == spec["template_sha256"]:
        say("  template: identical to the qualified Gemma 4 template")
        return True
    say(f"  template: sha256 {digest[:16]}… (qualified: {spec['template_sha256'][:16]}…); saved as {saved.name}")
    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        say("  template: jinja2 isn't available here, so the renders weren't compared")
        return None

    def render(src, case):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(jinja2.TemplateError(message))
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        messages = []
        for m in case["messages"]:
            converted = {k: v for k, v in m.items() if k != "tool_calls"}
            if "tool_calls" in m:
                converted["tool_calls"] = [{"id": c["id"], "type": "function",
                                            "function": {"name": c["name"], "arguments": c["arguments"]}}
                                           for c in m["tool_calls"]]
            messages.append(converted)
        return env.from_string(src).render(
            messages=messages, tools=[spec["tools"][n] for n in case.get("tools", [])] or None,
            add_generation_prompt=case.get("add_generation_prompt", True),
            enable_thinking=case.get("enable_thinking", False),
            preserve_thinking=case.get("preserve_thinking", False), bos_token="<bos>")

    same, differ, failed = [], [], []
    for name, case in spec["cases"].items():
        try:
            text = render(source, case).encode("utf-8")
        except Exception as exc:
            failed.append(f"{name} ({type(exc).__name__}: {str(exc)[:80]})")
            continue
        (same if hashlib.sha256(text).hexdigest() == spec["goldens"][name]["rendered_sha256"] else differ).append(name)
    say(f"  template renders (jinja2 {jinja2.__version__}): {len(same)} of {len(spec['cases'])} conversations "
        f"identical to the qualified template's")
    if differ:
        say(f"    differ: {', '.join(differ)}")
    if failed:
        say(f"    failed to render: {'; '.join(failed)}")
    if differ and reference:
        ref_source = reference
        out = HERE / f"gemma12b-template-diff-{target.stem}.txt"
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for name in differ:
                f.write(f"===== {name}: qualified template\n{render(ref_source, spec['cases'][name])}\n")
                f.write(f"===== {name}: {target.name}\n{render(source, spec['cases'][name])}\n\n")
        say(f"    the differing renders are saved side by side in {out.name}")
    return not differ and not failed


def qualified_template(others):
    """The qualified template's text from a 26B/31B file on this computer, for side-by-side renders."""
    try:
        want = json.loads((HERE / "gemma4_template_goldens.json").read_text(encoding="utf-8"))["template_sha256"]
    except (OSError, ValueError, KeyError):
        return None
    for path in others:
        meta = gguf_metadata(path)
        source = (meta or {}).get("tokenizer.chat_template")
        if isinstance(source, str) and hashlib.sha256(source.encode("utf-8")).hexdigest() == want:
            return source
    return None


# ------------------------------------------------------------------ Gufo
def status(url, timeout=3):
    try:
        with NO_PROXY.open(url, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return None


def chat(port, prompt, max_tokens, sampling=None, timeout=1800):
    body = {"model": SERVED, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": False, **(sampling or {"temperature": 0})}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    began = time.monotonic()
    try:
        with NO_PROXY.open(request, timeout=timeout) as response:
            data = json.loads(response.read())
        choice = (data.get("choices") or [{}])[0]
        return {"ok": True, "seconds": round(time.monotonic() - began, 2), "usage": data.get("usage") or {},
                "text": (choice.get("message") or {}).get("content") or "", "finish": choice.get("finish_reason")}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:600]
        return {"ok": False, "seconds": round(time.monotonic() - began, 2), "error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"ok": False, "seconds": round(time.monotonic() - began, 2), "error": f"{type(exc).__name__}: {exc}"}


def free_port(preferred=18491):
    for port in range(preferred, preferred + 50):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free local port found.")


def synthetic_prompt(words=6000):
    towns = ["Ashford", "Brindle", "Carrow", "Dunmere", "Elsby", "Fenwick", "Garton", "Holm"]
    lines, n = [], 0
    while sum(len(line.split()) for line in lines) < words:
        town = towns[n % len(towns)]
        lines.append(f"Entry {n + 1}: in {town}, the library opened at {8 + n % 3} o'clock and the bakery sold "
                     f"{20 + n % 17} loaves; the river was {['calm', 'high', 'low', 'clear'][n % 4]} today.")
        n += 1
    return "Below is a synthetic log of small-town notes.\n\n" + "\n".join(lines)


COLUMN = ("\n\nWrite a newspaper column of about 250 words on the week in these towns, in plain prose, "
          "mentioning at least four towns by name.")


def start(exe, model, mtp, port, log_path):
    args = [str(exe), "serve", "llm", "--host", "127.0.0.1", "--port", str(port), "--log-level", "info",
            "--served-model-name", SERVED, "--model", str(model), "--context", "32768", "--think", "off",
            "--cache-ram-bytes", str(2 * 2**30)]
    if mtp:
        args += ["--speculative", "mtp", "--mtp-model", str(mtp)]
    log = open(log_path, "ab")
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    process = subprocess.Popen(args, stdout=log, stderr=log, stdin=subprocess.DEVNULL, cwd=str(Path(exe).parent),
                               **({"creationflags": flags} if os.name == "nt" else {"start_new_session": True}))
    log.close()
    began = time.monotonic()
    while time.monotonic() - began < 1200:
        if process.poll() is not None:
            return None, round(time.monotonic() - began, 1), f"Gufo stopped while loading (exit code {process.returncode})"
        if status(f"http://127.0.0.1:{port}/ready") == 200:
            return process, round(time.monotonic() - began, 1), None
        time.sleep(1)
    process.terminate()
    return None, 1200, "Gufo didn't become ready within 20 minutes"


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def log_lines(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def last_request(path):
    """Gufo's own figures for the request that just finished: prefill/decode rates, drafts."""
    for line in reversed(log_lines(path)):
        if "[http]" in line and "event=completed" in line:
            return dict(re.findall(r"(\w+)=(\S+)", line))
    return {}


def figures(stats, reading):
    out = []
    if reading:
        return f"read {float(stats['prefill_tps']):.0f} tok/s" if stats.get("prefill_tps") else ""
    if stats.get("decode_tps"):
        out.append(f"write {float(stats['decode_tps']):.1f} tok/s")
    proposed = int(stats.get("draft_proposed", 0) or 0)
    if proposed:
        accepted = int(stats.get("draft_accepted", 0) or 0)
        out.append(f"drafts accepted {accepted}/{proposed} ({accepted / proposed:.0%})")
    return ", ".join(out)


def run_stage(exe, model, mtp, label):
    port = free_port()
    log_path = HERE / f"gemma12b-check-gufo-{label}.log"
    log_path.unlink(missing_ok=True)
    say(f"  -- {'with drafter ' + mtp.name if mtp else 'without drafter'}")
    process, seconds, error = start(exe, model, mtp, port, log_path)
    if error:
        say(f"    LOAD FAILED after {seconds} s: {error}")
        for line in log_lines(log_path)[-30:]:
            say("      " + line)
        return {"loaded": False}
    say(f"    loaded in {seconds} s")
    out = {"loaded": True}
    try:
        steps = [("read prompt", synthetic_prompt() + "\n\nIn one word, which town is named in Entry 3?", 1, None),
                 ("short reply", "Reply with exactly: The check is complete.", 48, None),
                 ("column, greedy", synthetic_prompt(1500) + COLUMN, 450, None),
                 ("column, sampled", synthetic_prompt(1500) + COLUMN, 450, GEMMA_SAMPLING)]
        for name, prompt, limit, sampling in steps:
            result = chat(port, prompt, limit, sampling)
            if not result["ok"]:
                say(f"    {name.upper()}: FAILED after {result['seconds']} s: {result['error']}")
                out[name] = None
                if name == "read prompt":
                    continue
                break
            usage = result["usage"]
            stats = last_request(log_path)
            detail = (f"{usage.get('prompt_tokens', '?')} tokens read" if name == "read prompt"
                      else f"{usage.get('completion_tokens', '?')} tokens written")
            say(f"    {name.upper()}: OK in {result['seconds']} s, {detail}; {figures(stats, name == 'read prompt')}")
            if name == "short reply":
                say(f"      reply: {result['text'][:120]!r}")
            if name.startswith("column"):
                words = len(result["text"].split())
                say(f"      {words} words; begins: {result['text'][:160]!r}")
            out[name] = result
    finally:
        stop(process)
    warnings = [line for line in log_lines(log_path) if "[WARN]" in line or "[ERROR]" in line]
    for line in warnings[-8:]:
        say("    log: " + line[20:])
    return out


def main():
    say("Gemma 4 12B on Gufo: check 2 (synthetic text only)")
    say(f"time: {time.strftime('%Y-%m-%d %H:%M')}")
    exe = gufo_exe()
    say(f"Gufo: {exe}")
    try:
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30)
        say(f"Gufo version: {(version.stdout or version.stderr).strip().splitlines()[0][:200]}")
    except Exception as exc:
        say(f"Gufo version: not reported ({type(exc).__name__})")
    build_info = HERE / "BUILD-INFO.txt"
    if build_info.is_file():
        say("Build: " + build_info.read_text(encoding="utf-8", errors="replace").splitlines()[1][:160])

    say("\nLooking for Gemma 4 12B files (reading GGUF headers)...")
    targets, drafters, others = find_files()
    if not targets:
        say("No Gemma 4 12B model file was found. Download one in LM Studio (search \"gemma-4-12b\"), "
            "or put the .gguf file beside this script, then run this again.")
        return
    for path, meta in targets:
        say(f"model: {path.name} ({path.stat().st_size / 2**30:.1f} GiB); {describe(meta, 'gemma4.')}")
    if not drafters:
        say("No 12B drafter on this computer; fetching Unsloth's.")
        path, meta = download_drafter()
        if path:
            drafters = [(path, meta)]
    drafter = drafters[0][0] if drafters else None
    for path, meta in drafters:
        say(f"drafter: {path.name} ({path.stat().st_size / 2**30:.2f} GiB); {describe(meta, 'gemma4-assistant.')}")
    if not drafter:
        say("No 12B drafter available; the drafter runs are skipped.")

    reference = None
    results = {}
    for path, meta in targets:
        say(f"\n== {path.name}")
        if reference is None:
            reference = qualified_template(others) or ""
        template_ok = template_check(path, meta, reference)
        label = re.sub(r"[^A-Za-z0-9]+", "-", path.stem).strip("-")[:40]
        plain = run_stage(exe, path, None, f"{label}-no-drafter")
        drafted = run_stage(exe, path, drafter, f"{label}-drafter") if drafter and plain.get("short reply") else {}
        a, b = plain.get("column, greedy"), drafted.get("column, greedy")
        if a and b:
            if a["text"] == b["text"]:
                say("  greedy column with the drafter: identical to without")
            else:
                n = next((i for i, (x, y) in enumerate(zip(a["text"], b["text"])) if x != y),
                         min(len(a["text"]), len(b["text"])))
                say(f"  greedy column with the drafter: differs from character {n} "
                    f"({a['text'][max(0, n - 30):n + 30]!r} vs {b['text'][max(0, n - 30):n + 30]!r})")
        results[path.name] = (template_ok, plain, drafted)

    say("\nSummary:")
    for name, (template_ok, plain, drafted) in results.items():
        works = bool(plain.get("column, greedy"))
        line = f"  {name}: {'runs' if works else 'FAILED'}"
        if drafter:
            line += "; with drafter " + ("runs" if drafted.get("column, greedy") else
                                         "FAILED" if plain.get("short reply") else "not tried")
        line += "; template " + {True: "matches", False: "DIFFERS", None: "not compared"}[template_ok]
        say(line)


if __name__ == "__main__":
    try:
        main()
    finally:
        target = HERE / f"gemma12b-check-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        target.write_text("\n".join(LINES) + "\n", encoding="utf-8")
        print(f"\nResults saved to {target}")
