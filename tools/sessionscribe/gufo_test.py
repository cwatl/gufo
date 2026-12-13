#!/usr/bin/env python3
"""Test this Gufo + Gemma 4 Windows package on this computer, with synthetic text only.

Checks: the Gemma 4 extension is compiled in; Gufo starts on 127.0.0.1 and loads the model with
the MTP drafter; a short reply with thinking off; a long prompt (30K tokens by default) answered
correctly (it must recall a code word planted near the start); whether the prompt cache speeds up
a second request sharing that long beginning; output speed; cache-copy errors in Gufo's log.
With --lmstudio, the same requests go to LM Studio's local server for comparison.

Python standard library only. Writes gufo-test-results-<time>.txt beside this file.
No session content is used or sent anywhere; the only network access is downloading the MTP
drafter from Hugging Face when it isn't already present.
"""

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HF_REPO = "unsloth/gemma-4-26B-A4B-it-GGUF"
HF_REVISION = "c099eb48e663fd284577b04978a94ffccb261841"   # the Gemma 4 extension's 26B-A4B model card
MTP_FILE = "mtp-gemma-4-26B-A4B-it.gguf"
SERVED = "gemma-4-26b-a4b-gufo-test"
CODE = "PELICAN-47"
HERE = Path(__file__).resolve().parent
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # local servers only


# ------------------------------------------------------------------ helpers
def say(text=""):
    print(text, flush=True)


def http_json(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with NO_PROXY.open(request, timeout=timeout) as response:
        return response.status, json.loads(response.read() or b"{}")


def status(url, timeout=3):
    try:
        with NO_PROXY.open(url, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return None


def free_port(preferred):
    for port in range(preferred, preferred + 50):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free local port found.")


def is_gguf(path):
    try:
        with open(path, "rb") as source:
            return source.read(4) == b"GGUF"
    except OSError:
        return False


def tdr_delay():
    """Windows' GPU timeout (TdrDelay) in seconds; 2 when unset (the Windows default)."""
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"System\CurrentControlSet\Control\GraphicsDrivers") as key:
            return int(winreg.QueryValueEx(key, "TdrDelay")[0])
    except OSError:
        return 2


def lmstudio_dirs():
    home = Path.home()
    dirs = [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"]
    try:
        settings = json.loads((home / ".lmstudio" / "settings.json").read_text(encoding="utf-8"))
        if settings.get("downloadsFolder"):
            dirs.insert(0, Path(settings["downloadsFolder"]))
    except (OSError, ValueError):
        pass
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def find_model(dirs=None):
    found = []
    for base in (lmstudio_dirs() if dirs is None else dirs):
        for path in Path(base).rglob("*.gguf"):
            name = path.name.lower()
            if "26b-a4b" in name and "gemma-4" in name and "q8" in name and not name.startswith(("mmproj", "mtp")):
                found.append(path)
    found.sort(key=lambda p: ("q8_0" not in p.name.lower(), str(p)))
    return found[0] if found else None


class _Record(urllib.request.HTTPRedirectHandler):
    def __init__(self):
        self.headers = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.headers.append(dict(headers))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, dest):
    """Download with resume; verify the SHA-256 and size Hugging Face reports for the file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    record = _Record()
    opener = urllib.request.build_opener(record)
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    sha256 = size = None
    with opener.open(request, timeout=60) as response:
        for headers in record.headers + [dict(response.headers)]:
            lower = {k.lower(): v for k, v in headers.items()}
            etag = (lower.get("x-linked-etag") or "").strip('"')
            if re.fullmatch(r"[0-9a-f]{64}", etag):
                sha256 = etag
            if (lower.get("x-linked-size") or "").isdigit():
                size = int(lower["x-linked-size"])
        if done and response.status != 206:
            done = 0
        with part.open("ab" if done else "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
    if size is not None and part.stat().st_size != size:
        raise SystemExit(f"{dest.name}: incomplete download; run the test again to resume.")
    if sha256:
        digest = hashlib.sha256(part.read_bytes()).hexdigest()
        if digest != sha256:
            part.unlink()
            raise SystemExit(f"{dest.name}: checksum mismatch; the partial file was removed. Run again.")
        say(f"  {dest.name}: SHA-256 verified")
    part.replace(dest)
    return dest


def synthetic_transcript(tokens):
    """A neutral, made-up planning conversation of roughly `tokens` tokens, with a code word near
    the start. Lines vary so the text doesn't collapse into repetition."""
    plants = ["tomatoes", "beans", "basil", "squash", "peppers", "lettuce", "carrots", "marigolds", "kale", "onions"]
    tasks = ["mulching", "watering", "staking", "weeding", "pruning", "composting", "seeding", "harvesting"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    lines = ["[0001] A: Thanks for meeting about the community garden plan.",
             "[0002] B: Happy to. I brought the notes from last season.",
             f"[0003] A: Note for the record: the reference code for this plan is {CODE}."]
    words = sum(len(line.split()) for line in lines)
    target = int(tokens * 0.72)            # about 1.4 tokens per word for this kind of text
    i = 3
    while words < target:
        i += 1
        p, q, t, d = plants[i % 10], plants[(i * 7) % 10], tasks[i % 8], days[i % 7]
        speaker = "A" if i % 2 else "B"
        line = (f"[{i:04d}] {speaker}: For bed {i % 23 + 1}, we could move the {p} next to the {q}, "
                f"then schedule {t} on {d} mornings, about {i % 5 + 2} hours, and check the soil "
                f"moisture after {i % 4 + 1} days before deciding whether to add more compost.")
        lines.append(line)
        words += len(line.split())
    return "\n".join(lines)


# ------------------------------------------------------------------ the engine under test
def chat(base, model, messages, max_tokens, timeout=900):
    began = time.monotonic()
    _, reply = http_json(base + "/chat/completions", {"model": model, "messages": messages, "max_tokens": max_tokens,
                                                       "temperature": 0, "stream": False}, timeout=timeout)
    seconds = time.monotonic() - began
    choice = (reply.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return {"seconds": round(seconds, 2), "text": (message.get("content") or "").strip(),
            "reasoning": bool(message.get("reasoning_content")), "finish": choice.get("finish_reason"),
            "usage": reply.get("usage") or {}}


SYSTEM = "You answer questions about a meeting transcript. Be brief and exact."


def run_requests(label, base, model, long_tokens, results):
    say(f"\n[{label}] short request")
    short = chat(base, model, [{"role": "user", "content": "Reply with the single word: ready"}], 16, timeout=600)
    results[f"{label}: short reply"] = f"{short['seconds']} s, text ok: {'ready' in short['text'].lower()}, " \
                                       f"reasoning returned: {short['reasoning']}"
    say("  " + results[f"{label}: short reply"])

    transcript = synthetic_transcript(long_tokens)
    first_q = "What is the reference code for this plan? Reply with the code, then one short sentence on the topic."
    second_q = "Which bed number is mentioned in line 0010? Reply with the number only."
    say(f"[{label}] long request (about {long_tokens:,} tokens)…")
    long = chat(base, model, [{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"TRANSCRIPT:\n{transcript}\n\nQUESTION: {first_q}"}], 60)
    prompt_tokens = long["usage"].get("prompt_tokens")
    results[f"{label}: long prompt"] = (f"{long['seconds']} s for {prompt_tokens or '?'} prompt tokens"
                                        + (f" ({prompt_tokens / long['seconds']:.0f} tokens/s incl. reply)"
                                           if prompt_tokens and long['seconds'] else "")
                                        + f"; recalled the code: {CODE in long['text']}; finish: {long['finish']}")
    say("  " + results[f"{label}: long prompt"])
    say(f"[{label}] second long request sharing the same beginning (prompt cache)…")
    again = chat(base, model, [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": f"TRANSCRIPT:\n{transcript}\n\nQUESTION: {second_q}"}], 20)
    cached = (again["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    speedup = long["seconds"] / again["seconds"] if again["seconds"] else 0
    results[f"{label}: prompt cache"] = (f"second request {again['seconds']} s ({speedup:.1f}x faster)"
                                         + (f", {cached} tokens reported cached" if cached is not None else ""))
    say("  " + results[f"{label}: prompt cache"])

    say(f"[{label}] output speed…")
    out = chat(base, model, [{"role": "user", "content": "Write about 300 words describing how to plan a small "
                                                         "vegetable garden. Plain prose, no lists."}], 450)
    produced = out["usage"].get("completion_tokens")
    results[f"{label}: output speed"] = (f"{produced or '?'} tokens in {out['seconds']} s"
                                         + (f" ({produced / out['seconds']:.1f} tokens/s incl. prompt)"
                                            if produced and out['seconds'] else ""))
    say("  " + results[f"{label}: output speed"])


def start_gufo(exe, model, mtp, port, context, log_path):
    # The modality first: Gufo 0.41.0 rejects --served-model-name before it ("unexpected argument 'llm'").
    args = [str(exe), "serve", "llm", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warn",
            "--served-model-name", SERVED, "--model", str(model), "--context", str(context), "--think", "off"]
    if mtp:
        args += ["--speculative", "mtp", "--mtp-model", str(mtp)]
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0)
    log = open(log_path, "ab")
    process = subprocess.Popen(args, stdout=log, stderr=log, stdin=subprocess.DEVNULL, cwd=str(Path(exe).parent),
                               **({"creationflags": flags} if os.name == "nt" else {"start_new_session": True}))
    log.close()
    began = time.monotonic()
    while time.monotonic() - began < 1200:
        if process.poll() is not None:
            raise SystemExit(f"Gufo stopped while loading (exit code {process.returncode}). "
                             f"See {log_path.name}.")
        if status(f"http://127.0.0.1:{port}/ready") == 200:
            return process, round(time.monotonic() - began, 1)
        time.sleep(1)
    process.terminate()
    raise SystemExit("Gufo didn't become ready within 20 minutes.")


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gufo", default=str(HERE), help="folder containing gufo.exe (default: this folder)")
    parser.add_argument("--model", help="Gemma 4 26B-A4B GGUF (default: your LM Studio 8-bit file)")
    parser.add_argument("--mtp", help=f"MTP drafter GGUF (default: download {MTP_FILE})")
    parser.add_argument("--no-mtp", action="store_true", help="test without the MTP drafter")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--long-tokens", type=int, default=30000)
    parser.add_argument("--port", type=int, default=18431)
    parser.add_argument("--lmstudio", action="store_true", help="also run the same requests on LM Studio")
    parser.add_argument("--lmstudio-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--lmstudio-model", help="LM Studio model identifier (default: the loaded 26B-A4B)")
    args = parser.parse_args(argv)

    results = {"started": time.strftime("%Y-%m-%d %H:%M")}
    folder = Path(args.gufo)
    exe = folder / ("gufo.exe" if os.name == "nt" else "gufo")
    if not exe.exists():
        candidates = [p for p in folder.glob("gufo*") if p.is_file() and p.suffix.lower() in ("", ".exe", ".cmd")]
        exe = candidates[0] if candidates else exe
    if not exe.exists():
        raise SystemExit(f"gufo.exe wasn't found in {folder}.")
    info = folder / "BUILD-INFO.txt"
    if info.exists():
        results["package"] = " | ".join(info.read_text(encoding="utf-8-sig").splitlines()[:2])

    say("Checking that the Gemma 4 extension is compiled in…")
    listing = subprocess.run([str(exe), "diagnose", "--section", "extensions"], capture_output=True, text=True,
                             cwd=str(folder))
    results["gemma4 compiled in"] = "gemma4" in (listing.stdout + listing.stderr)
    say(f"  {results['gemma4 compiled in']}")
    if not results["gemma4 compiled in"]:
        raise SystemExit("This Gufo build doesn't list the gemma4 extension.")

    model = Path(args.model) if args.model else find_model()
    if not model or not is_gguf(model):
        raise SystemExit("Couldn't find the Gemma 4 26B-A4B 8-bit GGUF. Pass it with --model \"path\\to\\file.gguf\".")
    results["model file"] = model.name
    mtp = None
    if not args.no_mtp:
        mtp = Path(args.mtp) if args.mtp else Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GufoTest" / MTP_FILE
        if not is_gguf(mtp):
            say(f"Downloading the MTP drafter ({MTP_FILE}, about 0.5 GB) from Hugging Face…")
            download(f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{MTP_FILE}", mtp)
    results["MTP drafter"] = mtp.name if mtp else "off"
    results["context"] = args.context
    tdr = tdr_delay()
    if tdr is not None:
        results["Windows GPU timeout (TdrDelay)"] = f"{tdr} s"
        if tdr < 10:
            say(f"Note: Windows resets the GPU after {tdr} s of uninterrupted work. Testing with it unchanged; "
                "if the results show 'device_lost', see README-TEST.txt before changing it.")

    port = free_port(args.port)
    log_path = folder / "gufo-test-server.log"
    say(f"\nStarting Gufo on 127.0.0.1:{port} and loading the model (this can take a few minutes)…")
    process = None
    try:
        process, load = start_gufo(exe, model, mtp, port, args.context, log_path)
        results["Gufo: load"] = f"{load} s"
        say(f"  loaded in {load} s")
        run_requests("Gufo", f"http://127.0.0.1:{port}/v1", SERVED, args.long_tokens, results)
    finally:
        stop(process)
    try:
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        log_text = ""
    results["Gufo: cache_copy_failed events in log"] = log_text.count("cache_copy_failed")
    results["Gufo: device_lost events in log"] = log_text.count("device_lost")

    if args.lmstudio:
        base = args.lmstudio_url.rstrip("/")
        try:
            _, listed = http_json(base + "/models", timeout=5)
        except Exception:
            raise SystemExit("LM Studio's server isn't answering. Start it (Developer tab) and load the same model.")
        ids = [m.get("id", "") for m in listed.get("data", [])]
        model_id = args.lmstudio_model or next((i for i in ids if "26b-a4b" in i.lower()), None)
        if not model_id:
            raise SystemExit("No Gemma 4 26B-A4B model is listed in LM Studio; pass --lmstudio-model.")
        results["LM Studio model"] = model_id
        run_requests("LM Studio", base, model_id, args.long_tokens, results)

    report = HERE / f"gufo-test-results-{time.strftime('%Y%m%d-%H%M')}.txt"
    lines = ["Gufo + Gemma 4 package test (synthetic text only)"] + [f"{k}: {v}" for k, v in results.items()]
    lines.append("Also note: did the laptop stay responsive while it ran?")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("\n" + "\n".join(lines))
    say(f"\nSaved to {report.name}. Copy its contents to report the results.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped.")
