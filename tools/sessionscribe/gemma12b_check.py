#!/usr/bin/env python3
"""Check whether SessionScribe's Gufo package can run Gemma 4 12B on this computer.

Synthetic text only; nothing is sent anywhere except to Gufo on 127.0.0.1. Steps:
  1. Load the 12B in Gufo (no drafter).
  2. Read a ~8,000-token synthetic prompt and produce one token. The first token comes from
     reading the prompt alone, so this tests the prompt-reading path and measures its speed.
  3. Write a short reply. This uses the decode attention path that, by reading the Gemma 4
     extension's code, is expected to stop with "split attention head grouping unsupported"
     (the 12B's global layers group 16 query heads on one KV head; the kernel expects 8).
  4. If a 12B drafter (MTP/assistant GGUF) is found and step 3 worked, repeat 3 with it.
Writes gemma12b-check-<time>.txt beside this file. Python standard library only.
"""
import json
import os
import socket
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


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def status(url, timeout=3):
    try:
        with NO_PROXY.open(url, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return None


def chat(port, prompt, max_tokens, timeout=1800):
    body = {"model": SERVED, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": False}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    began = time.monotonic()
    try:
        with NO_PROXY.open(request, timeout=timeout) as response:
            data = json.loads(response.read())
        return {"ok": True, "seconds": round(time.monotonic() - began, 2), "usage": data.get("usage") or {},
                "text": ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "",
                "finish": (data.get("choices") or [{}])[0].get("finish_reason")}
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
    raise SystemExit("SessionScribe's Gufo wasn't found. Set it up in SessionScribe (Insights › Gufo) first.")


def model_dirs():
    home = Path.home()
    dirs = [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models", HERE]
    try:
        settings = json.loads((home / ".lmstudio" / "settings.json").read_text(encoding="utf-8"))
        if settings.get("downloadsFolder"):
            dirs.insert(0, Path(settings["downloadsFolder"]))
    except (OSError, ValueError):
        pass
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def find_files():
    """(12B models, 12B drafters) found in LM Studio's folders and beside this file."""
    models, drafters = [], []
    for base in model_dirs():
        for path in Path(base).rglob("*.gguf"):
            name = path.name.lower()
            if "gemma-4-12b" not in name and "gemma4-12b" not in name:
                continue
            if name.startswith("mmproj"):
                continue
            (drafters if ("mtp" in name or "assistant" in name) else models).append(path)
    return sorted(set(models)), sorted(set(drafters))


def synthetic_prompt(words=6000):
    towns = ["Ashford", "Brindle", "Carrow", "Dunmere", "Elsby", "Fenwick", "Garton", "Holm"]
    lines, n = [], 0
    while sum(len(line.split()) for line in lines) < words:
        town = towns[n % len(towns)]
        lines.append(f"Entry {n + 1}: in {town}, the library opened at {8 + n % 3} o'clock and the bakery sold "
                     f"{20 + n % 17} loaves; the river was {['calm', 'high', 'low', 'clear'][n % 4]} today.")
        n += 1
    return ("Below is a synthetic log of small-town notes.\n\n" + "\n".join(lines) +
            "\n\nIn one word, which town is named in Entry 3?")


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


def log_tail(path, lines=40):
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return text[-lines:]


def run_stage(exe, model, mtp, label):
    port = free_port()
    log_path = HERE / f"gemma12b-check-gufo-{label}.log"
    log_path.unlink(missing_ok=True)
    say(f"\n== {label}: loading {model.name}" + (f" with drafter {mtp.name}" if mtp else ""))
    process, seconds, error = start(exe, model, mtp, port, log_path)
    if error:
        say(f"  LOAD FAILED after {seconds} s: {error}")
        say("  Gufo's last log lines:")
        for line in log_tail(log_path):
            say("    " + line)
        return {"loaded": False}
    say(f"  loaded in {seconds} s")
    out = {"loaded": True}
    try:
        long = chat(port, synthetic_prompt(), 1)
        if long["ok"]:
            tokens = long["usage"].get("prompt_tokens") or 0
            rate = f", about {tokens / long['seconds']:.0f} tokens/s" if tokens and long["seconds"] else ""
            say(f"  READ PROMPT: OK, {tokens} tokens in {long['seconds']} s{rate}")
        else:
            say(f"  READ PROMPT: FAILED after {long['seconds']} s: {long['error']}")
        out["read"] = long["ok"]
        short = chat(port, "Reply with exactly: The check is complete.", 48)
        if short["ok"]:
            produced = short["usage"].get("completion_tokens") or 0
            say(f"  WRITE: OK, {produced} tokens in {short['seconds']} s; reply: {short['text'][:120]!r}")
        else:
            say(f"  WRITE: FAILED after {short['seconds']} s: {short['error']}")
        out["write"] = short["ok"]
        if short["ok"]:
            longer = chat(port, synthetic_prompt(1500) + " Then list the first five entries' towns.", 200)
            if longer["ok"]:
                produced = longer["usage"].get("completion_tokens") or 0
                rate = (f", about {produced / longer['seconds']:.1f} tokens/s overall"
                        if produced and longer["seconds"] else "")
                say(f"  WRITE LONGER: OK, {produced} tokens in {longer['seconds']} s{rate}")
            else:
                say(f"  WRITE LONGER: FAILED after {longer['seconds']} s: {longer['error']}")
    finally:
        stop(process)
    say("  Gufo's last log lines:")
    for line in log_tail(log_path, 25):
        say("    " + line)
    return out


def main():
    say("Gemma 4 12B on Gufo: check (synthetic text only)")
    say(f"time: {time.strftime('%Y-%m-%d %H:%M')}")
    exe = gufo_exe()
    say(f"Gufo: {exe}")
    try:
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30)
        say(f"Gufo version: {(version.stdout or version.stderr).strip()[:200]}")
    except Exception as exc:
        say(f"Gufo version: not reported ({type(exc).__name__})")
    models, drafters = find_files()
    if not models:
        say("\nNo Gemma 4 12B model file was found. Download one in LM Studio (search \"gemma-4-12b\"; a Q4 or "
            "Q8_0 GGUF), or put the .gguf file beside this script, then run this again.")
        return
    for m in models:
        say(f"model found: {m.name} ({m.stat().st_size / 2**30:.1f} GiB)")
    for d in drafters:
        say(f"drafter found: {d.name} ({d.stat().st_size / 2**30:.2f} GiB)")
    model = models[0]
    result = run_stage(exe, model, None, "no-drafter")
    if result.get("write") and drafters:
        run_stage(exe, model, drafters[0], "with-drafter")
    say("\nSummary:")
    if not result.get("loaded"):
        say("  Gufo could not load the 12B.")
    elif result.get("read") and not result.get("write"):
        say("  Gufo loads the 12B and reads prompts, but can't write: as expected from the code, the decode "
            "attention kernel needs a change for the 12B.")
    elif result.get("write"):
        say("  Gufo loaded the 12B, read a prompt and wrote a reply.")
    else:
        say("  Gufo loaded the 12B but failed reading a prompt; see the log lines above.")


if __name__ == "__main__":
    try:
        main()
    finally:
        target = HERE / f"gemma12b-check-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        target.write_text("\n".join(LINES) + "\n", encoding="utf-8")
        print(f"\nResults saved to {target}")
