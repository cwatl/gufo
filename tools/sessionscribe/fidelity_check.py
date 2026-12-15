#!/usr/bin/env python3
"""Numerical fidelity of Gemma 4 12B on this Gufo build, against references. Unattended.

Synthetic text only; nothing leaves this computer. Three stages, each recorded:

A. Kernel tests (no model): the extension's attention, projection and kernel programs against
   FP64 calculations.
B. Model qualification against the extension's scalar CPU implementation (gemma4_target_test),
   per 12B file, with the MTP drafter: decode, 8-row verification and prefill logits, a
   1,542-token conversation, session state, greedy MTP bit-equality; plus the tokenizer against
   llama.cpp's token ids and the drafter's binding (gemma4_artifact_test). The limits are the
   extension's, set on the 31B and never loosened. Same author as the GPU code, so this catches
   kernel errors but not a shared misreading of the model.
C. Independent reference: llama.cpp 1.1.1 (ggml-org/llama.cpp 1579b025, the release Gufo pins as
   its reference), built for the CPU, so different code and different hardware. For each 12B
   file and each length, a prompt made of SessionScribe's fictional sample transcripts plus a
   256-token reply that Gufo writes greedily; both implementations then read the same token ids
   (teacher forcing) and their full-vocabulary logits are compared over the last 256
   transcript positions and every reply position, via Gufo's bulk prompt-reading path and its
   16-row path (the one that serves writing and drafter verification).
   Measures: KL(llama.cpp || Gufo), total variation, top-1 agreement, each side's negative
   log-likelihood of the actual next tokens, largest logit difference.

   Since run 6, a third arm at the shorter lengths: the extension's scalar CPU implementation in
   full FP32 (gemma4_reference_probe), the most exact computation available, on the same tokens.
   It shows which of the two differs from the exact result when Gufo and llama.cpp disagree.
B also runs a 26B-A4B control through the same model test, and reruns a failing test with HIP
kernels serialized (AMD_SERIALIZE_KERNEL=3) so a GPU fault is reported where it happens.

Writes fidelity-<time>.txt and .json beside this file; large logit files are deleted as it goes.
Needs numpy (SessionScribe's Python has it).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemma12b_check as g12  # noqa: E402  model and drafter discovery (GGUF headers)

WORK = HERE / "fidelity-work"
LLAMA = HERE / "llama-reference" / "llama_logits.exe"
LINES = []
RESULTS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}
INSTRUCTION = ("Below is the transcript of a fictional counselling session. List the main topics "
               "discussed, in the order they came up, with one sentence on each.\n\n")
# Points of comparison, from the extension's own 31B qualification (docs/models/gemma-4-31b/QUALITY.md):
# GPU decode vs its scalar reference mean KL ~1e-6 (limit 1e-5); vs llama.cpp at a 16K turn:
# mean KL 0.0092, top-1 628/641 (98.0%). The thresholds below are judgments for flagging, not proofs.
FLAG_KL, FLAG_TOP1 = 0.02, 0.97


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def exe(name):
    path = HERE / f"{name}.exe"
    return path if path.is_file() else HERE / name


def run(args, env=None, timeout=7200, label=None):
    began = time.monotonic()
    try:
        done = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, **(env or {})}, cwd=str(HERE))
        out, code = (done.stdout or "") + (done.stderr or ""), done.returncode
    except subprocess.TimeoutExpired as exc:
        out, code = f"{exc}", -1
    except OSError as exc:
        out, code = f"{type(exc).__name__}: {exc}", -2
    seconds = round(time.monotonic() - began, 1)
    if label:
        verdict = {0: "PASS", 77: "SKIPPED"}.get(code, f"FAIL (exit {code})")
        say(f"  {label}: {verdict} in {seconds} s")
    return code, out, seconds


# ------------------------------------------------------------------ stage A and B
def stage_kernels():
    say("\n== A. Kernel tests (FP64 references, no model)")
    out = {}
    for name in ("gemma4_attention_ops_test", "gemma4_projection_ops_test", "gemma4_kernel_ops_test"):
        code, text, seconds = run([exe(name)], timeout=1800, label=name)
        out[name] = {"exit": code, "seconds": seconds, "output": text[-20000:]}
        if code not in (0, 77):
            for line in text.strip().splitlines()[-8:]:
                say("    " + line)
    RESULTS["stages"]["A_kernels"] = out


SERIALIZED = {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3", "HIP_LAUNCH_BLOCKING": "1"}


def find_26b():
    """A Gemma 4 26B-A4B file for the control run: SessionScribe's Gufo model, else LM Studio's."""
    candidates = []
    try:
        cfg = json.loads((Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SessionScribe" / "Gufo" /
                          "gufo.json").read_text(encoding="utf-8"))
        if cfg.get("model"):
            candidates.append(Path(cfg["model"]))
    except (OSError, ValueError):
        pass
    for base in g12.model_dirs():
        candidates += [p for p in Path(base).rglob("*.gguf") if "26b" in p.name.lower()]
    for path in candidates:
        meta = g12.gguf_metadata(path) if path.is_file() else None
        if meta and meta.get("general.architecture") == "gemma4" and meta.get("gemma4.embedding_length") == 2816:
            return path
    return None


def _show(text):
    for line in text.splitlines():
        if re.search(r"KL|top-1|note:|FAIL|PASS|identical|siblings|error|failed", line, re.IGNORECASE) and \
                "HIP cleanup failed" not in line:
            say("      " + line.strip()[:220])


def stage_model(targets, drafter):
    say("\n== B. Model qualification vs the extension's scalar CPU reference")
    out = {}
    env_base = {"GUFO_GEMMA4_FIXTURES_DIR": str(HERE / "gemma4-fixtures")}
    if drafter:
        env_base["GUFO_GEMMA4_MTP_MODEL"] = str(drafter)
    for path, _ in targets:
        env = {**env_base, "GUFO_GEMMA4_MODEL": str(path)}
        say(f"  {path.name}")
        entry = {}
        for name in ("gemma4_artifact_test", "gemma4_target_test"):
            code, text, seconds = run([exe(name)], env=env, timeout=3600, label="  " + name)
            entry[name] = {"exit": code, "seconds": seconds, "output": text[-20000:]}
            _show(text)
            if name == "gemma4_target_test" and code not in (0, 77):
                code, text, seconds = run([exe(name)], env={**env, **SERIALIZED}, timeout=7200,
                                          label="  " + name + " again, HIP kernels serialized")
                entry[name + "_serialized"] = {"exit": code, "seconds": seconds, "output": text[-20000:]}
                _show(text)
        out[path.name] = entry
    control = find_26b()
    if control is None:
        say("  control: no Gemma 4 26B-A4B file found; skipped")
    else:
        say(f"  control: {control.name} (no drafter)")
        env = {"GUFO_GEMMA4_FIXTURES_DIR": str(HERE / "gemma4-fixtures"), "GUFO_GEMMA4_MODEL": str(control),
               "GUFO_GEMMA4_MTP_MODEL": ""}
        code, text, seconds = run([exe("gemma4_target_test")], env=env, timeout=3600,
                                  label="  gemma4_target_test (26B control)")
        out["control_26b"] = {"file": control.name, "exit": code, "seconds": seconds, "output": text[-20000:]}
        _show(text)
    RESULTS["stages"]["B_scalar_reference"] = out


# ------------------------------------------------------------------ stage C
def sample_texts():
    """SessionScribe's fictional sample transcripts, longest first."""
    roots = sorted((Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Programs" / "SessionScribe" / "versions")
                   .glob("*/notes/samples"), key=lambda p: p.stat().st_mtime, reverse=True)
    for root in [HERE / "samples"] + roots:
        files = sorted(root.glob("*.md"), key=lambda p: p.stat().st_size, reverse=True)
        if files:
            return root, [f.read_text(encoding="utf-8", errors="replace") for f in files]
    return None, []


def build_prompt(texts, words):
    parts, count = [], 0
    for i, text in enumerate(texts):
        chunk = text.split()
        need = words - count
        if need <= 0:
            break
        parts.append(f"Session {i + 1}\n" + " ".join(chunk[:need]) if len(texts) > 1 else " ".join(chunk[:need]))
        count += min(len(chunk), need)
    return INSTRUCTION + "\n\n".join(parts)


def read_g4lg(path):
    import numpy as np
    with open(path, "rb") as f:
        magic, version, rows, vocab = np.frombuffer(f.read(16), dtype="<u4")
    if magic != 0x474C3447 or version != 1:
        raise ValueError(f"{path.name}: not a G4LG v1 file")
    positions = np.fromfile(path, dtype="<u4", count=int(rows), offset=16)
    logits = np.memmap(path, dtype="<f4", mode="r", offset=16 + 4 * int(rows), shape=(int(rows), int(vocab)))
    return positions, logits


def compare(ref_path, cand_path, tokens, prompt_len):
    """Per group (transcript rows, reply rows): KL(ref||cand), TV, top-1, NLLs, max |logit diff|."""
    import numpy as np
    rp, rl = read_g4lg(ref_path)
    cp, cl = read_g4lg(cand_path)
    common, ri, ci = np.intersect1d(rp, cp, return_indices=True)
    groups = {"transcript": [], "reply": []}
    for start in range(0, len(common), 16):
        sl = slice(start, start + 16)
        a = np.asarray(rl[ri[sl]], dtype=np.float64)
        b = np.asarray(cl[ci[sl]], dtype=np.float64)
        la = a - a.max(1, keepdims=True)
        la -= np.log(np.exp(la).sum(1, keepdims=True))
        lb = b - b.max(1, keepdims=True)
        lb -= np.log(np.exp(lb).sum(1, keepdims=True))
        pa = np.exp(la)
        kl = (pa * (la - lb)).sum(1)
        tv = 0.5 * np.abs(pa - np.exp(lb)).sum(1)
        top = a.argmax(1) == b.argmax(1)
        diff = np.abs(a - b).max(1)
        finite = np.isfinite(b).all(1)
        for j, pos in enumerate(common[sl]):
            nxt = int(pos) + 1
            nll = (-la[j, tokens[nxt]], -lb[j, tokens[nxt]]) if nxt < len(tokens) else (np.nan, np.nan)
            group = "transcript" if nxt < prompt_len else "reply"
            groups[group].append((kl[j], tv[j], top[j], nll[0], nll[1], diff[j], finite[j]))
    out = {}
    for name, rows in groups.items():
        if not rows:
            continue
        arr = np.array(rows, dtype=np.float64)
        kl = arr[:, 0]
        nll = arr[~np.isnan(arr[:, 3])]
        out[name] = {"rows": int(len(arr)), "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
                     "kl_max": float(kl.max()), "tv_mean": float(arr[:, 1].mean()),
                     "top1": int(arr[:, 2].sum()), "top1_rate": float(arr[:, 2].mean()),
                     "nll_reference": float(nll[:, 3].mean()) if len(nll) else None,
                     "nll_gufo": float(nll[:, 4].mean()) if len(nll) else None,
                     "max_abs_logit_diff": float(arr[:, 5].max()), "nonfinite_rows": int((arr[:, 6] == 0).sum())}
    return out


def describe(name, stats):
    lines = []
    for group, s in stats.items():
        # The 31B's published llama.cpp comparison covers its reply rows, so only reply rows are held
        # to it. Transcript rows are high-entropy predictions; the scalar arm judges those.
        flag = "" if group != "reply" or (s["kl_mean"] <= FLAG_KL and s["top1_rate"] >= FLAG_TOP1 and
                                          not s["nonfinite_rows"]) else "   <-- outside the 31B's range; investigate"
        first, _, second = name.partition(" vs ")
        nll = (f", NLL {first} {s['nll_reference']:.3f} / {second or 'second'} {s['nll_gufo']:.3f}"
               if s["nll_reference"] is not None else "")
        lines.append(f"      {name}, {group} ({s['rows']} rows): KL mean {s['kl_mean']:.2e} "
                     f"(p99 {s['kl_p99']:.2e}, max {s['kl_max']:.2e}), top-1 {s['top1']}/{s['rows']} "
                     f"({s['top1_rate']:.1%}), TV {s['tv_mean']:.4f}{nll}, max |dlogit| {s['max_abs_logit_diff']:.3f}"
                     f"{flag}")
    return lines


def stage_reference(targets, lengths, reply_tokens, scalar_max=3000):
    say("\n== C. Independent reference: llama.cpp 1.1.1 on the CPU, same file, same tokens")
    out = {}
    if not LLAMA.is_file():
        say("  llama-reference\\llama_logits.exe is missing from this package; stage C skipped.")
        RESULTS["stages"]["C_llama_cpp"] = {"skipped": "no llama_logits.exe"}
        return
    root, texts = sample_texts()
    if not texts:
        say("  SessionScribe's sample transcripts weren't found (Programs\\SessionScribe\\versions\\*\\notes\\samples);"
            " put fictional .md transcripts in a 'samples' folder beside this script. Stage C skipped.")
        RESULTS["stages"]["C_llama_cpp"] = {"skipped": "no sample transcripts"}
        return
    say(f"  transcripts: {len(texts)} fictional samples from {root}")
    WORK.mkdir(exist_ok=True)
    probe = exe("gemma4_gpu_probe")
    for path, _ in targets:
        say(f"  {path.name}")
        per_model = {}
        for target in lengths:
            label = f"{target // 1000}K" if target >= 1000 else str(target)
            prompt = build_prompt(texts, int(target / 1.38))
            tokens_path = WORK / f"tokens-{label}.i32"
            prompt_path = WORK / f"prompt-{label}.txt"
            prompt_path.write_text(prompt, encoding="utf-8")      # a file: Windows caps a command line
            code, text, seconds = run([probe, "--model", path, "--chat-file", prompt_path, "--generate",
                                       reply_tokens, "--temperature", "0", "--tokens-out", tokens_path], timeout=3600)
            match = re.search(r"prompt (\d+) tokens, generated (\d+)", text)
            if code != 0 or not match:
                say(f"    {label}: Gufo couldn't produce the token sequence (exit {code}): {text.strip()[-300:]}")
                per_model[label] = {"error": text[-2000:]}
                continue
            prompt_len, generated = int(match[1]), int(match[2])
            import numpy as np
            tokens = np.fromfile(tokens_path, dtype="<i4")
            first = max(0, prompt_len - 256)
            say(f"    {label}: {prompt_len} prompt tokens + {generated} reply tokens (Gufo greedy, {seconds} s); "
                f"comparing rows {first}..{len(tokens) - 1}")
            files = {"llama": WORK / f"llama-{label}.g4lg", "bulk": WORK / f"gufo-bulk-{label}.g4lg",
                     "rows16": WORK / f"gufo-16-{label}.g4lg"}
            timings = {}
            code, text, timings["llama_cpp_s"] = run([LLAMA, "--model", path, "--tokens", tokens_path, "--output",
                                                      files["llama"], "--first", first, "--batch", 512], timeout=7200)
            if code != 0:
                say(f"      llama.cpp failed (exit {code}): {text.strip()[-400:]}")
                per_model[label] = {"error": "llama.cpp: " + text[-2000:]}
                continue
            failed = False
            for key, extra in (("bulk", []), ("rows16", ["--chunk", 16])):
                code, text, timings[f"gufo_{key}_s"] = run([probe, "--model", path, "--tokens", tokens_path,
                                                            "--logits-out", files[key], "--first", first, *extra],
                                                           timeout=3600)
                if code != 0:
                    say(f"      Gufo ({key}) failed (exit {code}): {text.strip()[-300:]}")
                    failed = True
            if failed:
                per_model[label] = {"error": "Gufo probe failed"}
                continue
            stats = {"llama_vs_bulk": compare(files["llama"], files["bulk"], tokens, prompt_len),
                     "llama_vs_16row": compare(files["llama"], files["rows16"], tokens, prompt_len),
                     "bulk_vs_16row": compare(files["bulk"], files["rows16"], tokens, prompt_len)}
            scalar = exe("gemma4_reference_probe")
            if prompt_len <= scalar_max and scalar.exists():
                files["scalar"] = WORK / f"scalar-{label}.g4lg"
                say(f"      exact CPU reference (FP32, scalar) on the same tokens; this takes a while…")
                code, text, timings["scalar_s"] = run([scalar, "--model", path, "--tokens-in", tokens_path,
                                                       "--tokens-out", WORK / f"scalar-tokens-{label}.i32",
                                                       "--logits-out", files["scalar"], "--first", first],
                                                      timeout=6 * 3600)
                if code == 0:
                    stats["scalar_vs_bulk"] = compare(files["scalar"], files["bulk"], tokens, prompt_len)
                    stats["scalar_vs_16row"] = compare(files["scalar"], files["rows16"], tokens, prompt_len)
                    stats["scalar_vs_llama"] = compare(files["scalar"], files["llama"], tokens, prompt_len)
                else:
                    say(f"      exact CPU reference failed (exit {code}): {text.strip()[-300:]}")
            for name, s in stats.items():
                for line in describe(name.replace("_", " "), s):
                    say(line)
            say(f"      time: llama.cpp {timings['llama_cpp_s']} s, Gufo bulk {timings['gufo_bulk_s']} s, "
                f"16-row {timings['gufo_rows16_s']} s" +
                (f", exact CPU reference {timings['scalar_s']} s" if "scalar_s" in timings else ""))
            per_model[label] = {"prompt_tokens": prompt_len, "reply_tokens": generated, "first_row": first,
                                "timings": timings, "stats": stats}
            for f in files.values():
                f.unlink(missing_ok=True)
            RESULTS["stages"]["C_llama_cpp"] = {**out, path.name: per_model}
        out[path.name] = per_model
    RESULTS["stages"]["C_llama_cpp"] = out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lengths", default="2000,8000,16000,30000",
                        help="approximate prompt lengths in tokens (default 2000,8000,16000,30000)")
    parser.add_argument("--reply", type=int, default=256, help="reply tokens Gufo writes (default 256)")
    parser.add_argument("--only", help="only model files whose name contains this text (e.g. q4_0 or Q8_0)")
    parser.add_argument("--skip", default="", help="stages to skip, e.g. A,B")
    parser.add_argument("--scalar-max", type=int, default=3000,
                        help="run the exact CPU reference for prompts up to this many tokens (default 3000; 0: never)")
    args = parser.parse_args()
    say("Gemma 4 12B numerical fidelity (synthetic text only)")
    say(f"time: {RESULTS['started']}")
    build = HERE / "BUILD-INFO.txt"
    if build.is_file():
        for line in build.read_text(encoding="utf-8", errors="replace").splitlines()[:3]:
            say("build: " + line)
        RESULTS["build_info"] = build.read_text(encoding="utf-8", errors="replace")
    targets, drafters, _ = g12.find_files()
    if args.only:
        targets = [t for t in targets if args.only.lower() in t[0].name.lower()]
    if not targets:
        say("No Gemma 4 12B model file found (LM Studio's folders or beside this script).")
        return
    if not drafters:
        path, meta = g12.download_drafter()
        drafters = [(path, meta)] if path else []
    drafter = drafters[0][0] if drafters else None
    RESULTS["models"] = {p.name: {"path": str(p), "bytes": p.stat().st_size} for p, _ in targets}
    RESULTS["drafter"] = {"path": str(drafter), "bytes": drafter.stat().st_size} if drafter else None
    for p, _ in targets:
        say(f"model: {p}")
    say(f"drafter: {drafter or 'none'}")
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}
    if "A" not in skip:
        stage_kernels()
    if "B" not in skip:
        stage_model(targets, drafter)
    if "C" not in skip:
        stage_reference(targets, [int(x) for x in args.lengths.split(",") if x.strip()], args.reply,
                        args.scalar_max)
    say("\nPoints of comparison (the extension's 31B, docs/models/gemma-4-31b/QUALITY.md): GPU decode vs its "
        "scalar reference mean KL ~1e-6 (limit 1e-5); vs llama.cpp at a 16K turn: mean KL 0.0092, top-1 98.0%.")


if __name__ == "__main__":
    stamp = time.strftime("%Y%m%d-%H%M%S")
    try:
        main()
    finally:
        RESULTS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (HERE / f"fidelity-{stamp}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
        (HERE / f"fidelity-{stamp}.json").write_text(json.dumps(RESULTS, indent=1, default=str), encoding="utf-8")
        print(f"\nResults saved to fidelity-{stamp}.txt and .json")
