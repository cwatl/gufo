Gufo + Gemma 4 for Windows: test package (unofficial)

This is Gufo 0.41.0 with the community Gemma 4 extension 0.3.0 compiled in, built by
GitHub Actions for AMD Strix Halo (gfx1151). It has not been tested on a GPU by the build.
See BUILD-INFO.txt for the exact versions.

One change from upstream Gufo, Windows only: RAM-cache segments of 1 GiB instead of 128 MiB,
from akamotaco/gufo_win, where the smaller size made prompts past ~24K tokens fail.

Before testing:
- Leave Windows' GPU timeout (TDR) and the GPU memory allocation as they are for the first
  runs. The test reports the timeout it finds and counts any GPU resets in Gufo's log.
  If long prompts then reset the GPU, the Windows contributor's tdr_delay.bat can raise the
  timeout (it asks for administrator rights, needs a reboot, and its choice 2 puts the old
  values back; details in docs\WINDOWS-TDR.md). Microsoft documents these settings for
  driver testing and debugging, so change them only if a result calls for it.
- Memory: Gemma 4 26B-A4B Q8 with MTP uses about 30-32 GiB at 32-66K context (the Windows
  contributor's figures). If LM Studio or FastFlow also has a model loaded, unload it first.

To test (synthetic text only; nothing is sent anywhere):
1. Unzip this folder somewhere outside OneDrive, for example C:\GufoTest.
2. If LM Studio has a model loaded and memory is tight, unload it first.
3. Double-click Test-Gufo.cmd.
   It finds your LM Studio Gemma 4 26B-A4B 8-bit file, downloads the MTP drafter once
   (about 0.5 GB, checksum-verified), starts Gufo on 127.0.0.1, runs the checks, stops Gufo,
   and saves gufo-test-results-<time>.txt in this folder.

To compare with LM Studio in the same run: start LM Studio's server with the same model
loaded, then from a Command Prompt in this folder run:
    Test-Gufo.cmd --lmstudio

Other options: --model "path\to\model.gguf"   --context 65536   --long-tokens 30000   --no-mtp

Gemma 4 12B (since run 3)
This build carries a patch to the Gemma 4 extension so Gemma 4 12B can run: its global layers put
16 query heads on one key/value head, and the decode attention kernel expected 8. The 26B and 31B
launch exactly as before.
- Test-Attention.cmd: the extension's GPU attention test, every kernel shape (26B, 31B and 12B)
  against an FP64 calculation. Synthetic numbers; a minute or two. Send back attention-test-*.txt.
- Check-Gemma12B.cmd: for every Gemma 4 12B GGUF in LM Studio's models folder (or beside it):
  compares its chat template with the one Gufo uses (the extension's 23 golden conversations,
  gemma4_template_goldens.json), then reads a ~10,000-token synthetic prompt and writes replies,
  without and with the 12B MTP drafter (downloaded from unsloth/gemma-4-12b-it-GGUF into
  %LOCALAPPDATA%\GufoTest if none is on the computer). A few minutes per model file.
  Send back gemma12b-check-*.txt, and any gemma12b-template-diff-*.txt.

Numerical fidelity (since run 4)
- Check-Fidelity.cmd: unattended, roughly an hour with both 12B files. Writes fidelity-*.txt and .json.
  A. The extension's kernel tests against FP64 calculations.
  B. Per 12B file, with the MTP drafter: gemma4_target_test (GPU vs the extension's scalar CPU
     implementation of the same model: decode, verification and prefill logits, a 1,542-token
     conversation, session state, greedy MTP bit-equality) and gemma4_artifact_test (tokenizer
     against llama.cpp's token ids, drafter binding). Limits are the extension's own.
  C. Independent reference: llama.cpp 1.1.1 (the release Gufo pins as its reference) on the CPU,
     teacher-forced on the same file and tokens as Gufo, at about 2K, 8K, 16K and 30K tokens of
     SessionScribe's fictional sample transcripts plus a 256-token reply. Compares full-vocabulary
     logits through Gufo's prompt-reading path and its 16-row path.
  Options: --lengths 2000,8000 (shorter run), --only q4_0, --skip A,B.
  Since run 6: prompts go to Gufo through a file (the 16K and 30K lengths failed before on Windows'
  command-line limit); at prompts up to 3,000 tokens the extension's exact scalar CPU reference (FP32)
  runs on the same tokens as a third arm (slow: --scalar-max 0 skips it); stage B also runs a 26B-A4B
  control and reruns a failing model test with HIP kernels serialized.
