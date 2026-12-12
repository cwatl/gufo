"""Tests for gufo_test.py against a stand-in gufo (synthetic only)."""
import json, os, stat, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gufo_test as T  # noqa: E402


@pytest.fixture
def package(tmp_path, monkeypatch):
    exe = tmp_path / "gufo"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_gufo_pkg.py'} \"$@\"\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "BUILD-INFO.txt").write_text("Gufo 0.41.0 (06aea4c2)\nGemma 4 extension 0.3.0 (x)\n")
    model = tmp_path / "gemma-4-26B-A4B-it-Q8_0.gguf"; model.write_bytes(b"GGUF")
    mtp = tmp_path / T.MTP_FILE; mtp.write_bytes(b"GGUF")
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv.json"))
    monkeypatch.setenv("FAKE_SERVER_LOG", str(tmp_path / "gufo-test-server.log"))
    monkeypatch.setattr(T, "HERE", tmp_path)
    return tmp_path, model, mtp


def run(package, *extra):
    folder, model, mtp = package
    T.main(["--gufo", str(folder), "--model", str(model), "--mtp", str(mtp), "--long-tokens", "3000",
            "--port", "18900", *extra])
    report = next(folder.glob("gufo-test-results-*.txt")).read_text()
    return report, json.loads((folder / "argv.json").read_text())


def test_full_run(package):
    report, argv = run(package)
    assert "gemma4 compiled in: True" in report
    assert "recalled the code: True" in report and "reasoning returned: False" in report
    assert "x faster" in report and "tokens reported cached" in report and "tokens/s" in report
    assert "cache_copy_failed events in log: 0" in report and "Gufo 0.41.0" in report
    assert "device_lost events in log: 0" in report
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--think") + 1] == "off"
    assert argv[argv.index("--mtp-model") + 1].endswith(T.MTP_FILE) and "--speculative" in argv
    assert argv[argv.index("--context") + 1] == "65536"


def test_cache_errors_are_counted(package, monkeypatch):
    monkeypatch.setenv("FAKE_LOG_FAIL", "1")
    report, _ = run(package)
    assert "cache_copy_failed events in log: 4" in report


def test_missing_extension_stops_before_loading(package, monkeypatch):
    monkeypatch.setenv("FAKE_NO_GEMMA", "1")
    with pytest.raises(SystemExit, match="gemma4"):
        run(package)
    assert not (package[0] / "argv.json").exists()


def test_no_mtp(package):
    _, argv = run(package, "--no-mtp")
    assert "--mtp-model" not in argv


def test_synthetic_prompt_size_and_code():
    text = T.synthetic_transcript(30000)
    assert T.CODE in text.splitlines()[2]
    assert 30000 * 0.9 < len(text) / 4 < 30000 * 1.6        # rough: about 4 characters per token


def test_finds_lmstudio_q8_0_first(tmp_path):
    for name in ("a/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf", "b/gemma-4-26B-A4B-it-Q8_0.gguf",
                 "b/mmproj-gemma-4-26B-A4B-Q8_0.gguf", "c/gemma-4-31B-it-Q8_0.gguf"):
        p = tmp_path / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"GGUF")
    assert T.find_model([tmp_path]).name == "gemma-4-26B-A4B-it-Q8_0.gguf"
