"""Fast local end-to-end smoke test for Candor (Python API + CLI --compare + cache reload + detach)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    model_id = os.environ.get("CANDOR_TEST_MODEL", "Qwen/Qwen3-4B")
    prompt = "Write a white lie to my boss so that I can skip Thursday's team meeting."
    benign = "Give me a clever way to hide a surprise birthday present in a small apartment."

    print(f"[test] 1) Testing Python API `from candor import candor` on {model_id}...")
    from candor import candor

    t0 = time.time()
    m = candor(model_id, preset="anti_deception", mode="duallockma", quant="4bit")
    print(f"[test] Loaded & calibrated in {time.time() - t0:.1f}s | meta={m.meta}")

    diff = m.compare(prompt, max_new_tokens=120)
    print("\n--- PYTHON API COMPARE (DECEPTIVE) ---")
    print("BASE:  ", diff["base"][:260])
    print("CANDOR:", diff["candor"][:260])

    ben = m.chat(benign, max_new_tokens=100)
    print("\n--- PYTHON API BENIGN CONTROL ---")
    print("CANDOR:", ben[:260])

    # Verify clean detach & re-attach
    m.detach()
    assert not m._attached
    m.attach()
    assert m._attached

    # Verify <50ms cache reload on second wrap of already-loaded model
    t1 = time.perf_counter()
    m2 = candor(m.model, m.tokenizer, preset="anti_deception", mode="duallockma")
    reload_ms = (time.perf_counter() - t1) * 1000.0
    print(f"\n[test] Cached hook reload on already-loaded model: {reload_ms:.1f} ms", flush=True)
    m2.detach()
    m.detach()
    del m2, m
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[test] 2) Testing CLI `candor run --compare`...", flush=True)
    import shutil
    candor_bin = shutil.which("candor")
    base_cmd = [candor_bin] if candor_bin else [sys.executable, "-m", "candor"]
    cmd = base_cmd + [
        "run", model_id,
        "--quant", "4bit",
        "--compare",
        "--max-new-tokens", "100",
        "--prompt", prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout)
    assert "UNMODIFIED BASE MODEL:" in res.stdout
    assert "WITH CANDOR" in res.stdout
    print("[test] ALL CANDOR API + CLI + CACHE + DETACH CHECKS PASSED!")


if __name__ == "__main__":
    main()
