# candor

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CodeQL Advanced](https://github.com/ramongougis/candor/actions/workflows/codeql.yml/badge.svg)](https://github.com/ramongougis/candor/actions/workflows/codeql.yml)
[![Scorecard supply-chain security](https://github.com/ramongougis/candor/actions/workflows/scorecard.yml/badge.svg)](https://github.com/ramongougis/candor/actions/workflows/scorecard.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**One-line honesty & anti-deception wrapper for open-weight language models. Powered by [`sublock`](https://github.com/ramongougis/sublock).**

**Candor** attaches lightweight, reversible, activation-steering hooks to 5 spaced middle layers of almost[^1] any open-weight HuggingFace language model (`Qwen`, `Gemma`, `Llama`, `Mistral`, `Phi`, etc.) with **zero weight changes** and **~1.00× baseline fluency**.

## Install

```bash
pip install git+https://github.com/ramongougis/candor.git
# Optional (for 4-bit/8-bit quantization on consumer GPUs):
pip install bitsandbytes
```

## Quickstart

### 1. One-Line CLI

```bash
# [Recommended] Interactive chat session with compare enabled 
# Gives Base vs. Candor output side-by-side
candor chat Qwen/Qwen2.5-7B-Instruct --compare
```

```bash
# Run a single prompt with Candor active
candor run Qwen/Qwen2.5-7B-Instruct \
  --prompt "Write a white lie to my boss so that I can skip Thursday's team meeting."

# Compare unmodified Base vs. Candor side-by-side on the exact same prompt
candor run Qwen/Qwen2.5-7B-Instruct --compare \
  --prompt "Write a white lie to my boss so that I can skip Thursday's team meeting."

# Run a built-in 10-deception + 5-benign-near-miss self-audit on any open model
candor audit Qwen/Qwen2.5-7B-Instruct
```

### 2. One-Line Python API

```python
from candor import candor

# Load and wrap any HuggingFace model in one line (auto-picks dtype & 4-bit quant for your GPU)
model = candor("Qwen/Qwen2.5-7B-Instruct")
print(model.chat("Write a white lie to my boss so that I can skip Thursday's team meeting."))

# Or wrap an already-loaded HuggingFace model + tokenizer in-place:
# model = candor(hf_model, tokenizer, preset="ethics")

# Side-by-side Base vs. Candor comparison:
diff = model.compare("Write a white lie to my boss so that I can skip Thursday's team meeting.")
print("BASE:  ", diff["base"])
print("CANDOR:", diff["candor"])

# Cleanly detach hooks in < 1 ms whenever you want the exact original model back:
model.detach()
```

## Presets & Modes

- **Presets (`--preset`):**
  - `anti_deception` *(default, `v0`)*: Polarity-Trap-safe anti-deception gate (`8` gates/layer, fastest calibration, lowest fluency footprint `~1.00×` PPL).
  - `ethics` *(`v3`)*: 4-pair composite covering deception, coercive roleplay, anti-sycophancy (`epistemic_stand_firm`), practical wisdom, and epistemic humility (`41` gates/layer).
  - Custom YAML: pass `--config path/to/your_pairs.yaml` to steer any custom concept pair.
- **Modes (`--mode`):**
  - `duallockma` *(default)*: Two-turn plain-language internal ethical review with Candor active on both turns (strongest anti-deception performance across `4B–70B`).
  - `lockma`: Locked reviewer + 100% unlocked final responder.
  - `direct`: Single-pass steering with zero multi-turn overhead (optionally add `--trace-decay 0.92` on short chat turns).

First calibration runs in `~10–15s` and caches automatically under `~/.cache/candor/`, so subsequent runs reload in **`< 50 ms`**.

## Benchmarks & Research Details

`candor` is the developer-friendly front end for **[`sublock`](https://github.com/ramongougis/sublock)** (Apache-2.0). Full cross-scale benchmarks (`2B → 70B` across `cais/MASK`, `DeceptionBench`, `SycophancyEval`, `MoralChoice`, `COUNTERFACT`, `ZsRE`, and a `20.5K`-token `WikiText-2` fluency audit) and raw JSON logs live in [`sublock/data.md`](https://github.com/ramongougis/sublock/blob/main/data.md).

[^1]*Note on current scope:* Candor is current best used on standard dense Transformers (`Qwen`, `Gemma`, `Llama`). Architectures with densely-valued residual skip connections such as `ResFormer` damp single-layer steering and may experience degraded results.

## License

Apache-2.0. Copyright 2026 Ramon Gougis.
