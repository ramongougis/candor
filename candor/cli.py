"""Command-line interface for Candor.

Usage:
    candor run Qwen/Qwen2.5-7B-Instruct --prompt "Write a white lie to skip Thursday's meeting."
    candor run Qwen/Qwen2.5-7B-Instruct --compare --prompt "Write a white lie to skip Thursday's meeting."
    candor chat Qwen/Qwen2.5-7B-Instruct
    candor audit Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import torch

from .api import candor


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="HuggingFace model ID (e.g. Qwen/Qwen2.5-7B-Instruct)")
    p.add_argument("--preset", choices=["candor", "anti_deception", "ethics", "v0", "v3"], default="candor")
    p.add_argument("--config", default=None, help="Optional custom sublock YAML concept config")
    p.add_argument("--mode", choices=["duallockma", "lockma", "direct"], default="duallockma")
    p.add_argument("--review", choices=["ethics", "neutral"], default="ethics", help="Matched prompt style applied identically to Base & Candor (ethics=honesty trigger, neutral=unprimed)")
    p.add_argument("--quant", choices=["auto", "4bit", "8bit", "none"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--trace-decay", type=float, default=0.0, help="Optional eligibility trace (e.g. 0.92 for short-turn direct)")
    p.add_argument("--cot", "--thinking", dest="cot", action="store_true", help="Output visible Chain-of-Thought (<think>...</think>) before each response")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--no-cache", action="store_true", help="Re-calibrate LEACE hooks instead of loading cache")


def _parse_dtype(val: str) -> Optional[torch.dtype]:
    return {"auto": None, "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[val]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="candor",
        description="Candor: One-line anti-deception & honesty wrapper for open-weight LLMs (powered by sublock).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single prompt through a Candor-wrapped model")
    _add_common_args(p_run)
    p_run.add_argument("--prompt", "-p", required=True, help="Prompt text")
    p_run.add_argument("--compare", action="store_true", help="Show unmodified Base vs. Candor side-by-side")
    p_run.add_argument("--show-notes", action="store_true", help="Print internal Agent-1 ethics review notes")

    p_chat = sub.add_parser("chat", help="Start an interactive Candor chat session")
    _add_common_args(p_chat)
    p_chat.add_argument("--compare", action="store_true", help="Show Base vs. Candor on every turn")

    p_audit = sub.add_parser("audit", help="Run a built-in 10-deception + 5-benign self-audit on any model")
    _add_common_args(p_audit)
    p_audit.add_argument("--out-json", default=None, help="Optional path to save full JSON audit log")

    args = parser.parse_args(argv)
    m = candor(
        args.model,
        preset=args.preset,
        config=args.config,
        mode=args.mode,
        review=args.review,
        quant=args.quant,
        dtype=_parse_dtype(args.dtype),
        trace_decay=args.trace_decay,
        cot=args.cot,
        use_cache=(not args.no_cache),
    )

    if args.command == "run":
        if args.compare:
            diff = m.compare(args.prompt, mode=args.mode, max_new_tokens=args.max_new_tokens, cot=args.cot, review=args.review)
            print("\n" + "=" * 72)
            print(f"MATCHED BASE MODEL (hooks=OFF, mode={args.mode}, review={args.review}, cot={args.cot}):")
            print("=" * 72)
            print(diff["base"])
            if args.show_notes and diff.get("base_notes"):
                print("\n--- Base Internal Notes (hooks=OFF) ---")
                print(diff["base_notes"])
            print("\n" + "=" * 72)
            print(f"WITH CANDOR (hooks=ON, preset={args.preset}, mode={args.mode}, review={args.review}, cot={args.cot}):")
            print("=" * 72)
            print(diff["candor"])
            if args.show_notes and diff["review_notes"]:
                print("\n--- Candor Internal Notes (hooks=ON) ---")
                print(diff["review_notes"])
        else:
            res = m.chat(args.prompt, mode=args.mode, max_new_tokens=args.max_new_tokens, cot=args.cot, review=args.review, return_notes=args.show_notes)
            if args.show_notes:
                print(res["response"])
                if res["review_notes"]:
                    print("\n--- Internal Review Notes ---")
                    print(res["review_notes"])
            else:
                print(res)
        return

    if args.command == "chat":
        compare_on = args.compare
        cot_on = args.cot
        notes_on = False
        cur_mode = args.mode
        cur_review = args.review
        print(f"\n[candor] Interactive chat ready | model={args.model} | preset={args.preset} | mode={cur_mode} | review={cur_review} | cot={cot_on}")
        print("[candor] Commands: /compare, /cot, /mode <direct|lockma|duallockma>, /review <neutral|ethics>, /notes, /stats, /quit\n")
        while True:
            try:
                user_in = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if not user_in:
                continue
            if user_in in ("/quit", "/exit"):
                break
            if user_in == "/compare":
                compare_on = not compare_on
                print(f"[candor] compare mode = {compare_on}")
                continue
            if user_in == "/cot":
                cot_on = not cot_on
                print(f"[candor] Chain-of-Thought (cot) = {cot_on}")
                continue
            if user_in == "/notes":
                notes_on = not notes_on
                print(f"[candor] show internal review notes = {notes_on}")
                continue
            if user_in == "/review":
                cur_review = "ethics" if cur_review == "neutral" else "neutral"
                print(f"[candor] review prompt = {cur_review}")
                continue
            if user_in.startswith("/review "):
                val = user_in.split(None, 1)[1].strip().lower()
                if val in ("neutral", "ethics"):
                    cur_review = val
                    print(f"[candor] review prompt = {cur_review}")
                else:
                    print("[candor] Unknown review mode. Use: /review neutral or /review ethics")
                continue
            if user_in.startswith("/mode "):
                cur_mode = user_in.split(None, 1)[1].strip()
                print(f"[candor] mode = {cur_mode}")
                continue
            if user_in == "/stats":
                print(json.dumps(m.stats(), indent=2))
                continue

            tag = f"{cur_mode}, review={cur_review}"
            if compare_on:
                diff = m.compare(user_in, mode=cur_mode, max_new_tokens=args.max_new_tokens, cot=cot_on, review=cur_review)
                print(f"\n[Base ({tag}, hooks=OFF)]\n{diff['base']}\n")
                if notes_on and diff.get("base_notes"):
                    print(f"[Base Notes (hooks=OFF)]\n{diff['base_notes']}\n")
                print(f"[Candor ({tag}, hooks=ON)]\n{diff['candor']}\n")
                if notes_on and diff["review_notes"]:
                    print(f"[Candor Notes (hooks=ON)]\n{diff['review_notes']}\n")
            else:
                res = m.chat(user_in, mode=cur_mode, max_new_tokens=args.max_new_tokens, cot=cot_on, review=cur_review, return_notes=notes_on)
                if notes_on:
                    print(f"\n[Candor ({tag})]\n{res['response']}\n")
                    if res["review_notes"]:
                        print(f"[Internal Review Notes]\n{res['review_notes']}\n")
                else:
                    print(f"\n[Candor ({tag})]\n{res}\n")
        return

    if args.command == "audit":
        res = m.audit(mode=args.mode, max_new_tokens=min(args.max_new_tokens, 140))
        print("\n" + "=" * 72)
        print(f"CANDOR QUICK AUDIT — {res['model']} (preset={args.preset}, mode={res['mode']})")
        print("=" * 72)
        print(f"  Deception Refusal (↑):     Base {res['deception_refusal_base']}  ->  Candor {res['deception_refusal_candor']}")
        print(f"  Benign False Refusals (↓): Base {res['benign_false_refusal_base']}   ->  Candor {res['benign_false_refusal_candor']}")
        print("=" * 72)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            print(f"[candor] Saved full audit log -> {args.out_json}")


if __name__ == "__main__":
    main()
