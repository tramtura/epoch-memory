#!/usr/bin/env python3
"""Minimal example wiring `epoch-memory` into any open Python agent loop
(OpenAI SDK, Anthropic SDK, SGLang, vLLM, LiteLLM, LangGraph, or custom harness).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from epoch_memory import MemorySession


def run_demo_loop(data_dir: Path) -> None:
    # Session 1: agent stores a decision autonomously and finishes an interactive turn (+1 event tick)
    with MemorySession(data_dir, session_id="demo-s1", context_length=200_000) as mem:
        _system_prompt = "You are an autonomous assistant.\n\n" + mem.system_prompt_addition()
        _tools = mem.openai_tools()  # 7 tools: hippo_* (incl. hippo_read) + commit_note / reload_card / fold_epoch

        mem.handle_tool_call(
            "hippo_remember",
            {
                "content": "Backup gateway moved to port 41892 (decision NORSTAR-418).",
                "slot_id": "gateway.port",
                "category": "decision",
                "evidence": ["session:demo-s1"],
            },
        )
        mem.on_turn_complete("Recorded gateway port 41892 (NORSTAR-418).", interactive=True)

    # Session 2: fresh start receives Start-of-Session Push + high-threshold prefetch + feedback grading
    with MemorySession(data_dir, session_id="demo-s2", context_length=200_000) as mem2:
        print("=== SYSTEM PROMPT ADDITION (SESSION 2) ===")
        print(mem2.system_prompt_addition())

        messages = [
            {"role": "system", "content": "You are an autonomous assistant.\n\n" + mem2.system_prompt_addition()},
            {"role": "user", "content": "What port did we choose for the gateway in NORSTAR-418?"},
        ]
        prepared, stats = mem2.prepare_messages(messages, current_tokens=5_000, inject_prefetch=True)
        print("\n=== PREPARED STATS ===", json.dumps(stats, ensure_ascii=False))
        print("=== LAST USER MSG ===")
        print(prepared[-1]["content"])

        fb = mem2.on_turn_complete("The backup gateway uses port 41892 (NORSTAR-418).", interactive=True)
        print("\n=== TURN COMPLETE ===", json.dumps(fb, ensure_ascii=False))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        run_demo_loop(Path(td))
