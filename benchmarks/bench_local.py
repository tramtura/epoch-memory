#!/usr/bin/env python3
"""Reproducible local benchmark for ``epoch-memory`` (zero external dependencies, no GPU/LLM required).

Measures:
  1. HippoGraph L4 write + hybrid recall (FTS5/BM25 + Entity-PPR) latency (p50/p99) on 500 records
  2. Event-driven forgetting invariants: +5-year OS clock shift & 1,000 cron calls = 0.0% strength loss
  3. Bitemporal superseded_by leakage rate across 50 slot updates (target: 0.0%)
  4. Epoch-ReFold L3/L5 Tier 1 dead-tool eviction token savings & verbatim card reload fidelity

Usage:
  python benchmarks/bench_local.py
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from epoch_memory import EpochRefoldContextEngine, HippoGraphStore


def _estimate_chars(messages) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def run_benchmark() -> dict:
    results: dict = {}

    with tempfile.TemporaryDirectory(prefix="epoch_bench_") as tmp:
        root = Path(tmp)
        fake_now = [1_750_000_000.0]
        store = HippoGraphStore(root / "hippograph.db", clock=lambda: fake_now[0])

        # 1. Write 500 realistic records across 50 services
        t0 = time.perf_counter()
        for i in range(500):
            svc = f"service_{i % 50}"
            store.remember(
                f"Module {svc} routes traffic through gateway_{i % 10}.py on :{8000 + (i % 50)} (revision {i}).",
                slot_id=f"arch.{svc}.rev{i // 50}",
                title=f"{svc} config",
                category="decision" if i % 5 == 0 else "general",
                evidence=[f"deploy/log_{i}.txt"],
            )
        write_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Measure 100 hybrid recall queries (FTS5/BM25 + Entity-PPR)
        latencies_ms = []
        for i in range(100):
            q = f"service_{i % 50} gateway_{i % 10}.py :{8000 + (i % 50)}"
            s0 = time.perf_counter()
            hits = store.search(q, limit=5)
            latencies_ms.append((time.perf_counter() - s0) * 1000.0)
            assert hits, f"Expected recall hits for {q}"

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p99 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))]

        # 3. Supersede 50 slots and verify 0% stale leakage (searching directly for the retired revision text!)
        leaks = 0
        for i in range(50):
            slot = f"arch.service_{i}.rev0"
            store.remember(
                f"Module service_{i} migrated permanently to port :{9000 + i} (v2_final).",
                slot_id=slot,
                category="decision",
            )
            hits = store.search(f"service_{i} revision {i} :{8000 + (i % 50)}", limit=10)
            if any(h["slot_id"] == slot and f"revision {i}" in h["text"] for h in hits):
                leaks += 1

        # 4. Clock-shift (+5 years) & 1,000 non-interactive cron turns invariance
        probe = store.remember(
            "Critical release freeze policy for billing_worker.py.",
            slot_id="policy.freeze",
            category="decision",
        )
        before_strength = store.compute_strength(store.get(probe["rec_id"]))
        fake_now[0] += 5 * 365 * 86400  # +5 years OS clock jump
        assert store.decay_sweep() == 0
        after_strength = store.compute_strength(store.get(probe["rec_id"]))
        clock_loss_pct = round((before_strength - after_strength) * 100.0, 4)

        store.close()

        # Verify 1,000 real non-interactive cron calls through MemorySession emit 0 ticks
        from epoch_memory import MemorySession
        with MemorySession(root, session_id="cron-bench") as cron_sess:
            t_start = cron_sess.store.current_tick()
            for _ in range(1000):
                cron_sess.on_turn_complete("cron heartbeat ok", interactive=False)
            cron_ticks_delta = cron_sess.store.current_tick() - t_start

        # 5. Epoch-ReFold Tier 1 eviction on a realistic 10-turn tool-heavy transcript
        ctx = EpochRefoldContextEngine(
            context_length=200_000,
            soft_prune_tokens=40_000,
            proactive_prune_min_reclaim_tokens=10_000,
            card_min_chars=1200,
            protected_user_turns_for_prune=2,
        )
        ctx.on_session_start("bench-session", data_home=str(root))
        messages = [{"role": "system", "content": "You are an infrastructure engineer."}]
        raw_blobs = []
        for turn in range(10):
            blob = f"=== LOG TURN {turn} ===\n" + (f"metric_node_{turn}=ok latency=12ms\n" * 600)
            raw_blobs.append(blob)
            messages.append({"role": "user", "content": f"Inspect logs for node_{turn}."})
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{turn}",
                            "type": "function",
                            "function": {"name": "read_log", "arguments": json.dumps({"node": turn})},
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"tc_{turn}", "name": "read_log", "content": blob})
            messages.append({"role": "assistant", "content": f"Node {turn} is healthy (12ms)."})

        chars_before = _estimate_chars(messages)
        est_tokens_before = chars_before // 3
        pruned_msgs, n_pruned = ctx.prune_tool_results_only(messages, current_tokens=est_tokens_before)
        chars_after = _estimate_chars(pruned_msgs)
        reduction_ratio = round(chars_before / max(1, chars_after), 2)

        # Verify verbatim reload of Card C-001
        reloaded = json.loads(ctx.handle_tool_call("reload_card", {"card_id": "C-001"}))
        verbatim_ok = reloaded.get("content") == raw_blobs[0]

        results = {
            "hippograph_500_writes_ms": round(write_ms, 1),
            "hippograph_search_p50_ms": round(p50, 2),
            "hippograph_search_p99_ms": round(p99, 2),
            "bitemporal_superseded_leaks": leaks,
            "clock_shift_5y_strength_loss_pct": clock_loss_pct,
            "cron_1000_calls_tick_delta": cron_ticks_delta,
            "epoch_refold_tier1_pruned_tools": n_pruned,
            "epoch_refold_chars_before": chars_before,
            "epoch_refold_chars_after": chars_after,
            "epoch_refold_tier1_reduction_x": reduction_ratio,
            "reload_card_verbatim_exact": verbatim_ok,
        }

    return results


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
