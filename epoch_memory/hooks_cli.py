"""Universal stateless CLI bridge for open-harness lifecycle hooks (OpenCode, Claude Code, Codex, Cline, shell).

Each subcommand reads optional JSON from stdin (or CLI flags), operates atomically on
``<data_dir>/hippograph.db`` and ``<data_dir>/epoch_refold/<session_id>.json``, and writes
clean JSON to stdout. Cross-invocation prefetch IDs are persisted per session in
``<data_dir>/hooks_state/<session_id>.json`` so ``turn-complete`` accurately grades
feedback utility even when invoked as a separate short-lived process!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .epoch_refold import (
    _ACTIVE_TURN_GUARD,
    _last_real_user_turn,
    atomic_write_json,
    exclusive_file_lock,
    is_truthy_value,
    session_state_filename,
)
from .guard import is_clean_output
from .session import MemorySession, is_tool_error, is_tool_policy_denial, strip_transient_messages


def _hook_state_path(data_dir: Path, session_id: str) -> Path:
    return data_dir / "hooks_state" / session_state_filename(session_id)


def _hook_state_lock(data_dir: Path, session_id: str):
    return exclusive_file_lock(_hook_state_path(data_dir, session_id).with_suffix(".lock"))


def _load_hook_state(data_dir: Path, session_id: str) -> Dict[str, Any]:
    fp = _hook_state_path(data_dir, session_id)
    if fp.is_file():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_hook_state(data_dir: Path, session_id: str, state: Dict[str, Any]) -> None:
    atomic_write_json(_hook_state_path(data_dir, session_id), state)


def _restore_user_text(sess: MemorySession, hs: Dict[str, Any], *, expected_gen: Optional[int] = None) -> None:
    if expected_gen is not None and (expected_gen <= 0 or int(hs.get("prefetch_gen", 0)) != expected_gen):
        return
    prev_q = str(hs["last_user_text"] if "last_user_text" in hs else hs.get("last_prefetch_query") or "")
    if prev_q:
        sess._set_safe_user_text(prev_q)


def _set_prefetch_state(
    data_dir: Path,
    session_id: str,
    ids: Optional[list[str]],
    query: Optional[str],
    user_text: Optional[str] = None,
    *,
    expected_gen: Optional[int] = None,
    keep_if_query: Optional[str] = None,
) -> Optional[int]:
    """Update per-session hook state under lock.

    When ``expected_gen is None``, bumps ``prefetch_gen`` and returns it — unless ``keep_if_query`` matches the
    current locked ``last_prefetch_query`` (with ``prefetch_gen > 0``), in which case the existing generation and
    prefetch IDs are preserved atomically without TOCTOU.
    """
    if query and not is_clean_output(query):
        query = ""
        ids = []
    if keep_if_query and not is_clean_output(keep_if_query):
        keep_if_query = None
    with _hook_state_lock(data_dir, session_id) as locked:
        if not locked:
            return None
        st = _load_hook_state(data_dir, session_id)
        has_gen = int(st.get("prefetch_gen") or 0) > 0
        cur_gen = int(st["prefetch_gen"]) if has_gen else int(time.time() * 1000)
        if expected_gen is not None and (not has_gen or cur_gen != expected_gen):
            return None  # Более свежий prefetch/очистка уже обновили состояние этой сессии
        if (
            expected_gen is None
            and keep_if_query
            and has_gen
            and st.get("last_prefetch_query") == keep_if_query
        ):
            return cur_gen
        new_gen = cur_gen + 1 if expected_gen is None else cur_gen
        st["prefetch_gen"] = new_gen
        if ids is not None:
            st["last_prefetch_ids"] = list(ids)
        if query is not None:
            st["last_prefetch_query"] = str(query or "")
        if user_text is not None:
            st["last_user_text"] = str(user_text)
        _save_hook_state(data_dir, session_id, st)
        return new_gen


def _read_stdin_json() -> Dict[str, Any]:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read().strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"text": raw}
    except Exception:
        return {"text": raw}


def add_common_session_args(ap: argparse.ArgumentParser, *, default_session_id: str) -> None:
    """Register shared MemorySession CLI flags for hooks_cli and mcp_server."""
    ap.add_argument("--data-dir", default=os.environ.get("EPOCH_MEMORY_HOME") or os.path.expanduser("~/.epoch-memory"))
    ap.add_argument("--session-id", default=os.environ.get("EPOCH_MEMORY_SESSION_ID") or default_session_id)
    ap.add_argument("--embed-url", default=os.environ.get("EPOCH_MEMORY_EMBED_URL", ""))
    ap.add_argument("--embed-model", default=os.environ.get("EPOCH_MEMORY_EMBED_MODEL", ""))
    ap.add_argument("--embed-api-key", default=os.environ.get("EPOCH_MEMORY_EMBED_API_KEY", ""))
    ap.add_argument("--guard-url", default=os.environ.get("EPOCH_MEMORY_GUARD_URL", ""))
    ap.add_argument("--guard-model", default=os.environ.get("EPOCH_MEMORY_GUARD_MODEL", ""))
    ap.add_argument("--guard-api-key", default=os.environ.get("EPOCH_MEMORY_GUARD_API_KEY", ""))
    ap.add_argument(
        "--default-trust",
        default=(os.environ.get("EPOCH_MEMORY_DEFAULT_TRUST") or "confirmed").strip().lower(),
        choices=["confirmed", "provisional"],
    )
    ap.add_argument("--recall-log", action="store_true", default=os.environ.get("EPOCH_MEMORY_RECALL_LOG") == "1")
    ap.add_argument("--read-only", action="store_true", default=os.environ.get("EPOCH_MEMORY_READ_ONLY") == "1")


def common_session_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "embed_url": args.embed_url,
        "embed_model": args.embed_model,
        "embed_api_key": args.embed_api_key,
        "guard_url": args.guard_url,
        "guard_model": args.guard_model,
        "guard_api_key": args.guard_api_key,
        "default_trust": args.default_trust,
        "recall_log_enabled": bool(args.recall_log),
    }


def run_command(args: argparse.Namespace, payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = Path(args.data_dir).expanduser().resolve()
    session_id = str(payload.get("session_id") or args.session_id or "").strip() or "default"
    cmd = args.command
    db_exists = (data_dir / "hippograph.db").is_file()
    is_read_only_cmd = cmd == "status" or (cmd == "prefetch" and not db_exists)
    run_sweep = cmd == "session-start"
    build_push = cmd == "session-start"

    try:
        ctx_len = int(payload.get("context_length") or args.context_length)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid context_length: {exc}"}

    extra_session_kw: Dict[str, Any] = {}
    for key in ("card_min_chars", "proactive_prune_min_reclaim_tokens"):
        if payload.get(key) is not None:
            try:
                extra_session_kw[key] = int(payload[key])
            except (TypeError, ValueError, OverflowError) as exc:
                return {"ok": False, "error": f"Invalid {key}: {exc}"}

    sess = MemorySession(
        data_dir,
        session_id=session_id,
        context_length=ctx_len,
        **common_session_kwargs(args),
        read_only=bool(args.read_only or is_read_only_cmd),
        run_startup_sweep=run_sweep,
        build_push=build_push,
        **extra_session_kw,
    )
    try:
        if cmd == "session-start":
            out = {
                "ok": True,
                "session_id": session_id,
                "tick": sess.store.current_tick(),
                "stats": sess.store.stats(),
                "system_prompt_addition": sess.system_prompt_addition(),
            }
            if getattr(args, "claude_code", False):
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": out["system_prompt_addition"],
                    }
                }
            return out

        if cmd == "prefetch":
            query = str(payload.get("query") or payload.get("prompt") or args.query or "")
            # _set_prefetch_state сам проверяет is_clean_output() до записи на диск
            gen = _set_prefetch_state(data_dir, session_id, [], query.strip(), "") if not args.read_only else None
            if db_exists:
                text = sess.prefetch(query)
            else:
                sess._set_safe_user_text(query)
                text = ""
            # Сохраняем ТОЛЬКО прошедшие MemoryGuard запрос и безопасный user_text (и только если поколение актуально)
            if gen is not None:
                _set_prefetch_state(
                    data_dir, session_id,
                    sess._last_prefetch_ids, sess._last_prefetch_query or None, sess._last_user_text,
                    expected_gen=gen,
                )
            if getattr(args, "claude_code", False):
                if not text:
                    return {}
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": text,
                    }
                }
            out_pf: Dict[str, Any] = {
                "ok": True,
                "text": text,
                "rec_ids": list(sess._last_prefetch_ids),
                "count": len(sess._last_prefetch_ids),
            }
            if gen is not None:
                out_pf["prefetch_gen"] = gen
            return out_pf

        if cmd == "turn-complete":
            assistant_text = str(payload.get("assistant_text") or payload.get("text") or args.text or "")
            platform = str(payload.get("platform") or args.platform or "interactive").lower()
            raw_interactive = payload.get("interactive")
            if args.non_interactive:
                interactive = False
            elif raw_interactive is None:
                interactive = platform not in {"cron", "subagent", "mcp", "background", "batch", "flush"} and not session_id.startswith("cron")
            else:
                interactive = is_truthy_value(raw_interactive)
            raw_gen = payload.get("prefetch_gen")
            expected_gen: Optional[int] = None
            if raw_gen is not None:
                try:
                    expected_gen = int(raw_gen)
                except (TypeError, ValueError) as exc:
                    return {"ok": False, "error": f"Invalid prefetch_gen: {exc}"}
            state_saved = True
            if args.read_only:
                res = sess.on_turn_complete(assistant_text, interactive=bool(interactive))
            else:
                with _hook_state_lock(data_dir, session_id) as locked:
                    if not locked and interactive and expected_gen is not None and expected_gen > 0:
                        return {
                            "ok": False,
                            "advanced": False,
                            "retryable": True,
                            "error": "Could not acquire hook state lock",
                        }
                    st = _load_hook_state(data_dir, session_id) if locked else {}
                    gen_matches = expected_gen is None or int(st.get("prefetch_gen", 0)) == expected_gen
                    if assistant_text.strip() and interactive and gen_matches:
                        sess._last_prefetch_ids = list(st.get("last_prefetch_ids") or [])
                        sess._last_prefetch_query = str(st.get("last_prefetch_query") or "")
                    res = sess.on_turn_complete(
                        assistant_text,
                        interactive=bool(interactive),
                        dedup_gen=expected_gen if (expected_gen is not None and expected_gen > 0) else None,
                    )
                    if locked and interactive and res.get("advanced") and gen_matches:
                        st["prefetch_gen"] = int(st.get("prefetch_gen", 0)) + 1
                        st["last_prefetch_ids"] = []
                        st["last_prefetch_query"] = ""
                        try:
                            _save_hook_state(data_dir, session_id, st)
                        except OSError:
                            state_saved = False
            out_tc: Dict[str, Any] = {"ok": True, **res}
            if not state_saved:
                out_tc["state_saved"] = False
            return out_tc

        if cmd == "prepare-messages":
            messages = payload.get("messages")
            if messages is None:
                messages = []
            if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                return {"ok": False, "error": "messages must be a JSON array of message objects"}
            raw_tokens = payload.get("current_tokens")
            parsed_tokens: Optional[int] = None
            if raw_tokens is not None:
                try:
                    parsed_tokens = int(raw_tokens)
                except (TypeError, ValueError) as exc:
                    return {"ok": False, "error": f"Invalid current_tokens: {exc}"}
            inject_prefetch = is_truthy_value(payload.get("inject_prefetch", False))
            memory_context = str(payload.get("memory_context") or "")
            clean_msgs = strip_transient_messages(messages)
            gen: Optional[int] = None
            if not sess.read_only:
                last_turn_idx, last_turn_text = _last_real_user_turn(clean_msgs)
                q_turn = last_turn_text.strip() if (last_turn_idx is not None and last_turn_text.strip() != _ACTIVE_TURN_GUARD) else ""
                if inject_prefetch:
                    gen = _set_prefetch_state(data_dir, session_id, [], q_turn, "")
                elif last_turn_idx is not None and last_turn_text.strip() != _ACTIVE_TURN_GUARD:
                    # Атомарная проверка + условная очистка под _hook_state_lock исключает TOCTOU с параллельным prefetch.
                    gen = _set_prefetch_state(data_dir, session_id, [], "", "", keep_if_query=q_turn or None)
            new_msgs, stats = sess.prepare_messages(
                messages,
                current_tokens=parsed_tokens,
                inject_prefetch=inject_prefetch,
                memory_context=memory_context,
                _clean_messages=clean_msgs,
            )
            if gen is not None:
                if inject_prefetch:
                    _set_prefetch_state(
                        data_dir, session_id,
                        stats["prefetched_ids"], sess._last_prefetch_query or None,
                        sess._last_user_text if stats.get("has_real_user_turn") else None,
                        expected_gen=gen,
                    )
                elif stats.get("has_real_user_turn"):
                    _set_prefetch_state(data_dir, session_id, None, None, sess._last_user_text, expected_gen=gen)
            out_pm: Dict[str, Any] = {"ok": True, "messages": new_msgs, "stats": stats}
            if gen is not None:
                out_pm["prefetch_gen"] = gen
            return out_pm

        if cmd == "tool-call":
            # Восстанавливаем безопасный хвост последнего запроса пользователя для Layer-2 LLM-гварда
            hs = _load_hook_state(data_dir, session_id)
            exp_gen: Optional[int] = None
            if "prefetch_gen" in payload:
                try:
                    exp_gen = int(payload["prefetch_gen"]) if payload["prefetch_gen"] is not None else 0
                except (TypeError, ValueError):
                    exp_gen = 0
            _restore_user_text(sess, hs, expected_gen=exp_gen)
            name = str(payload.get("name") or args.tool_name or "")
            targs = payload.get("args") if "args" in payload else payload.get("arguments", {})
            if isinstance(targs, str):
                try:
                    targs = json.loads(targs)
                except ValueError as exc:
                    return {"ok": False, "error": f"Invalid JSON in tool args: {exc}"}
            if not isinstance(targs, dict):
                return {"ok": False, "error": "Tool args must be a JSON object"}
            if not sess.handles_tool(name):
                return {"ok": False, "error": f"Unknown tool: {name}"}
            raw = sess.handle_tool_call(name, targs)
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            if is_tool_policy_denial(parsed):
                # Структурированный отказ политики — корректный ответ инструмента (rc=0 для execFileSync в OpenCode)
                return {"ok": True, "blocked": bool(parsed.get("blocked")), "tool": name, "output": raw}
            if is_tool_error(parsed):
                return {"ok": False, "error": str(parsed["error"]), "tool": name, "output": raw}
            return {"ok": True, "tool": name, "output": raw}

        if cmd == "session-end":
            compacting = is_truthy_value(payload.get("compacting", False))
            # Для финального session-end атомарно читаем контекст и очищаем hook-state ДО длительной синхронизации,
            # чтобы не затереть более свежий prefetch, если сессию параллельно возобновили.
            if not args.read_only and not compacting:
                with _hook_state_lock(data_dir, session_id) as locked:
                    hs = _load_hook_state(data_dir, session_id) if locked else {}
                    _restore_user_text(sess, hs)
                    if locked:
                        hs["prefetch_gen"] = int(hs.get("prefetch_gen") or int(time.time() * 1000)) + 1
                        hs["last_prefetch_ids"] = []
                        hs["last_prefetch_query"] = ""
                        hs["last_user_text"] = ""
                        try:
                            _save_hook_state(data_dir, session_id, hs)
                        except OSError:
                            pass
            else:
                _restore_user_text(sess, _load_hook_state(data_dir, session_id))
            synced = (
                sess.context._sync_board_to_l4(
                    store=sess.store,
                    user_context=sess._last_user_text,
                    deadline=time.monotonic() + (40.0 if compacting else 50.0),
                )
                if not sess.read_only
                else 0
            )
            with sess.context._state_lock():
                sess.context._reload_if_changed()
                board_summary = sess.context._render_board() if sess.context.board else ""
                card_lines = sess.context.card_catalog(limit=20)
                pending_l4 = any(sess.context._needs_l4_sync(n) for n in sess.context.board.values())
            return {
                "ok": True,
                "synced_l5_to_l4": synced,
                "pending_l4": pending_l4,
                "board_summary": board_summary,
                "cards_summary": "\n".join(card_lines),
            }

        if cmd == "status":
            raw_hl = sess.store.recent_highlights(limit=5, max_chars=900)
            hl_keys = ("rec_id", "slot_id", "category", "title", "text", "trust", "strength")
            safe_hl = [{k: h.get(k, "confirmed" if k == "trust" else (1.0 if k == "strength" else "")) for k in hl_keys} for h in raw_hl]
            return {
                "ok": True,
                "data_dir": str(data_dir),
                "tick": sess.store.current_tick(),
                "stats": sess.store.stats(),
                "quarantine": sess.store.quarantine_stats(),
                "recall": sess.store.recall_stats(),
                "highlights": safe_hl,
            }

        return {"ok": False, "error": f"Unknown command: {cmd}"}
    finally:
        # Avoid redundant L5->L4 syncs on short-lived read/prefetch/status/turn-complete hook calls
        sess.close(sync_board=False)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="epoch-memory universal harness hooks CLI")
    ap.add_argument(
        "command",
        choices=[
            "session-start",
            "prefetch",
            "turn-complete",
            "prepare-messages",
            "tool-call",
            "session-end",
            "status",
        ],
    )
    add_common_session_args(ap, default_session_id="default")
    ap.add_argument("--context-length", type=int, default=200_000)
    ap.add_argument("--platform", default=os.environ.get("EPOCH_MEMORY_PLATFORM", "interactive"))
    ap.add_argument("--non-interactive", action="store_true", help="Do not advance event tick on turn-complete")
    ap.add_argument("--claude-code", action="store_true", help="Emit Claude Code hookSpecificOutput JSON envelope")
    ap.add_argument("--query", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--tool-name", default="")
    args = ap.parse_args(argv)

    payload = {} if args.command == "status" else _read_stdin_json()
    try:
        res = run_command(args, payload)
    except Exception as exc:  # noqa: BLE001 - hook CLI must always emit valid JSON
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(res, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    if args.claude_code:
        return 0 if "error" not in res else 1
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
