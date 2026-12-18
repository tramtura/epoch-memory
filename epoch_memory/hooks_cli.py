"""Universal stateless CLI bridge for open-harness lifecycle hooks (OpenCode, Claude Code, Codex, Cline, shell).

Each subcommand reads optional JSON from stdin (or CLI flags), operates atomically on
``<data_dir>/hippograph.db`` and ``<data_dir>/epoch_refold/<session_id>.json``, and writes
clean JSON to stdout. Cross-invocation prefetch IDs are persisted per session in
``<data_dir>/hooks_state/<session_id>.json`` so ``turn-complete`` accurately grades
feedback utility even when invoked as a separate short-lived process!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

try:
    import fcntl as _fcntl
except ImportError:  # Windows
    _fcntl = None  # type: ignore[assignment]
try:
    import msvcrt as _msvcrt
except ImportError:  # POSIX
    _msvcrt = None  # type: ignore[assignment]

from .session import MemorySession

_SAFE_SID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val or "").strip().lower() not in {"", "0", "false", "no", "off", "n"}


def _hook_state_path(data_dir: Path, session_id: str, *, create_dir: bool = False) -> Path:
    sid = session_id or "default"
    safe = _SAFE_SID_RE.sub("_", sid)[:64]
    digest = hashlib.sha1(sid.encode("utf-8", "ignore")).hexdigest()[:10]
    p = data_dir / "hooks_state"
    if create_dir:
        p.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p / f"{safe}_{digest}.json"


@contextmanager
def _hook_state_lock(data_dir: Path, session_id: str) -> Iterator[None]:
    fp = _hook_state_path(data_dir, session_id, create_dir=True)
    fh = None
    try:
        fh = open(fp.with_suffix(".lock"), "a+b")
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
        elif _msvcrt is not None:
            fh.seek(0)
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_LOCK, 1)
    except OSError:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
            fh = None
    try:
        yield
    finally:
        if fh is not None:
            try:
                if _fcntl is not None:
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
                elif _msvcrt is not None:
                    fh.seek(0)
                    _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass


def _load_hook_state(data_dir: Path, session_id: str) -> Dict[str, Any]:
    fp = _hook_state_path(data_dir, session_id, create_dir=False)
    if fp.is_file():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_hook_state(data_dir: Path, session_id: str, state: Dict[str, Any]) -> None:
    fp = _hook_state_path(data_dir, session_id, create_dir=True)
    fd, tmp = tempfile.mkstemp(dir=fp.parent, prefix=fp.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False)
        os.replace(tmp, fp)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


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


def run_command(args: argparse.Namespace, payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = Path(args.data_dir).expanduser().resolve()
    session_id = str(payload.get("session_id") or args.session_id or "default")
    embed_url = str(args.embed_url or "")
    embed_model = str(getattr(args, "embed_model", "") or "")
    embed_api_key = str(getattr(args, "embed_api_key", "") or "")
    cmd = args.command
    is_read_only_cmd = cmd in {"status", "prefetch"}
    run_sweep = cmd == "session-start"

    try:
        ctx_len = int(payload.get("context_length") or args.context_length)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid context_length: {exc}"}

    extra_session_kw: Dict[str, Any] = {}
    if payload.get("card_min_chars") is not None:
        try:
            extra_session_kw["card_min_chars"] = int(payload["card_min_chars"])
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"Invalid card_min_chars: {exc}"}
    if payload.get("proactive_prune_min_reclaim_tokens") is not None:
        try:
            extra_session_kw["proactive_prune_min_reclaim_tokens"] = int(payload["proactive_prune_min_reclaim_tokens"])
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"Invalid proactive_prune_min_reclaim_tokens: {exc}"}

    sess = MemorySession(
        data_dir,
        session_id=session_id,
        context_length=ctx_len,
        embed_url=embed_url,
        embed_model=embed_model,
        embed_api_key=embed_api_key,
        read_only=bool(args.read_only or is_read_only_cmd),
        run_startup_sweep=run_sweep,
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
            text = sess.prefetch(query)
            if not args.read_only:
                with _hook_state_lock(data_dir, session_id):
                    st = _load_hook_state(data_dir, session_id)
                    st["last_prefetch_ids"] = list(sess._last_prefetch_ids)
                    st["last_prefetch_query"] = query
                    _save_hook_state(data_dir, session_id, st)
            if getattr(args, "claude_code", False):
                if not text:
                    return {}
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": text,
                    }
                }
            return {
                "ok": True,
                "text": text,
                "rec_ids": list(sess._last_prefetch_ids),
                "count": len(sess._last_prefetch_ids),
            }

        if cmd == "turn-complete":
            assistant_text = str(payload.get("assistant_text") or payload.get("text") or args.text or "")
            platform = str(payload.get("platform") or args.platform or "interactive").lower()
            raw_interactive = payload.get("interactive")
            if args.non_interactive:
                interactive = False
            elif raw_interactive is None:
                interactive = platform not in {"cron", "subagent", "mcp", "background", "batch", "flush"} and not session_id.startswith("cron")
            else:
                interactive = _parse_bool(raw_interactive)
            if not args.read_only:
                with _hook_state_lock(data_dir, session_id):
                    st = _load_hook_state(data_dir, session_id)
                    if assistant_text.strip():
                        sess._last_prefetch_ids = list(st.get("last_prefetch_ids") or [])
                        sess._last_prefetch_query = str(st.get("last_prefetch_query") or "")
                    else:
                        sess._last_prefetch_ids = []
                        sess._last_prefetch_query = ""
                    res = sess.on_turn_complete(assistant_text, interactive=bool(interactive))
                    st["last_prefetch_ids"] = []
                    st["last_prefetch_query"] = ""
                    _save_hook_state(data_dir, session_id, st)
            else:
                sess._last_prefetch_ids = []
                sess._last_prefetch_query = ""
                res = sess.on_turn_complete(assistant_text, interactive=bool(interactive))
            return {"ok": True, **res}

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
            inject_prefetch = _parse_bool(payload.get("inject_prefetch", False))
            memory_context = str(payload.get("memory_context") or "")
            new_msgs, stats = sess.prepare_messages(
                messages,
                current_tokens=parsed_tokens,
                inject_prefetch=inject_prefetch,
                memory_context=memory_context,
            )
            if inject_prefetch and not args.read_only:
                with _hook_state_lock(data_dir, session_id):
                    st = _load_hook_state(data_dir, session_id)
                    st["last_prefetch_ids"] = list(stats["prefetched_ids"])
                    st["last_prefetch_query"] = str(sess._last_prefetch_query or "")
                    _save_hook_state(data_dir, session_id, st)
            return {"ok": True, "messages": new_msgs, "stats": stats}

        if cmd == "tool-call":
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
            if isinstance(parsed, dict) and parsed.get("error") and not parsed.get("ok"):
                return {"ok": False, "error": str(parsed["error"]), "tool": name, "output": raw}
            return {"ok": True, "tool": name, "output": raw}

        if cmd == "session-end":
            synced = sess.context._sync_board_to_l4(store=sess.store) if not sess.read_only else 0
            if not args.read_only:
                with _hook_state_lock(data_dir, session_id):
                    st = _load_hook_state(data_dir, session_id)
                    if st.get("last_prefetch_ids") or st.get("last_prefetch_query"):
                        st["last_prefetch_ids"] = []
                        st["last_prefetch_query"] = ""
                        _save_hook_state(data_dir, session_id, st)
            board_lines = [
                f"- [{n.status}] {n.slot_id}: {n.title} — {n.summary}"
                for n in sess.context.board.values()
            ]
            cards = list(sess.context.cards.values())
            card_lines = [f"- [{c.card_id}] {c.summary_stub}" for c in cards[-20:]]
            return {
                "ok": True,
                "synced_l5_to_l4": synced,
                "board_summary": "\n".join(board_lines),
                "cards_summary": "\n".join(card_lines),
            }

        if cmd == "status":
            return {
                "ok": True,
                "data_dir": str(data_dir),
                "tick": sess.store.current_tick(),
                "stats": sess.store.stats(),
                "highlights": sess.store.recent_highlights(limit=5, max_chars=900),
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
    ap.add_argument("--data-dir", default=os.environ.get("EPOCH_MEMORY_HOME") or os.path.expanduser("~/.epoch-memory"))
    ap.add_argument("--session-id", default=os.environ.get("EPOCH_MEMORY_SESSION_ID") or "default")
    ap.add_argument("--embed-url", default=os.environ.get("EPOCH_MEMORY_EMBED_URL", ""))
    ap.add_argument("--embed-model", default=os.environ.get("EPOCH_MEMORY_EMBED_MODEL", ""))
    ap.add_argument("--embed-api-key", default=os.environ.get("EPOCH_MEMORY_EMBED_API_KEY", ""))
    ap.add_argument("--context-length", type=int, default=200_000)
    ap.add_argument("--platform", default=os.environ.get("EPOCH_MEMORY_PLATFORM", "interactive"))
    ap.add_argument("--non-interactive", action="store_true", help="Do not advance event tick on turn-complete")
    ap.add_argument("--claude-code", action="store_true", help="Emit Claude Code hookSpecificOutput JSON envelope")
    ap.add_argument("--query", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--tool-name", default="")
    ap.add_argument("--read-only", action="store_true", default=os.environ.get("EPOCH_MEMORY_READ_ONLY") == "1")
    args = ap.parse_args(argv)

    payload = {} if args.command == "status" else _read_stdin_json()
    try:
        res = run_command(args, payload)
    except Exception as exc:  # noqa: BLE001 - hook CLI must always emit valid JSON
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    if args.claude_code:
        return 0
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
