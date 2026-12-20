"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for ``epoch-memory``.

Works out of the box with ANY MCP-capable open harness (OpenCode, Claude Code, Codex, Cline,
Roo Code, Hermes) using only Python 3.10+ stdlib (no external ``mcp`` package needed).

Supports both newline-delimited JSON-RPC (MCP 2024-11-05 stdio) and optional
``Content-Length`` framed requests.

Environment variables:
  EPOCH_MEMORY_HOME          Directory storing ``hippograph.db`` and ``epoch_refold/`` (default: ``~/.epoch-memory``)
  EPOCH_MEMORY_SESSION_ID    Session id for L5 board & grounding (default: ``mcp-<pid>``)
  EPOCH_MEMORY_EMBED_URL     Optional OpenAI-compatible embedding endpoint (default: ``""``, offline BM25+PPR)
  EPOCH_MEMORY_GUARD_URL     Optional OpenAI-compatible LLM guard endpoint (default: ``""``)
  EPOCH_MEMORY_GUARD_MODEL   Optional model name for LLM guard
  EPOCH_MEMORY_GUARD_API_KEY Optional Bearer API key for LLM guard
  EPOCH_MEMORY_DEFAULT_TRUST Default trust policy: ``confirmed`` (default) or ``provisional``
  EPOCH_MEMORY_RECALL_LOG    Set ``1`` to enable ring-buffered ``recall_log`` in SQLite (default: ``0``)
  EPOCH_MEMORY_READ_ONLY     Set ``1`` to disable writes (default: ``0``)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from typing import Any, Dict, Optional

from . import __version__
from .session import MemorySession, is_tool_error

PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOLS = frozenset({"2024-11-05"})
SERVER_INFO = {"name": "epoch-memory", "version": __version__}
_MAX_CONTENT_LENGTH = 16 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024


class MemPagingMCPServer:
    """Pure-Python JSON-RPC 2.0 MCP server backed by ``MemorySession``."""

    def __init__(self, session: MemorySession, *, include_context_tools: bool = True) -> None:
        self.session = session
        self.include_context_tools = include_context_tools

    def _mcp_tools(self) -> list[Dict[str, Any]]:
        return [
            {
                "name": s["name"],
                "description": s.get("description", ""),
                "inputSchema": s.get("parameters", {"type": "object", "properties": {}}),
            }
            for s in self.session.tool_schemas(include_context_tools=self.include_context_tools)
        ]

    def _mcp_resources(self) -> list[Dict[str, Any]]:
        return [
            {
                "uri": "hippograph://highlights",
                "name": "Start-of-Session Push (recent strong decisions)",
                "description": "Compact summary of recent active facts/decisions from HippoGraph L4.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "hippograph://stats",
                "name": "HippoGraph L4 status & event clock",
                "description": "Record counts by status and current interactive event tick.",
                "mimeType": "application/json",
            },
        ]

    def handle_request(self, req: Any) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request dict; returns response dict or None for notifications."""
        if not isinstance(req, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
        method = str(req.get("method") or "")
        req_id = req.get("id")
        raw_params = req.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}
        is_notification = "id" not in req

        def _ok(result: Any) -> Optional[Dict[str, Any]]:
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        def _err(code: int, message: str) -> Optional[Dict[str, Any]]:
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        try:
            if method == "initialize":
                req_proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
                negotiated = req_proto if req_proto in SUPPORTED_PROTOCOLS else PROTOCOL_VERSION
                return _ok(
                    {
                        "protocolVersion": negotiated,
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": SERVER_INFO,
                        "instructions": self.session.system_prompt_addition(include_context_tools=self.include_context_tools),
                    }
                )
            if method in ("notifications/initialized", "initialized"):
                return None
            if method == "ping":
                return _ok({})
            if method == "tools/list":
                return _ok({"tools": self._mcp_tools()})
            if method == "tools/call":
                if is_notification:
                    return None
                name = str(params.get("name") or "")
                arguments = params.get("arguments")
                if arguments is None:
                    arguments = {}
                if not isinstance(arguments, dict):
                    return _ok({"content": [{"type": "text", "text": json.dumps({"error": "arguments must be a JSON object"})}], "isError": True})
                allowed_tools = {t["name"] for t in self._mcp_tools()}
                if name not in allowed_tools:
                    return _err(-32602, f"Unknown tool: {name}")
                call_args = (
                    {**arguments, "persist": True}
                    if name == "commit_note" and arguments.get("persist") is None
                    else arguments
                )
                raw = self.session.handle_tool_call(name, call_args)
                is_err = False
                try:
                    is_err = is_tool_error(json.loads(raw))
                except Exception:
                    pass
                return _ok({"content": [{"type": "text", "text": raw}], "isError": is_err})
            if method == "resources/list":
                return _ok({"resources": self._mcp_resources()})
            if method == "resources/read":
                uri = str(params.get("uri") or "")
                if uri == "hippograph://highlights":
                    text = self.session.system_prompt_addition(include_context_tools=self.include_context_tools)
                    return _ok({"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]})
                if uri == "hippograph://stats":
                    stats = {
                        "tick": self.session.store.current_tick(),
                        "records": self.session.store.stats(),
                        "quarantine": self.session.store.quarantine_stats(),
                        "recall": self.session.store.recall_stats(),
                        "session_id": self.session.session_id,
                    }
                    return _ok(
                        {
                            "contents": [
                                {
                                    "uri": uri,
                                    "mimeType": "application/json",
                                    "text": json.dumps(stats, ensure_ascii=False, indent=2),
                                }
                            ]
                        }
                    )
                return _err(-32602, f"Unknown resource URI: {uri}")
            return _err(-32601, f"Method not found: {method}")
        except Exception as exc:
            return _err(-32603, f"Internal error ({type(exc).__name__}): {exc}")

    def serve_stdio(self, stdin=None, stdout=None) -> int:
        inp = stdin or sys.stdin.buffer
        out = stdout or sys.stdout.buffer
        while True:
            line = inp.readline(_MAX_CONTENT_LENGTH + 1)
            if not line:
                break
            if len(line) > _MAX_CONTENT_LENGTH and not line.endswith(b"\n"):
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Message exceeds max length"}}
                out.write(json.dumps(resp, ensure_ascii=True).encode("utf-8") + b"\n")
                out.flush()
                break
            stripped = line.strip()
            if not stripped:
                continue
            framed = False
            if stripped.lower().startswith(b"content-length:"):
                framed = True
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                    if length < 0 or length > _MAX_CONTENT_LENGTH:
                        raise ValueError("Content-Length out of bounds")
                except ValueError as exc:
                    resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid Content-Length: {exc}"}}
                    encoded = json.dumps(resp, ensure_ascii=True).encode("utf-8")
                    out.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
                    out.flush()
                    break  # Невозможно надёжно ресинхронизировать поток после битого Content-Length
                # Consume headers until empty line (bounded so an oversized/unterminated header cannot OOM)
                hdr_bytes = 0
                hdr_overflow = False
                while True:
                    hdr = inp.readline(_MAX_HEADER_BYTES + 1)
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                    hdr_bytes += len(hdr)
                    if hdr_bytes > _MAX_HEADER_BYTES or not hdr.endswith(b"\n"):
                        hdr_overflow = True
                        break
                if hdr_overflow:
                    resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Headers exceed max length"}}
                    encoded = json.dumps(resp, ensure_ascii=True).encode("utf-8")
                    out.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
                    out.flush()
                    break
                body = inp.read(length)
                if len(body) < length:
                    break
            else:
                body = stripped
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            else:
                resp = self.handle_request(req)
            if resp is None:
                continue
            encoded = json.dumps(resp, ensure_ascii=True).encode("utf-8")
            if framed:
                out.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
            else:
                out.write(encoded + b"\n")
            out.flush()
        return 0


def main(argv: Optional[list[str]] = None) -> int:
    from .hooks_cli import add_common_session_args, common_session_kwargs

    ap = argparse.ArgumentParser(description="epoch-memory zero-dependency MCP stdio server")
    add_common_session_args(ap, default_session_id=f"mcp-{os.getpid()}")
    ap.add_argument("--no-context-tools", action="store_true", help="Expose only HippoGraph L4 tools (omit L5 board tools)")
    args = ap.parse_args(argv)

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: sys.exit(0))

    with MemorySession(
        args.data_dir,
        session_id=args.session_id,
        **common_session_kwargs(args),
        read_only=args.read_only,
    ) as session:
        srv = MemPagingMCPServer(session, include_context_tools=not args.no_context_tools)
        return srv.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
