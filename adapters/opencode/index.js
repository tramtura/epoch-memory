/**
 * OpenCode plugin for `epoch-memory` (HippoGraph L4 + Epoch-ReFold L3/L5).
 *
 * Bridges OpenCode's native plugin hooks directly into the zero-dependency Python core
 * (`epoch_memory.hooks_cli`):
 *   - `tool`: native `hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`, `commit_note`, `reload_card`
 *   - `experimental.chat.system.transform`: frozen Start-of-Session Push per sessionID (KV-cache-safe)
 *   - `experimental.chat.messages.transform`: Tier 1 dead-tool eviction to reloadable `C-NNN` cards
 *     (never touches active user turn or any user/assistant text) + high-threshold L4 prefetch
 *   - `experimental.session.compacting`: syncs L5 CONFIRMED/REFUTED notes to L4 + injects board/card ledger
 *   - `experimental.text.complete`: advances event tick (+1 on interactive sessions only) & grades feedback utility
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { tool } from "@opencode-ai/plugin";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const CARD_STUB_PREFIX = "[Evicted to card C-";
const LEGACY_CARD_STUB_PREFIX = "[Выгружено в карточку C-";
const PREFETCH_MARKERS = [
  "## HippoGraph L4 — Relevant Facts from Past Sessions",
  "## HippoGraph L4 — релевантные факты прошлых сессий",
];
const PREFETCH_END = "\n<!-- /epoch-memory-prefetch -->\n\n";
const LEGACY_PREFETCH_END = "</memory_data>\n\n";
const PARENT_SCOPED_TOOLS = new Set(["hippo_remember", "hippo_supersede"]);
const MAX_CACHE_ENTRIES = 200;
const MAX_IPC_BYTES = 16 * 1024 * 1024;
// hooks_cli double-JSON-encodes tool output with ensure_ascii=True (up to 7 bytes/char worst case)
const MAX_CARD_CHARS = Math.floor(MAX_IPC_BYTES / 8) - 4096;

const BACKGROUND_SID_RE = /^(?:subagent|cron)(?:[:_-]|$)/i;

function isCardStub(text) {
  return typeof text === "string" && (text.startsWith(CARD_STUB_PREFIX) || text.startsWith(LEGACY_CARD_STUB_PREFIX));
}

function boundedSet(map, key, value) {
  if (map.size >= MAX_CACHE_ENTRIES && !map.has(key)) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
  map.set(key, value);
}

function expandHome(p) {
  const s = String(p || "");
  if (s === "~") return os.homedir();
  if (s.startsWith("~/") || s.startsWith("~\\")) return path.join(os.homedir(), s.slice(2));
  return s;
}

function probePython(bin, preArgs = []) {
  try {
    execFileSync(bin, [...preArgs, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"], {
      windowsHide: true,
      timeout: 5000,
      stdio: "ignore",
    });
    return true;
  } catch {
    return false;
  }
}

function resolvePythonCmd(options = {}) {
  const explicit = String(options.pythonBin || process.env.EPOCH_MEMORY_PYTHON || "").trim();
  if (explicit) {
    if (probePython(explicit)) return { bin: explicit, args: [] };
    throw new Error(
      `epoch-memory: configured Python "${explicit}" (pythonBin / EPOCH_MEMORY_PYTHON) is unavailable or older than Python 3.10.`,
    );
  }
  const isWin = process.platform === "win32";
  const venvPython = isWin
    ? path.join(REPO_ROOT, ".venv", "Scripts", "python.exe")
    : path.join(REPO_ROOT, ".venv", "bin", "python");
  const candidates = [];
  if (fs.existsSync(venvPython)) candidates.push({ bin: venvPython, args: [] });
  if (isWin) {
    candidates.push({ bin: "python", args: [] }, { bin: "py", args: ["-3"] }, { bin: "python3", args: [] });
  } else {
    candidates.push({ bin: "python3", args: [] }, { bin: "python", args: [] });
  }
  for (const cand of candidates) {
    if (probePython(cand.bin, cand.args)) return cand;
  }
  throw new Error(
    "epoch-memory: Python 3.10+ not found. Create a .venv in the epoch-memory repo or set EPOCH_MEMORY_PYTHON / options.pythonBin.",
  );
}

function resolveOptions(options = {}) {
  const py = resolvePythonCmd(options);
  return {
    pythonBin: py.bin,
    pythonArgs: py.args,
    dataDir: path.resolve(expandHome(
      options.dataDir ||
        process.env.EPOCH_MEMORY_HOME ||
        path.join(os.homedir(), ".epoch-memory", "opencode"),
    )),
    embedUrl: String(options.embedUrl || process.env.EPOCH_MEMORY_EMBED_URL || ""),
    embedModel: String(options.embedModel || process.env.EPOCH_MEMORY_EMBED_MODEL || ""),
    embedApiKey: String(options.embedApiKey || process.env.EPOCH_MEMORY_EMBED_API_KEY || ""),
    guardUrl: String(options.guardUrl || process.env.EPOCH_MEMORY_GUARD_URL || ""),
    guardModel: String(options.guardModel || process.env.EPOCH_MEMORY_GUARD_MODEL || ""),
    guardApiKey: String(options.guardApiKey || process.env.EPOCH_MEMORY_GUARD_API_KEY || ""),
    defaultTrust: String(options.defaultTrust || process.env.EPOCH_MEMORY_DEFAULT_TRUST || "").trim().toLowerCase(),
    recallLog: Boolean(options.recallLog ?? process.env.EPOCH_MEMORY_RECALL_LOG === "1"),
    readOnly: Boolean(options.readOnly ?? process.env.EPOCH_MEMORY_READ_ONLY === "1"),
    pruneMinChars: Number(options.pruneMinChars ?? 1200),
    protectedUserTurns: Number(options.protectedUserTurns ?? 2),
    minReclaimTokens: Number(options.minReclaimTokens ?? 20000),
  };
}

function callHook(cfg, command, sessionId, payload = {}) {
  const args = [
    ...(cfg.pythonArgs || []),
    "-m",
    "epoch_memory.hooks_cli",
    command,
    `--data-dir=${cfg.dataDir}`,
    `--session-id=${String(sessionId || "default")}`,
  ];
  if (cfg.embedModel) {
    args.push(`--embed-model=${cfg.embedModel}`);
  }
  if (cfg.guardModel) {
    args.push(`--guard-model=${cfg.guardModel}`);
  }
  if (cfg.defaultTrust) {
    args.push(`--default-trust=${cfg.defaultTrust}`);
  }
  const env = {
    ...process.env,
    EPOCH_MEMORY_READ_ONLY: cfg.readOnly ? "1" : "0",
    EPOCH_MEMORY_RECALL_LOG: cfg.recallLog ? "1" : "0",
    EPOCH_MEMORY_EMBED_URL: cfg.embedUrl,
    EPOCH_MEMORY_GUARD_URL: cfg.guardUrl,
    ...(cfg.embedApiKey ? { EPOCH_MEMORY_EMBED_API_KEY: cfg.embedApiKey } : {}),
    ...(cfg.guardApiKey ? { EPOCH_MEMORY_GUARD_API_KEY: cfg.guardApiKey } : {}),
    PYTHONPATH: process.env.PYTHONPATH
      ? `${REPO_ROOT}${path.delimiter}${process.env.PYTHONPATH}`
      : REPO_ROOT,
  };
  try {
    const stdout = execFileSync(cfg.pythonBin, args, {
      cwd: REPO_ROOT,
      input: JSON.stringify(payload),
      encoding: "utf-8",
      windowsHide: true,
      timeout: command === "session-end" ? 60000 : 15000,
      maxBuffer: MAX_IPC_BYTES,
      env,
    });
    return JSON.parse(stdout.trim() || "{}");
  } catch (err) {
    const rawOut = typeof err?.stdout === "string" ? err.stdout.trim() : "";
    if (rawOut) {
      try {
        return JSON.parse(rawOut);
      } catch {
        // fall through
      }
    }
    throw err;
  }
}

function safeCall(cfg, command, sessionId, payload = {}) {
  try {
    return callHook(cfg, command, sessionId, payload);
  } catch {
    return null;
  }
}

export const EpochMemoryPlugin = async (_input, rawOptions = {}) => {
  const cfg = resolveOptions(rawOptions);
  if (!cfg.readOnly) {
    fs.mkdirSync(cfg.dataDir, { recursive: true, mode: 0o700 });
  }

  // Frozen Start-of-Session Push per sessionID (keeps KV-cache prefix byte-stable!)
  const frozenSystemBySession = new Map();
  // Prefetch cache per (sessionID, userMessageID) so tool rounds within one turn stay byte-stable
  const prefetchCache = new Map();
  // Track latest user turn key & final assistant text per session so turn-complete runs once per turn on final text
  const lastUserTurnBySession = new Map();
  const pendingTurnReply = new Map();
  const inFlightTurnComplete = new Map();
  const tickedTurnKeys = new Map();
  // Сессии с отложенной L5->L4 синхронизацией (commit_note с persist=false)
  const dirtyBoardSessions = new Set();
  // Единый кэш метаданных сессий { isSub, parentId } — только после подтверждённого ответа SDK
  const sessionMetaBySid = new Map();

  const resolveSessionMeta = async (sid, input) => {
    if (input?.parentID) {
      const meta = { known: true, isSub: true, parentId: String(input.parentID) };
      boundedSet(sessionMetaBySid, sid, meta);
      return meta;
    }
    if (sessionMetaBySid.has(sid)) return sessionMetaBySid.get(sid);
    const api = _input?.client?.session;
    if (typeof api?.get !== "function") {
      return { known: false, isSub: true, parentId: "" };
    }
    try {
      const info = await api.get({ path: { id: sid } });
      const session = info?.data ?? info;
      if (!info || info?.error || !session?.id || String(session.id) !== sid) {
        return { known: false, isSub: true, parentId: "" };
      }
      const parentId = session.parentID ? String(session.parentID) : "";
      const isSub = Boolean(parentId) || BACKGROUND_SID_RE.test(sid);
      const meta = { known: true, isSub, parentId };
      boundedSet(sessionMetaBySid, sid, meta);
      return meta;
    } catch {
      // Не кэшируем сбой API и не считаем неизвестную сессию интерактивной
      return { known: false, isSub: true, parentId: "" };
    }
  };

  const resolveSessionType = async (sid, input) => {
    if (BACKGROUND_SID_RE.test(sid)) return "subagent";
    const meta = await resolveSessionMeta(sid, input);
    if (!meta.known) return "unknown";
    return meta.isSub ? "subagent" : "interactive";
  };

  const resolveRootSessionId = async (rawSid, ctx) => {
    let cur = String(rawSid || "default");
    let meta = await resolveSessionMeta(cur, ctx);
    for (let depth = 0; depth < 5 && meta.known && meta.parentId; depth++) {
      if (meta.parentId === cur) return { ok: false, sid: "" };
      cur = meta.parentId;
      meta = await resolveSessionMeta(cur, null);
    }
    if (!meta.known || meta.isSub || meta.parentId) {
      return { ok: false, sid: "" };
    }
    return { ok: true, sid: cur };
  };

  const flushTurnComplete = async (sid, turnKey, text, sessionType, { forceClose = false } = {}) => {
    if (!turnKey || !text || tickedTurnKeys.has(turnKey)) return;
    let effType = sessionType;
    if (effType === "unknown") {
      effType = await resolveSessionType(sid, null);
      if (pendingTurnReply.get(sid)?.turnKey === turnKey) {
        pendingTurnReply.get(sid).sessionType = effType;
      }
      if (effType === "unknown" && !forceClose) {
        // Временный сбой SDK: не закрываем ход преждевременно — дождёмся следующего session.idle или смены хода
        return;
      }
    }
    // Повторная проверка после await: параллельный flushTurnComplete мог уже закрыть этот turnKey
    if (tickedTurnKeys.has(turnKey)) return;
    const isSubagent = effType !== "interactive";
    const pfEntry = prefetchCache.get(turnKey);
    const res = safeCall(cfg, "turn-complete", sid, {
      assistant_text: text,
      platform: isSubagent ? "subagent" : "opencode",
      interactive: !isSubagent,
      prefetch_gen: pfEntry?.gen ?? -1,
    });
    // При подтверждённом отказе (ok===false / advanced===false) на том же ходе сохраняем state для повторного session.idle;
    // при res===null (транспортная ошибка/таймаут) или смене хода закрываем ход, чтобы не удвоить тик и не спутать prefetch-ID.
    if (!forceClose && !cfg.readOnly && !isSubagent && res && !res.duplicate_turn && (res.ok === false || res.advanced === false)) {
      return;
    }
    boundedSet(tickedTurnKeys, turnKey, true);
    if (pendingTurnReply.get(sid)?.turnKey === turnKey) {
      pendingTurnReply.delete(sid);
    }
  };

  const executeTool = (name) => async (args, ctx) => {
    const rawSid = String(ctx?.sessionID || "default");
    // L4-записи идут строго от подтверждённого корневого sid (fail-closed при неизвестном родителе),
    // а L3/L5 и session_only-чтение — под собственным rawSid сессии.
    let sid = rawSid;
    if (PARENT_SCOPED_TOOLS.has(name)) {
      const resolved = await resolveRootSessionId(rawSid, ctx);
      if (!resolved.ok) {
        return JSON.stringify({
          ok: false,
          error: "Cannot verify root session for memory write; retry when session metadata is available.",
        });
      }
      sid = resolved.sid;
    }
    const callArgs = name === "commit_note" && args?.persist === undefined ? { ...args, persist: true } : args;
    const turnKey = lastUserTurnBySession.get(sid);
    const toolPayload = { name, args: callArgs };
    if (turnKey) {
      const pfEntry = prefetchCache.get(turnKey);
      toolPayload.prefetch_gen = pfEntry?.gen ?? 0;
    }
    const res = callHook(cfg, "tool-call", sid, toolPayload);
    if (name === "commit_note" && !cfg.readOnly && res?.ok) {
      let parsed = null;
      try {
        parsed = JSON.parse(String(res.output || ""));
      } catch {
        parsed = null;
      }
      if (parsed?.ok && (callArgs?.persist === false || parsed.pending_l4)) {
        dirtyBoardSessions.add(sid);
      }
    }
    return String(res.output || JSON.stringify(res));
  };

  const z = tool.schema;

  const tools = {
    hippo_search: tool({
      description:
        "Associative search over long-term episodic memory (BM25 + entity graph PPR + optional vectors). Returns only active current facts above relevance threshold by default; set include_inactive=true to inspect history or session_only=true to restrict recall to the current session. Short matches return full text; long matches return a compact skeleton (truncated=true) — call hippo_read(rec_ids) to fetch full text.",
      args: {
        query: z.string().describe("Search query"),
        limit: z.number().int().min(1).max(25).optional().describe("Max results (default 6)"),
        include_inactive: z.boolean().optional().describe("Include superseded/refuted/decayed records"),
        session_only: z.boolean().optional().describe("Restrict results strictly to the current session"),
      },
      execute: executeTool("hippo_search"),
    }),

    hippo_read: tool({
      description:
        "Batch-read full verbatim text and evidence for 1..10 memory records by rec_id (use after hippo_search returns truncated=true skeletons). Reading active confirmed records reinforces them.",
      args: {
        rec_ids: z.array(z.string()).min(1).max(10).describe("1..10 rec_ids returned by hippo_search"),
      },
      execute: executeTool("hippo_read"),
    }),

    reload_card: tool({
      description: "Restore the verbatim raw tool output from an evicted card (e.g. C-001).",
      args: {
        card_id: z.string().describe("Card ID such as C-001"),
      },
      execute: executeTool("reload_card"),
    }),
  };

  if (!cfg.readOnly) {
    tools.hippo_remember = tool({
      description:
        "Persist a durable decision, project status, agreement, hypothesis, or fact for future sessions. Provide a meaningful `slot_id` (e.g., 'project.gateway.port'): writing again to the same slot automatically marks the previous version as superseded (if the slot holds a confirmed fact and the new write is provisional, returns requires_confirmation — stop automatic replacement and ask the trusted host/user to approve). Include `evidence` pointers. Unused facts decay by turns.",
      args: {
        content: z.string().describe("Concise factual statement or decision"),
        slot_id: z.string().optional().describe("Stable slot key (e.g. project.gateway.port)"),
        title: z.string().optional().describe("Short title"),
        category: z.string().optional().describe("general | decision | confirmed | user_pref | architecture | project"),
        status: z.enum(["active", "refuted"]).optional(),
        location: z.string().optional().describe("File, service, or project"),
        evidence: z.array(z.string()).optional().describe("Grounding pointers (paths, commands, session IDs)"),
        pinned: z.boolean().optional().describe("Never decay (default false)"),
      },
      execute: executeTool("hippo_remember"),
    });

    tools.hippo_supersede = tool({
      description:
        "Explicitly retire an outdated (superseded) or disproved (refuted) fact by rec_id or slot_id. In strict default_trust=provisional deployments, retiring a confirmed fact returns requires_confirmation for host/admin approval.",
      args: {
        target_id: z.string().describe("rec_id or slot_id to retire"),
        status: z.enum(["superseded", "refuted"]).optional(),
        reason: z.string().optional().describe("Reason for retiring the fact"),
        replacement_content: z.string().optional().describe("Optional replacement text in the same slot"),
      },
      execute: executeTool("hippo_supersede"),
    });

    tools.commit_note = tool({
      description:
        "Session working fact board (CONFIRMED/HYPOTHESIS/REFUTED). Confirmed and refuted notes sync automatically into HippoGraph L4 on compaction or session end; downgrading to HYPOTHESIS with persist=true retires the prior L4 board record.",
      args: {
        slot_id: z.string().describe("Stable slot key"),
        title: z.string().describe("Short title"),
        summary: z.string().optional().describe("Concise finding"),
        status: z.enum(["CONFIRMED", "HYPOTHESIS", "REFUTED"]).describe("CONFIRMED | HYPOTHESIS | REFUTED"),
        evidence_cards: z.array(z.string()).optional().describe("Evicted card IDs (e.g. ['C-001'])"),
        location: z.string().optional(),
        persist: z.boolean().optional().describe("Immediately sync note state with HippoGraph L4 (default true in OpenCode)"),
      },
      execute: executeTool("commit_note"),
    });
  }

  return {
    tool: tools,

    "experimental.chat.system.transform": async (input, output) => {
      const sid = String(input?.sessionID || "default");
      let block = frozenSystemBySession.get(sid);
      if (block === undefined) {
        const res = safeCall(cfg, "session-start", sid, {});
        block = res?.system_prompt_addition ? String(res.system_prompt_addition) : "";
        if (res?.ok) boundedSet(frozenSystemBySession, sid, block);
      }
      if (block && Array.isArray(output?.system)) {
        output.system.push(block);
      }
    },

    "experimental.chat.messages.transform": async (_input, output) => {
      const msgs = output?.messages;
      if (!Array.isArray(msgs) || msgs.length === 0) return;

      const userIdxs = [];
      let sid = "default";
      for (let i = 0; i < msgs.length; i++) {
        const info = msgs[i]?.info;
        if (info?.sessionID) sid = String(info.sessionID);
        if (info?.role === "user") userIdxs.push(i);
      }
      if (userIdxs.length === 0) return;

      // 1. Transient L4 prefetch: strip stale prefetch blocks from all user turns, then inject only into the latest
      for (const ui of userIdxs) {
        const parts = msgs[ui]?.parts;
        if (!Array.isArray(parts)) continue;
        for (const p of parts) {
          if (p?.type === "text" && typeof p.text === "string" && PREFETCH_MARKERS.some((m) => p.text.startsWith(m))) {
            for (const marker of [PREFETCH_END, LEGACY_PREFETCH_END]) {
              const endIdx = p.text.indexOf(marker);
              if (endIdx !== -1) {
                p.text = p.text.slice(endIdx + marker.length);
                break;
              }
            }
          }
        }
      }
      const lastUserIdx = userIdxs[userIdxs.length - 1];
      const lastUser = msgs[lastUserIdx];
      const lastMsgId = String(lastUser?.info?.id || `u_${lastUserIdx}`);
      const cacheKey = `${sid}:${lastMsgId}`;
      const prevTurnKey = lastUserTurnBySession.get(sid);
      if (prevTurnKey && prevTurnKey !== cacheKey) {
        let inflight;
        while ((inflight = inFlightTurnComplete.get(sid)) && inflight.turnKey === prevTurnKey) {
          inflight.forceClose = true;
          await inflight.done;
        }
        const prevPending = pendingTurnReply.get(sid);
        if (prevPending && prevPending.turnKey === prevTurnKey) {
          await flushTurnComplete(sid, prevPending.turnKey, prevPending.text, prevPending.sessionType, { forceClose: true });
        }
      }
      boundedSet(lastUserTurnBySession, sid, cacheKey);
      const textParts = Array.isArray(lastUser?.parts)
        ? lastUser.parts.filter((p) => p?.type === "text" && !p.ignored && typeof p.text === "string")
        : [];
      const textPart = textParts[0] || null;
      if (!textPart && !prefetchCache.has(cacheKey)) {
        // Новый ход без текстового блока (только вложение): очищаем устаревший last_user_text для Layer 2
        const cleared = safeCall(cfg, "prefetch", sid, { query: "" });
        if (cleared?.ok === true) {
          boundedSet(prefetchCache, cacheKey, { text: "", gen: cleared.prefetch_gen ?? null });
        }
      } else if (textPart) {
        const query = textParts.map((p) => p.text).join("\n");
        let pfEntry = prefetchCache.get(cacheKey);
        if (pfEntry === undefined) {
          const res = safeCall(cfg, "prefetch", sid, { query });
          pfEntry = { text: res?.text ? String(res.text) : "", gen: res?.prefetch_gen ?? null };
          if (res?.ok === true) {
            boundedSet(prefetchCache, cacheKey, pfEntry);
          }
        }
        if (pfEntry.text) {
          textPart.text = `${pfEntry.text}${PREFETCH_END}${textPart.text}`;
        }
      }

      // 2. Tier 1 dead-tool eviction strictly BEFORE protected user turns
      if (cfg.readOnly || userIdxs.length <= cfg.protectedUserTurns) return;
      const boundary = userIdxs[userIdxs.length - cfg.protectedUserTurns];
      const candidates = [];
      let reclaimChars = 0;
      for (let i = 0; i < boundary; i++) {
        const parts = msgs[i]?.parts;
        if (!Array.isArray(parts)) continue;
        for (const p of parts) {
          if (p?.type === "tool" && p.state?.status === "completed" && typeof p.state.output === "string") {
            const out = p.state.output;
            if (out.length >= cfg.pruneMinChars && out.length <= MAX_CARD_CHARS && !isCardStub(out)) {
              candidates.push({ part: p, output: out, toolName: String(p.tool || "tool") });
              reclaimChars += Math.max(0, out.length - 180);
            }
          }
        }
      }
      if (Math.floor(reclaimChars / 3) < cfg.minReclaimTokens) return;

      // Collect existing C-NNN references across the live conversation so >200 card eviction preserves them
      const referencedIds = new Set();
      for (const m of msgs) {
        if (!Array.isArray(m?.parts)) continue;
        for (const p of m.parts) {
          const txt = typeof p?.state?.output === "string" ? p.state.output : typeof p?.text === "string" ? p.text : "";
          if (txt && /c-/i.test(txt)) {
            for (const match of txt.matchAll(/\bC-\d+\b/gi)) referencedIds.add(match[0].toUpperCase());
          }
          const inp = p?.state?.input;
          if (inp && typeof inp === "object") {
            if (typeof inp.card_id === "string" && /^C-\d+$/i.test(inp.card_id.trim())) {
              referencedIds.add(inp.card_id.trim().toUpperCase());
            }
            if (Array.isArray(inp.evidence_cards)) {
              for (const c of inp.evidence_cards) {
                if (typeof c === "string" && /^C-\d+$/i.test(c.trim())) {
                  referencedIds.add(c.trim().toUpperCase());
                }
              }
            }
          }
        }
      }

      const synthetic = [];
      candidates.forEach((c, idx) => {
        synthetic.push({
          role: "assistant",
          content: "",
          tool_calls: [{ id: `oc_${idx}`, type: "function", function: { name: c.toolName, arguments: "{}" } }],
        });
        synthetic.push({ role: "tool", tool_call_id: `oc_${idx}`, name: c.toolName, content: c.output });
      });
      if (referencedIds.size > 0) {
        // Передаём как assistant-текст (а не role="tool"), чтобы _referenced_card_ids увидел ссылки,
        // но _prune_plan никогда не выгрузил служебную строку в фиктивную L3-карточку.
        synthetic.push({
          role: "assistant",
          content: `reload_card(${Array.from(referencedIds).join(",")})`,
        });
      }
      synthetic.push({ role: "user", content: "__active_turn_guard__" });
      const prepared = safeCall(cfg, "prepare-messages", sid, {
        messages: synthetic,
        current_tokens: Math.max(70000, Math.floor(reclaimChars / 3) + 10000),
        inject_prefetch: false,
        card_min_chars: cfg.pruneMinChars,
        proactive_prune_min_reclaim_tokens: cfg.minReclaimTokens,
      });
      if (prepared?.ok && Array.isArray(prepared.messages)) {
        for (const m of prepared.messages) {
          const idx = /^oc_(\d+)$/.exec(String(m?.tool_call_id || ""))?.[1];
          if (m?.role === "tool" && idx !== undefined && isCardStub(m.content)) {
            const target = candidates[Number(idx)];
            if (target) target.part.state.output = m.content;
          }
        }
      }
    },

    event: async ({ event }) => {
      if (event?.type === "session.idle") {
        const sid = String(event?.properties?.sessionID || "");
        if (sid) {
          const inflight = inFlightTurnComplete.get(sid);
          if (inflight) {
            inflight.idleSeen = true;
            await inflight.done;
          }
          const pending = pendingTurnReply.get(sid);
          if (pending) {
            await flushTurnComplete(sid, pending.turnKey, pending.text, pending.sessionType);
          }
          if (!cfg.readOnly && dirtyBoardSessions.has(sid)) {
            const synced = safeCall(cfg, "session-end", sid, { compacting: true });
            if (synced?.ok && synced.pending_l4 === false) dirtyBoardSessions.delete(sid);
          }
        }
      } else if (event?.type === "session.deleted") {
        // В OpenCode SDK payload session.deleted несёт properties.info.id (fallback на sessionID/id)
        const sid = String(event?.properties?.info?.id || event?.properties?.sessionID || event?.properties?.id || "");
        if (sid) {
          const inflight = inFlightTurnComplete.get(sid);
          if (inflight) {
            inflight.forceClose = true;
            await inflight.done;
          }
          const pending = pendingTurnReply.get(sid);
          if (pending) {
            await flushTurnComplete(sid, pending.turnKey, pending.text, pending.sessionType, { forceClose: true });
          }
          if (!cfg.readOnly) {
            const synced = safeCall(cfg, "session-end", sid, { compacting: false });
            if (synced?.ok && synced.pending_l4 === false) dirtyBoardSessions.delete(sid);
          }
        }
      }
    },

    "experimental.session.compacting": async (input, output) => {
      const sid = String(input?.sessionID || "default");
      const inflight = inFlightTurnComplete.get(sid);
      if (inflight) {
        await inflight.done;
      }
      const res = safeCall(cfg, "session-end", sid, { compacting: true });
      if (res?.ok) {
        if (res.pending_l4 === false) dirtyBoardSessions.delete(sid);
        else dirtyBoardSessions.add(sid);
      }
      if (res?.ok && Array.isArray(output?.context)) {
        if (res.board_summary) {
          output.context.push(`## L5 Fact Board\n${res.board_summary}`);
        }
        if (res.cards_summary) {
          output.context.push(`## Evicted Tool Cards (verbatim via reload_card)\n${res.cards_summary}`);
        }
      }
    },

    "experimental.text.complete": async (input, output) => {
      const sid = String(input?.sessionID || "default");
      const text = String(output?.text || "");
      if (!text.trim()) return;
      const hadUserTurn = lastUserTurnBySession.has(sid);
      const turnKey = lastUserTurnBySession.get(sid) || `${sid}:${String(input?.messageID || "turn")}`;
      if (tickedTurnKeys.has(turnKey)) return;
      const prevInFlight = inFlightTurnComplete.get(sid);
      let resolveDone;
      const done = new Promise((r) => {
        resolveDone = r;
      });
      const entry = {
        turnKey,
        idleSeen: prevInFlight?.turnKey === turnKey ? prevInFlight.idleSeen : false,
        forceClose: prevInFlight?.turnKey === turnKey ? prevInFlight.forceClose : false,
        done,
      };
      boundedSet(inFlightTurnComplete, sid, entry);
      try {
        const sessionType = await resolveSessionType(sid, input);
        if (inFlightTurnComplete.get(sid) !== entry) return;
        if (tickedTurnKeys.has(turnKey)) return;
        if (hadUserTurn && lastUserTurnBySession.get(sid) !== turnKey && !entry.forceClose) return;
        // Record the latest text part for this turn; flush previous turn on turn switch/compacting or immediately if idle/standalone
        const prev = pendingTurnReply.get(sid);
        if (prev && prev.turnKey !== turnKey) {
          await flushTurnComplete(sid, prev.turnKey, prev.text, prev.sessionType, { forceClose: true });
        }
        boundedSet(pendingTurnReply, sid, { turnKey, text, sessionType });
        if (entry.forceClose || entry.idleSeen || (!hadUserTurn && !lastUserTurnBySession.has(sid))) {
          await flushTurnComplete(sid, turnKey, text, sessionType, { forceClose: entry.forceClose });
        }
      } finally {
        if (inFlightTurnComplete.get(sid) === entry) {
          inFlightTurnComplete.delete(sid);
        }
        resolveDone();
      }
    },
  };
};

export default EpochMemoryPlugin;
