/**
 * OpenCode plugin for `epoch-memory` (HippoGraph L4 + Epoch-ReFold L3/L5).
 *
 * Bridges OpenCode's native plugin hooks directly into the zero-dependency Python core
 * (`epoch_memory.hooks_cli`):
 *   - `tool`: native `hippo_search`, `hippo_remember`, `hippo_supersede`, `commit_note`, `reload_card`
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
const PREFETCH_MARKER = "## HippoGraph L4 — Relevant Facts from Past Sessions";
const MAX_CACHE_ENTRIES = 200;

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

function boundedAdd(set, key) {
  if (set.size >= MAX_CACHE_ENTRIES && !set.has(key)) {
    const oldest = set.values().next().value;
    if (oldest !== undefined) set.delete(oldest);
  }
  set.add(key);
}

function expandHome(p) {
  const s = String(p || "");
  if (s === "~") return os.homedir();
  if (s.startsWith("~/") || s.startsWith("~\\")) return path.join(os.homedir(), s.slice(2));
  return s;
}

function resolveOptions(options = {}) {
  return {
    pythonBin: String(options.pythonBin || process.env.EPOCH_MEMORY_PYTHON || "python3"),
    dataDir: expandHome(
      options.dataDir ||
        process.env.EPOCH_MEMORY_HOME ||
        path.join(os.homedir(), ".epoch-memory", "opencode"),
    ),
    embedUrl: String(options.embedUrl || process.env.EPOCH_MEMORY_EMBED_URL || ""),
    pruneMinChars: Number(options.pruneMinChars ?? 1200),
    protectedUserTurns: Number(options.protectedUserTurns ?? 2),
    minReclaimTokens: Number(options.minReclaimTokens ?? 20000),
  };
}

function callHook(cfg, command, sessionId, payload = {}) {
  const args = [
    "-m",
    "epoch_memory.hooks_cli",
    command,
    `--data-dir=${cfg.dataDir}`,
    `--session-id=${String(sessionId || "default")}`,
  ];
  if (cfg.embedUrl) {
    args.push(`--embed-url=${cfg.embedUrl}`);
  }
  const env = {
    ...process.env,
    PYTHONPATH: process.env.PYTHONPATH
      ? `${REPO_ROOT}${path.delimiter}${process.env.PYTHONPATH}`
      : REPO_ROOT,
  };
  const stdout = execFileSync(cfg.pythonBin, args, {
    input: JSON.stringify(payload),
    encoding: "utf-8",
    timeout: 15000,
    maxBuffer: 16 * 1024 * 1024,
    env,
  });
  return JSON.parse(stdout.trim() || "{}");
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
  fs.mkdirSync(cfg.dataDir, { recursive: true, mode: 0o700 });

  // Frozen Start-of-Session Push per sessionID (keeps KV-cache prefix byte-stable!)
  const frozenSystemBySession = new Map();
  // Prefetch cache per (sessionID, userMessageID) so tool rounds within one turn stay byte-stable
  const prefetchCache = new Map();
  // Track latest user turn key per session so experimental.text.complete advances at most 1 tick per user turn
  const lastUserTurnBySession = new Map();
  const tickedTurnKeys = new Set();

  const z = tool.schema;

  return {
    tool: {
      hippo_search: tool({
        description:
          "Associative search over long-term episodic memory (BM25 + Entity-PPR + optional vectors). Returns only active current facts by default.",
        args: {
          query: z.string().describe("Search query"),
          limit: z.number().int().min(1).max(25).optional().describe("Max results (default 6)"),
          include_inactive: z.boolean().optional().describe("Include superseded/refuted/decayed history"),
        },
        async execute(args, ctx) {
          const res = callHook(cfg, "tool-call", ctx.sessionID, { name: "hippo_search", args });
          return String(res.output || "{}");
        },
      }),

      hippo_remember: tool({
        description:
          "Store a durable decision, project status, agreement, or fact for future sessions. Reusing the same slot_id automatically supersedes the previous version.",
        args: {
          content: z.string().describe("Concise factual statement or decision"),
          slot_id: z.string().optional().describe("Stable slot key (e.g. project.gateway.port)"),
          title: z.string().optional().describe("Short title"),
          category: z.string().optional().describe("general | decision | confirmed | user_pref | architecture"),
          location: z.string().optional().describe("File, service, or project"),
          evidence: z.array(z.string()).optional().describe("Grounding pointers (paths, commands, session IDs)"),
          pinned: z.boolean().optional().describe("Never decay (default false)"),
        },
        async execute(args, ctx) {
          const res = callHook(cfg, "tool-call", ctx.sessionID, { name: "hippo_remember", args });
          return String(res.output || "{}");
        },
      }),

      hippo_supersede: tool({
        description: "Explicitly retire an outdated (superseded) or disproved (refuted) fact by rec_id or slot_id.",
        args: {
          target_id: z.string().describe("rec_id or slot_id"),
          status: z.enum(["superseded", "refuted"]).optional(),
          reason: z.string().optional(),
          replacement_content: z.string().optional(),
        },
        async execute(args, ctx) {
          const res = callHook(cfg, "tool-call", ctx.sessionID, { name: "hippo_supersede", args });
          return String(res.output || "{}");
        },
      }),

      commit_note: tool({
        description:
          "Session working fact board (CONFIRMED/HYPOTHESIS/REFUTED). Confirmed and refuted notes sync automatically into HippoGraph L4 on compaction.",
        args: {
          slot_id: z.string().describe("Stable slot key"),
          title: z.string().describe("Short title"),
          summary: z.string().describe("Concise finding"),
          status: z.enum(["CONFIRMED", "HYPOTHESIS", "REFUTED"]).default("CONFIRMED"),
          evidence_cards: z.array(z.string()).optional().describe("Evicted card IDs (e.g. ['C-001'])"),
          location: z.string().optional(),
        },
        async execute(args, ctx) {
          const payload = { ...args, status: args.status || "CONFIRMED" };
          const res = callHook(cfg, "tool-call", ctx.sessionID, { name: "commit_note", args: payload });
          return String(res.output || "{}");
        },
      }),

      reload_card: tool({
        description: "Restore the verbatim raw tool output from an evicted card (e.g. C-001).",
        args: {
          card_id: z.string().describe("Card ID such as C-001"),
        },
        async execute(args, ctx) {
          const res = callHook(cfg, "tool-call", ctx.sessionID, { name: "reload_card", args });
          return String(res.output || "{}");
        },
      }),
    },

    "experimental.chat.system.transform": async (input, output) => {
      const sid = String(input?.sessionID || "default");
      let block = frozenSystemBySession.get(sid);
      if (block === undefined) {
        const res = safeCall(cfg, "session-start", sid, {});
        block = res?.system_prompt_addition ? String(res.system_prompt_addition) : "";
        boundedSet(frozenSystemBySession, sid, block);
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

      // 1. High-threshold L4 prefetch cached per (sessionID, lastUserMsgID)
      const lastUserIdx = userIdxs[userIdxs.length - 1];
      const lastUser = msgs[lastUserIdx];
      const lastMsgId = String(lastUser?.info?.id || `u_${lastUserIdx}`);
      const cacheKey = `${sid}:${lastMsgId}`;
      boundedSet(lastUserTurnBySession, sid, cacheKey);
      const textPart = Array.isArray(lastUser?.parts)
        ? lastUser.parts.find((p) => p?.type === "text" && typeof p.text === "string")
        : null;
      if (textPart && !textPart.text.includes(PREFETCH_MARKER)) {
        let pfText = prefetchCache.get(cacheKey);
        if (pfText === undefined) {
          const res = safeCall(cfg, "prefetch", sid, { query: textPart.text });
          pfText = res?.text ? String(res.text) : "";
          boundedSet(prefetchCache, cacheKey, pfText);
        }
        if (pfText) {
          textPart.text = `${pfText}\n\n${textPart.text}`;
        }
      }

      // 2. Tier 1 dead-tool eviction strictly BEFORE protected user turns
      if (userIdxs.length <= cfg.protectedUserTurns) return;
      const boundary = userIdxs[userIdxs.length - cfg.protectedUserTurns];
      const candidates = [];
      let reclaimChars = 0;
      for (let i = 0; i < boundary; i++) {
        const parts = msgs[i]?.parts;
        if (!Array.isArray(parts)) continue;
        for (const p of parts) {
          if (p?.type === "tool" && p.state?.status === "completed" && typeof p.state.output === "string") {
            const out = p.state.output;
            if (out.length >= cfg.pruneMinChars && !isCardStub(out)) {
              candidates.push({ part: p, output: out, toolName: String(p.tool || "tool") });
              reclaimChars += Math.max(0, out.length - 180);
            }
          }
        }
      }
      if (Math.floor(reclaimChars / 3) < cfg.minReclaimTokens) return;

      const synthetic = [];
      candidates.forEach((c, idx) => {
        synthetic.push({
          role: "assistant",
          content: "",
          tool_calls: [{ id: `oc_${idx}`, type: "function", function: { name: c.toolName, arguments: "{}" } }],
        });
        synthetic.push({ role: "tool", tool_call_id: `oc_${idx}`, name: c.toolName, content: c.output });
      });
      synthetic.push({ role: "user", content: "__active_turn_guard__" });
      const prepared = safeCall(cfg, "prepare-messages", sid, {
        messages: synthetic,
        current_tokens: Math.max(70000, Math.floor(reclaimChars / 3) + 10000),
        inject_prefetch: false,
        card_min_chars: cfg.pruneMinChars,
        proactive_prune_min_reclaim_tokens: cfg.minReclaimTokens,
      });
      if (prepared?.ok && Array.isArray(prepared.messages)) {
        let toolCursor = 0;
        for (const m of prepared.messages) {
          if (m?.role === "tool" && toolCursor < candidates.length) {
            if (isCardStub(m.content)) {
              candidates[toolCursor].part.state.output = m.content;
            }
            toolCursor++;
          }
        }
      }
    },

    "experimental.session.compacting": async (input, output) => {
      const sid = String(input?.sessionID || "default");
      const res = safeCall(cfg, "session-end", sid, {});
      if (res?.ok && Array.isArray(output?.context)) {
        if (res.board_summary) {
          output.context.push(`## L5 Fact Board (synced to HippoGraph L4)\n${res.board_summary}`);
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
      // Do not advance ticks for subagent / background child sessions
      const isSubagent = Boolean(input?.parentID) || /subagent|cron/i.test(sid);
      const turnKey = lastUserTurnBySession.get(sid) || `${sid}:${String(input?.messageID || "turn")}`;
      const alreadyTicked = tickedTurnKeys.has(turnKey);
      if (alreadyTicked) return;
      boundedAdd(tickedTurnKeys, turnKey);
      safeCall(cfg, "turn-complete", sid, {
        assistant_text: text,
        platform: isSubagent ? "subagent" : "opencode",
        interactive: !isSubagent,
      });
    },
  };
};

export default EpochMemoryPlugin;
