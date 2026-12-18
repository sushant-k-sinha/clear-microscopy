"""A conversation with Claude over the typed analysis tools, with human approval of every acquisition.

The loop is written out rather than delegated to a tool runner because measurements need a pause: when Claude asks to
measure an AFM tile, the session stops in ``awaiting_approval`` until the user approves or declines each call. The
message history is append-only (the full response content is kept every turn), which keeps prompt caching and
thinking blocks valid. Events are recorded for display and saved as transcripts that the app can replay offline.

Credentials: ``ANTHROPIC_API_KEY`` in the environment or in the repository's ``.env``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..data import PROJECT, RESULTS
from . import tools

MODEL = "claude-opus-5-5"
# US dollars per million tokens: input, output, cache read, cache write (five-minute cache). Input, output and
# cache-read prices are Anthropic's December 2026 list prices; cache writes are taken as 1.25x the input price, and
# Haiku's cache-read price as 0.1x its input price.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}  # models that accept server-side refusal fallbacks
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
RUNS = RESULTS / "agent_runs"
MAX_TOKENS = 16000

SYSTEM = """You are the analysis assistant for a correlative microscope: an AFM inside an SEM, with EDS and an \
experimental four-quadrant backscattered-electron detector (BSD). A microscopist asks you to find, explain and measure \
features on three samples: a two-phase Cu-Zn brass, a PS/LDPE polymer blend spin-cast on silicon, and a Nb3Sn \
superconducting wire. Your tools wrap validated analysis code and the recorded data; use them rather than general \
knowledge for anything about these samples.

Ground every number about the samples in a tool result from this conversation, and say plainly when something is not \
known or cannot be measured with the available channels, then say which measurement would answer it. Before combining \
channels in a claim, consider how well they are registered. Acquisition happens only through measure_afm_tile, which \
replays recorded AFM data and which the user approves call by call.

When measuring, follow the plan: measure what the planner ranks first, check its status after each batch, and stop \
when it says stop, or explain why you continue. Keep the user informed in a sentence between steps.

Finish with a short evidence report: the answer (regions with stage coordinates and measured values), which channels \
support each conclusion and how strongly, the uncertainty and caveats, and the recommended next measurements with \
time estimates."""

DECLINED = "The user declined this measurement. Ask or adjust the plan; do not repeat the same request."


class SessionError(RuntimeError):
    """A failure reported to the user in plain words."""


@dataclass
class Session:
    """One conversation. ``events`` is the display and replay log; ``messages`` is the exact API history."""

    model: str = MODEL
    effort: str = "high"
    auto_approve: bool = False
    max_turns: int = 40
    lab: tools.Lab = field(default_factory=tools.Lab)
    events: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    pending: dict | None = None
    status: str = "idle"  # idle, running, awaiting_approval, done or error
    usage: dict = field(
        default_factory=lambda: {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "requests": 0}
    )
    client: object = None

    def send(self, text: str) -> str:
        """Add a user message and run until Claude finishes, needs approval, or fails."""
        if self.status == "awaiting_approval":
            raise SessionError("Answer the pending approval first.")
        self.messages.append({"role": "user", "content": text})
        self.events.append({"type": "user", "text": text})
        return self._loop()

    def decide(self, decisions: dict) -> str:
        """Approve (True) or decline (False) each pending call by its id, then continue."""
        if self.status != "awaiting_approval" or not self.pending:
            raise SessionError("Nothing is waiting for approval.")
        results = dict(self.pending["results"])
        for call in self.pending["calls"]:
            if call["id"] in results:
                continue
            approved = bool(decisions.get(call["id"], False))
            self.events.append({"type": "approval", "tool": call["name"], "input": call["input"], "approved": approved})
            results[call["id"]] = self._run_tool(call) if approved else _error(call["id"], DECLINED)
        self._add_results([results[call["id"]] for call in self.pending["calls"]])
        self.pending = None
        return self._loop()

    def save(self, name: str | None = None) -> Path:
        """Write the transcript to ``results/agent_runs/`` for replay."""
        RUNS.mkdir(parents=True, exist_ok=True)
        path = RUNS / f"{name or time.strftime('%Y%m%d-%H%M%S')}.json"
        record = {
            "model": self.model,
            "effort": self.effort,
            "usage": self.usage,
            "cost_usd": round(self.cost_usd(), 4),
            "events": self.events,
            "instrument_minutes": self.lab.instrument_s / 60,
        }
        path.write_text(json.dumps(record, indent=1, default=str))
        return path

    def _client(self):
        if self.client is None:
            import anthropic
            from dotenv import load_dotenv

            load_dotenv(PROJECT / ".env")
            try:
                self.client = anthropic.Anthropic(max_retries=8)  # rate limits and overloads back off and retry
            except TypeError as exc:  # raised when no credential is configured
                raise SessionError("No Claude credentials: set ANTHROPIC_API_KEY in .env.") from exc
        return self.client

    def _call(self):
        import anthropic

        client = self._client()
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            return client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                tools=tools.tool_specs(),
                messages=self.messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                **(fallback if self.model in FALLBACK_MODELS else {}),
            )
        except anthropic.AuthenticationError as exc:
            raise SessionError("No valid Claude credentials: set ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.RateLimitError as exc:
            raise SessionError("The Claude API rate limit was reached; try again shortly.") from exc
        except anthropic.APIConnectionError as exc:
            raise SessionError("The Claude API could not be reached.") from exc
        except anthropic.APIStatusError as exc:
            raise SessionError(f"Claude API error {exc.status_code}: {exc.message}") from exc

    def _loop(self) -> str:
        self.status = "running"
        for _ in range(self.max_turns):
            try:
                response = self._call()
            except SessionError as exc:
                return self._fail(str(exc))
            self.messages.append({"role": "assistant", "content": response.content})
            self._count(response.usage)
            calls = self._record(response.content)
            if response.stop_reason == "refusal":
                return self._fail("Claude declined this request.")
            if response.stop_reason == "max_tokens":
                return self._fail("The answer reached the length limit; ask for a shorter answer.")
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use" or not calls:
                self.status = "done"
                return self.status
            results = {}
            for call in calls:
                needs_approval = tools.TOOLS[call["name"]]["approval"] if call["name"] in tools.TOOLS else False
                if needs_approval and not self.auto_approve:
                    continue
                if needs_approval:
                    self.events.append(
                        {
                            "type": "approval",
                            "tool": call["name"],
                            "input": call["input"],
                            "approved": True,
                            "auto": True,
                        }
                    )
                results[call["id"]] = self._run_tool(call)
            if len(results) < len(calls):
                self.pending = {"calls": calls, "results": results}
                self.status = "awaiting_approval"
                return self.status
            self._add_results([results[call["id"]] for call in calls])
        return self._fail(f"Stopped after {self.max_turns} turns.")

    def _record(self, content) -> list:
        calls = []
        for block in content:
            if block.type == "thinking" and getattr(block, "thinking", ""):
                self.events.append({"type": "thinking", "text": block.thinking})
            elif block.type == "text" and block.text.strip():
                self.events.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                call = {"id": block.id, "name": block.name, "input": dict(block.input)}
                calls.append(call)
                self.events.append({"type": "tool_call", "tool": block.name, "id": block.id, "input": call["input"]})
            elif block.type == "fallback":
                self.events.append({"type": "note", "text": "The request continued on a fallback model."})
        return calls

    def _count(self, usage) -> None:
        self.usage["requests"] += 1
        self.usage["input"] += usage.input_tokens or 0
        self.usage["output"] += usage.output_tokens or 0
        self.usage["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.usage["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0

    def cost_usd(self) -> float:
        """List-price cost of the conversation so far, from the token counts of every request."""
        prices = PRICES_PER_MTOK[self.model]
        tokens = (self.usage[key] for key in ("input", "output", "cache_read", "cache_write"))
        return sum(n * price for n, price in zip(tokens, prices, strict=True)) / 1e6

    def _run_tool(self, call: dict) -> dict:
        try:
            output = tools.call_tool(self.lab, call["name"], call["input"])
        except (KeyError, ValueError, TypeError) as exc:  # bad arguments go back to Claude as a readable error
            self.events.append({"type": "tool_error", "tool": call["name"], "id": call["id"], "error": str(exc)})
            return _error(call["id"], f"Error: {exc}")
        self.events.append({"type": "tool_result", "tool": call["name"], "id": call["id"], "output": output})
        return {"id": call["id"], "content": json.dumps(output, default=str)}

    def _add_results(self, results: list) -> None:
        blocks = []
        for result in results:
            block = {"type": "tool_result", "tool_use_id": result["id"], "content": result["content"]}
            if result.get("is_error"):
                block["is_error"] = True
            blocks.append(block)
        self.messages.append({"role": "user", "content": blocks})

    def _fail(self, message: str) -> str:
        self.events.append({"type": "error", "text": message})
        self.status = "error"
        return self.status


def _error(call_id: str, message: str) -> dict:
    return {"id": call_id, "is_error": True, "content": message}


def load_run(path) -> dict:
    """A saved transcript."""
    return json.loads(Path(path).read_text())


def list_runs() -> list[Path]:
    """Saved transcripts, newest first."""
    return sorted(RUNS.glob("*.json"), reverse=True) if RUNS.exists() else []
