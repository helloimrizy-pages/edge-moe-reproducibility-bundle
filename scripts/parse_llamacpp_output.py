#!/usr/bin/env python3
"""Parse the performance footer that `llama-cli` writes after a generation.

`llama.cpp`'s perf output, depending on the build, looks like one of:

    llama_perf_sampler_print: ... runs:    256
    llama_perf_context_print: ... prompt eval time =   123.45 ms /   42 tokens (
                                  2.94 ms per token,   340.45 tokens per second)
    llama_perf_context_print: ...   eval time =   456.78 ms /  256 runs   (
                                  1.78 ms per token,   560.34 tokens per second)
    llama_perf_context_print: ...  total time = 12345.67 ms

(Older builds print `llama_print_timings` instead of `llama_perf_*`. Both
shapes are handled.)

We extract only what the JSONL schema needs:
- prompt_tokens
- generated_tokens
- prompt_tok_s          (a.k.a. prefill speed)
- generation_tok_s      (a.k.a. decode speed)
- total_time_ms

If a field cannot be found, it is left as None — we report null rather
than fabricate.

This module is importable; `parse_llamacpp_text(text)` is the entry point.
The CLI wrapper at the bottom is for ad-hoc inspection of stderr files.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path


# Numbers like "  123.45 ms" or "12,345.67 ms" — comma is rare but defensive.
_NUM = r"([0-9][0-9,]*\.?[0-9]*)"


@dataclass
class LlamaCppPerf:
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    prompt_eval_ms: float | None = None
    generation_eval_ms: float | None = None
    total_time_ms: float | None = None
    prompt_tok_s: float | None = None
    generation_tok_s: float | None = None
    # Router-overhead instrumentation. Populated only by runs against the
    # patched binary with `LLAMA_ROUTER_OVERHEAD=1`.
    # Legacy unpatched runs leave these as None — the caller must treat
    # missing values as "feature not measured", not as zero.
    routing_ms: float | None = None
    expert_ffn_ms: float | None = None
    moe_total_ms: float | None = None
    routing_share: float | None = None  # routing_ms / (routing_ms + expert_ffn_ms)

    def to_dict(self) -> dict:
        return {
            "llamacpp_prompt_tokens": self.prompt_tokens,
            "llamacpp_generated_tokens": self.generated_tokens,
            "llamacpp_prompt_eval_ms": self.prompt_eval_ms,
            "llamacpp_generation_eval_ms": self.generation_eval_ms,
            "llamacpp_total_time_ms": self.total_time_ms,
            "llamacpp_prompt_tok_s": self.prompt_tok_s,
            "llamacpp_generation_tok_s": self.generation_tok_s,
            "routing_ms": self.routing_ms,
            "expert_ffn_ms": self.expert_ffn_ms,
            "moe_total_ms": self.moe_total_ms,
            "routing_share": self.routing_share,
        }


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _to_int(s: str) -> int:
    return int(_to_float(s))


# The "prompt eval" line. Group order: time_ms, n_tokens, ms_per_tok, tok_s.
_PROMPT_EVAL = re.compile(
    rf"prompt eval time\s*=\s*{_NUM}\s*ms\s*/\s*{_NUM}\s*tokens?"
    rf"\s*\(\s*{_NUM}\s*ms per token,\s*{_NUM}\s*tokens per second\s*\)",
    re.IGNORECASE,
)

# The decode/eval line. Some builds say "eval time", others "       eval time".
# We match an "eval time" not preceded by "prompt " — no lookbehind across
# arbitrary whitespace, so we match permissively and discard any line that
# was already eaten by _PROMPT_EVAL.
_EVAL = re.compile(
    rf"(?<!prompt\s)\beval time\s*=\s*{_NUM}\s*ms\s*/\s*{_NUM}\s*runs?"
    rf"\s*\(\s*{_NUM}\s*ms per token,\s*{_NUM}\s*tokens per second\s*\)",
    re.IGNORECASE,
)

# Bare token-count lines that some builds emit (e.g. for sampling).
_TOTAL_TIME = re.compile(rf"total time\s*=\s*{_NUM}\s*ms", re.IGNORECASE)

# Router-overhead instrumentation (patched binary only). Format:
#   router_overhead: routing time = 839.29 ms ( 33.7 % of MoE),
#                    expert ffn time = 1648.79 ms ( 66.3 % of MoE),
#                    MoE total = 2488.09 ms
_ROUTER_OVERHEAD = re.compile(
    rf"router_overhead:\s*routing time\s*=\s*{_NUM}\s*ms"
    rf"\s*\(\s*{_NUM}\s*%\s*of\s*MoE\s*\)\s*,"
    rf"\s*expert ffn time\s*=\s*{_NUM}\s*ms"
    rf"\s*\(\s*{_NUM}\s*%\s*of\s*MoE\s*\)\s*,"
    rf"\s*MoE total\s*=\s*{_NUM}\s*ms",
    re.IGNORECASE,
)


def parse_llamacpp_text(text: str) -> LlamaCppPerf:
    """Parse the combined stdout+stderr of a `llama-cli` run.

    Pass the full captured output. We do not assume which stream the perf
    block lands on — recent `llama.cpp` writes it to stderr, older builds to
    stdout, and we may want to handle either.
    """
    perf = LlamaCppPerf()

    # Find the prompt-eval line first; mark its span so the eval regex below
    # cannot accidentally re-match it.
    pe_match = _PROMPT_EVAL.search(text)
    pe_span = (-1, -1)
    if pe_match:
        pe_span = pe_match.span()
        perf.prompt_eval_ms = _to_float(pe_match.group(1))
        perf.prompt_tokens = _to_int(pe_match.group(2))
        perf.prompt_tok_s = _to_float(pe_match.group(4))

    # Find the decode/eval line, ignoring the prompt-eval span we already
    # consumed.
    for ev_match in _EVAL.finditer(text):
        if pe_span[0] <= ev_match.start() < pe_span[1]:
            continue
        perf.generation_eval_ms = _to_float(ev_match.group(1))
        perf.generated_tokens = _to_int(ev_match.group(2))
        perf.generation_tok_s = _to_float(ev_match.group(4))
        break

    tt = _TOTAL_TIME.search(text)
    if tt:
        perf.total_time_ms = _to_float(tt.group(1))

    ro = _ROUTER_OVERHEAD.search(text)
    if ro:
        routing_ms = _to_float(ro.group(1))
        expert_ffn_ms = _to_float(ro.group(3))
        moe_total_ms = _to_float(ro.group(5))
        perf.routing_ms = routing_ms
        perf.expert_ffn_ms = expert_ffn_ms
        perf.moe_total_ms = moe_total_ms
        denom = routing_ms + expert_ffn_ms
        perf.routing_share = (routing_ms / denom) if denom > 0 else None

    return perf


def parse_file(path: Path) -> LlamaCppPerf:
    return parse_llamacpp_text(path.read_text(errors="replace"))


def _cli() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <file_with_llamacpp_output>", file=sys.stderr)
        return 2
    perf = parse_file(Path(sys.argv[1]))
    import json

    print(json.dumps(perf.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
