#!/usr/bin/env python3
"""KVQSA hybrid SWA/Global KV cache layout + routing helper (Workbook #223).

Clean-room analyzer for a model config (HF-style config.json): partitions
layers into sliding-window (SWA) and global attention, enforces the
sliding-window cap on SWA layers, and emits the sparse-routing layout a
QSA-style routing head would attach to (global NoPE layers first; RoPE
globals need their layer RoPE applied — see the KVQSA design guide step 1).

Config field conventions mirror the in-tree plugins:

  - ``layer_types``: per-layer strings, e.g. muse_glimmer's
    ``"sliding_attention"`` / ``"full_attention"`` (authoritative when present,
    must cover ``num_hidden_layers``).
  - ``sliding_window``: int window cap; explicit ``null`` disables sliding
    entirely (deepseek_v4 convention). ``has_sliding_window``/``false`` or a
    nonpositive value disables too.
  - ``layers_block_type`` / ``hybrid_override_pattern``: hybrid patterns where
    non-``full_attention`` entries are recurrent/SSM layers, not SWA.
  - ``interleaved_sliding_window`` / ``sliding_window_pattern``: pattern where
    only every Nth layer is global.
  - ``rope_theta`` / ``layer_rope_theta``: a ``layer_rope_theta`` of 0 marks
    the layer NoPE (muse_glimmer convention); ``no_rope_layers`` lists
    explicit NoPE indices. A missing rope field on a sliding layer is not
    NoPE evidence.

``text_config`` nests are read first, then the root object, per field —
the same precedence the model configs use.

CLI: ``python3 scripts/kvqsa_layout.py <config.json> [--json]``
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field

_LAYER_FULL = "full"
_LAYER_SWA = "sliding"
_LAYER_RECURRENT = "recurrent"  # GDN/DeltaNet/Mamba — no attention KV at all

_SLIDING_NAMES = {"sliding_attention", "sliding", "swa", "sliding_window"}
_FULL_NAMES = {"full_attention", "full", "global_attention", "global"}

# Fields consulted for the sliding-window cap, in precedence order.
_WINDOW_KEYS = ("sliding_window", "interleaved_sliding_window", "local_attn_window")
# A window pattern N means every Nth layer is global, the rest SWA.
_PATTERN_KEYS = ("sliding_window_pattern",)


def _text_config(cfg: dict) -> dict:
    sub = cfg.get("text_config")
    return sub if isinstance(sub, dict) else {}


def _field(cfg: dict, name: str, default=None):
    """text_config first, then root (per-field precedence)."""
    return _text_config(cfg).get(name, cfg.get(name, default))


def num_hidden_layers(cfg: dict) -> int:
    n = _field(cfg, "num_hidden_layers")
    if not isinstance(n, int) or n <= 0:
        raise ValueError("config has no positive num_hidden_layers")
    return n


def sliding_window(cfg: dict) -> int | None:
    """The enforced SWA cap, or None when sliding is disabled.

    An explicit null ``sliding_window`` disables sliding (deepseek_v4);
    ``has_sliding_window: false`` and nonpositive values do too.
    """
    if _field(cfg, "has_sliding_window") is False:
        return None
    for key in _WINDOW_KEYS:
        value = _field(cfg, key)
        if value is None:
            if key == "sliding_window" and key in cfg or key in _text_config(cfg):
                return None  # explicit null disables
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return None
        return value
    return None


def layer_types(cfg: dict) -> list[str] | None:
    """Per-layer kind list from the config's own layer_types, if valid."""
    lt = _field(cfg, "layer_types")
    if not isinstance(lt, list) or not lt:
        return None
    n = num_hidden_layers(cfg)
    if len(lt) < n:
        raise ValueError("layer_types shorter than num_hidden_layers")
    out = []
    for item in lt[:n]:
        if not isinstance(item, str):
            raise ValueError("layer_types entries must be strings")
        if item in _SLIDING_NAMES:
            out.append(_LAYER_SWA)
        elif item in _FULL_NAMES:
            out.append(_LAYER_FULL)
        else:
            out.append(_LAYER_RECURRENT)
    return out


def _expand_pattern(pattern) -> list[str] | None:
    """Expand a hybrid pattern to a per-layer token list, or None.

    HF allows two shapes: a per-layer list ("layers_block_type") or a
    compact string ("hybrid_override_pattern") with "|"-separated tokens,
    where a trailing "*" means "repeat the token to fill num_layers".
    """
    if isinstance(pattern, list):
        return [t for t in pattern if isinstance(t, str)] or None
    if isinstance(pattern, str) and pattern:
        out: list[str] = []
        for seg in pattern.split("|"):
            if not seg:
                continue
            if seg.endswith("*"):
                out.append(seg[:-1] or seg)
            else:
                out.append(seg)
        return out
    return None


def _block_types(cfg: dict, n: int) -> list[str] | None:
    """hybrid_override_pattern / layers_block_type: recurrent vs full attention."""
    for key in ("layers_block_type", "hybrid_override_pattern"):
        raw = _field(cfg, key)
        pattern = _expand_pattern(raw)
        if pattern is None:
            continue
        if len(pattern) < n:
            if len(pattern) == 0 or n % len(pattern) != 0:
                continue
            pattern = pattern * (n // len(pattern))  # tile the short pattern
        return [
            _LAYER_FULL if item in _FULL_NAMES else _LAYER_RECURRENT
            for item in pattern[:n]
        ]
    return None


def partition_layers(cfg: dict) -> list[str]:
    """Per-layer kind: 'sliding', 'full', or 'recurrent'.

    Order of evidence: layer_types (authoritative) > recurrent pattern >
    sliding pattern > sliding_window uniform flag > all-full default.
    """
    n = num_hidden_layers(cfg)
    lt = layer_types(cfg)
    if lt is not None:
        return lt

    blocks = _block_types(cfg, n)
    window = sliding_window(cfg)
    if blocks is not None:
        # Recurrent-pattern hybrids: full layers stay full; the window, when
        # declared, applies to them in some families — keep them full here.
        return blocks

    pattern = _field(cfg, "sliding_window_pattern")
    if window is not None and isinstance(pattern, int) and pattern > 1:
        # Every `pattern`-th layer (1-indexed) is global; the rest slide.
        return [
            _LAYER_FULL if (i + 1) % pattern == 0 else _LAYER_SWA
            for i in range(n)
        ]

    if window is not None:
        # Uniform sliding declaration with no per-layer split means every
        # layer slides under the cap.
        return [_LAYER_SWA] * n

    return [_LAYER_FULL] * n


def _rope_per_layer(cfg: dict, n: int) -> list[bool]:
    """True = the layer is NoPE (no positional encoding on attention)."""
    explicit = _field(cfg, "no_rope_layers")
    no_rope: set[int] = set()
    if isinstance(explicit, list):
        no_rope = {i for i in explicit if isinstance(i, int)}
    per_layer = _field(cfg, "layer_rope_theta")
    result = []
    for i in range(n):
        if i in no_rope:
            result.append(True)
        elif isinstance(per_layer, list) and i < len(per_layer):
            result.append(per_layer[i] == 0)
        elif isinstance(per_layer, (int, float)) and not isinstance(per_layer, bool):
            result.append(per_layer == 0)
        else:
            result.append(False)
    return result


@dataclass
class CacheLayout:
    num_layers: int = 0
    kinds: list[str] = field(default_factory=list)
    window: int | None = None
    nope_layers: list[int] = field(default_factory=list)
    model_name: str = ""

    @property
    def is_hybrid(self) -> bool:
        return len(set(self.kinds)) > 1

    @property
    def swa_layers(self) -> list[int]:
        return [i for i, k in enumerate(self.kinds) if k == _LAYER_SWA]

    @property
    def global_layers(self) -> list[int]:
        return [i for i, k in enumerate(self.kinds) if k == _LAYER_FULL]

    @property
    def recurrent_layers(self) -> list[int]:
        return [i for i, k in enumerate(self.kinds) if k == _LAYER_RECURRENT]

    @property
    def routing_layers(self) -> list[int]:
        """Global NoPE layers — the layers a QSA routing head attaches to."""
        return [i for i in self.global_layers if i in self.nope_layers]

    @property
    def routing_layers_need_rope(self) -> list[int]:
        """Global RoPE layers — routable, but the head must apply the layer RoPE."""
        return [i for i in self.global_layers if i not in self.nope_layers]

    def kv_tokens(self, seq_len: int) -> dict:
        """KV-token totals per layer kind at seq_len (cap enforced on SWA).

        SWA layers hold at most `window` tokens; full layers hold seq_len;
        recurrent layers hold no attention KV.
        """
        swa = len(self.swa_layers) * min(seq_len, self.window or 0)
        full = len(self.global_layers) * seq_len
        return {
            "swa_kv_tokens": swa,
            "global_kv_tokens": full,
            "total_kv_tokens": swa + full,
            "dense_kv_tokens": self.num_layers * seq_len,
        }

    def summary(self, seq_len: int | None = None) -> dict:
        out = {
            "model_name": self.model_name,
            "num_layers": self.num_layers,
            "swa_layers": self.swa_layers,
            "global_layers": self.global_layers,
            "recurrent_layers": self.recurrent_layers,
            "sliding_window": self.window,
            "nope_layers": self.nope_layers,
            "routing_layers": self.routing_layers,
            "routing_layers_need_rope": self.routing_layers_need_rope,
            "is_hybrid": self.is_hybrid,
        }
        if seq_len is not None:
            out["kv"] = self.kv_tokens(seq_len)
        return out


def analyze(cfg: dict, model_name: str = "") -> CacheLayout:
    n = num_hidden_layers(cfg)
    kinds = partition_layers(cfg)
    window = sliding_window(cfg)
    kinds = [
        _LAYER_FULL if (k == _LAYER_SWA and window is None) else k
        for k in kinds
    ]
    nope = [i for i, is_nope in enumerate(_rope_per_layer(cfg, n)) if is_nope]
    return CacheLayout(
        num_layers=n,
        kinds=kinds,
        window=window if any(k == _LAYER_SWA for k in kinds) else None,
        nope_layers=nope,
        model_name=model_name,
    )


def analyze_config_json(text: str, model_name: str = "") -> CacheLayout:
    return analyze(json.loads(text), model_name=model_name)


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="path to the model's config.json")
    ap.add_argument("--seq-len", type=int, default=None, help="report KV-token totals at this length")
    ap.add_argument("--json", action="store_true", help="emit the raw summary dict")
    args = ap.parse_args(argv)

    layout = analyze_config_json(open(args.config).read(), model_name=args.config)
    s = layout.summary(seq_len=args.seq_len)
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    print(f"{s['model_name']}: {s['num_layers']} layers, hybrid={s['is_hybrid']}")
    print(f"  sliding ({len(s['swa_layers'])}): {s['swa_layers']}")
    print(f"  global  ({len(s['global_layers'])}): {s['global_layers']}  window={s['sliding_window']}")
    if s["recurrent_layers"]:
        print(f"  recurrent ({len(s['recurrent_layers'])}): {s['recurrent_layers']}")
    print(f"  routing (NoPE global): {s['routing_layers']}")
    if s["routing_layers_need_rope"]:
        print(f"  routing (RoPE global): {s['routing_layers_need_rope']}")
    if "kv" in s:
        k = s["kv"]
        print(f"  KV @{args.seq_len}: {k['total_kv_tokens']} (dense would be {k['dense_kv_tokens']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
