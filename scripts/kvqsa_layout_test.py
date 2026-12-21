#!/usr/bin/env python3
"""Unit tests for scripts/kvqsa_layout.py — hybrid SWA/Global partitioning,
sliding-window cap enforcement, and dense-model behaviour.

  python3 scripts/kvqsa_layout_test.py
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kvqsa_layout as kl  # noqa: E402


def muse_cfg() -> dict:
    """Muse-Glimmer-shaped config: 52 layers, 3 sliding then 1 full repeating,
    every 4th layer NoPE."""
    layer_types = []
    for i in range(52):
        layer_types.append(
            "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
        )
    rope = [0.0 if (i + 1) % 4 == 0 else 500000.0 for i in range(52)]
    return {
        "num_hidden_layers": 52,
        "sliding_window": 2048,
        "layer_types": layer_types,
        "layer_rope_theta": rope,
    }


class PartitionTests(unittest.TestCase):
    def test_hybrid_swa_global_partition(self):
        layout = kl.analyze(muse_cfg())
        self.assertEqual(len(layout.kinds), 52)
        self.assertEqual(
            layout.global_layers, [i for i in range(52) if (i + 1) % 4 == 0]
        )
        self.assertEqual(
            len(layout.swa_layers), 39,
        )
        self.assertEqual(len(layout.global_layers), 13)
        self.assertTrue(layout.is_hybrid)

    def test_layer_types_authoritative_over_window(self):
        cfg = muse_cfg()
        cfg["layer_types"][0] = "full_attention"
        layout = kl.analyze(cfg)
        self.assertEqual(layout.kinds[0], "full")
        self.assertEqual(len(layout.global_layers), 14)

    def test_layer_types_shorter_than_layers_rejected(self):
        cfg = muse_cfg()
        cfg["layer_types"] = cfg["layer_types"][:10]
        with self.assertRaises(ValueError):
            kl.analyze(cfg)

    def test_sliding_window_pattern(self):
        cfg = {
            "num_hidden_layers": 12,
            "sliding_window": 1024,
            "sliding_window_pattern": 3,
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.global_layers, [2, 5, 8, 11])
        self.assertEqual(len(layout.swa_layers), 8)

    def test_null_sliding_window_disables_swa(self):
        cfg = {
            "num_hidden_layers": 8,
            "sliding_window": None,
            "sliding_window_pattern": 4,
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.global_layers, list(range(8)))
        self.assertIsNone(layout.window)

    def test_has_sliding_window_false_disables(self):
        cfg = {
            "num_hidden_layers": 6,
            "sliding_window": 512,
            "has_sliding_window": False,
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.swa_layers, [])
        self.assertFalse(layout.is_hybrid)

    def test_text_config_precedence(self):
        cfg = {
            "text_config": {
                "num_hidden_layers": 8,
                "sliding_window": 256,
                "layer_types": ["full_attention"] * 8,
            },
            "num_hidden_layers": 999,  # wrong on purpose: root must lose
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.num_layers, 8)

    def test_uniform_sliding_window_slides_every_layer(self):
        cfg = {"num_hidden_layers": 10, "sliding_window": 512}
        layout = kl.analyze(cfg)
        self.assertEqual(layout.swa_layers, list(range(10)))
        self.assertEqual(layout.window, 512)


class RecurrentHybridTests(unittest.TestCase):
    def test_recurrent_pattern_layers_not_swa(self):
        cfg = {
            "num_hidden_layers": 6,
            "layers_block_type": [
                "recurrent", "recurrent", "full_attention",
                "recurrent", "recurrent", "full_attention",
            ],
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.global_layers, [2, 5])
        self.assertEqual(layout.recurrent_layers, [0, 1, 3, 4])
        self.assertEqual(layout.swa_layers, [])
        self.assertEqual(
            layout.kv_tokens(4096)["total_kv_tokens"], 2 * 4096
        )

    def test_hybrid_override_pattern_string(self):
        cfg = {
            "num_hidden_layers": 8,
            "hybrid_override_pattern": "recurrent|full_attention",
        }
        # Expands by repetition of the token list across n layers.
        layout = kl.analyze(cfg)
        self.assertEqual(
            layout.global_layers, [1, 3, 5, 7],
        )


class CapEnforcementTests(unittest.TestCase):
    def test_swa_cap_enforced_past_window(self):
        layout = kl.analyze(muse_cfg())
        kv = layout.kv_tokens(8192)
        # 39 swa layers capped at 2048 + 13 global at 8192.
        self.assertEqual(kv["swa_kv_tokens"], 39 * 2048)
        self.assertEqual(kv["global_kv_tokens"], 13 * 8192)
        self.assertEqual(kv["total_kv_tokens"], 39 * 2048 + 13 * 8192)
        self.assertEqual(kv["dense_kv_tokens"], 52 * 8192)
        self.assertLess(kv["total_kv_tokens"], kv["dense_kv_tokens"])

    def test_cap_noop_below_window(self):
        layout = kl.analyze(muse_cfg())
        kv = layout.kv_tokens(1024)
        self.assertEqual(kv["swa_kv_tokens"], 39 * 1024)
        self.assertEqual(kv["total_kv_tokens"], 52 * 1024)

    def test_no_window_on_full_only(self):
        layout = kl.analyze({"num_hidden_layers": 4})
        kv = layout.kv_tokens(8192)
        self.assertIsNone(layout.window)
        self.assertEqual(kv["swa_kv_tokens"], 0)


class RoutingTests(unittest.TestCase):
    def test_nope_globals_are_routing_layers(self):
        layout = kl.analyze(muse_cfg())
        self.assertEqual(layout.routing_layers, layout.global_layers)
        self.assertEqual(layout.routing_layers_need_rope, [])

    def test_rope_globals_listed_separately(self):
        cfg = {
            "num_hidden_layers": 8,
            "sliding_window": 256,
            "layer_types": ["sliding_attention", "full_attention"] * 4,
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.global_layers, [1, 3, 5, 7])
        self.assertEqual(layout.routing_layers, [])
        self.assertEqual(layout.routing_layers_need_rope, [1, 3, 5, 7])

    def test_no_rope_layers_field(self):
        cfg = {
            "num_hidden_layers": 8,
            "no_rope_layers": [2, 5],
        }
        layout = kl.analyze(cfg)
        self.assertEqual(layout.nope_layers, [2, 5])
        self.assertEqual(layout.routing_layers, [2, 5])


class DenseRegressionTests(unittest.TestCase):
    def test_plain_dense_config(self):
        layout = kl.analyze({"num_hidden_layers": 32})
        self.assertEqual(layout.global_layers, list(range(32)))
        self.assertEqual(layout.swa_layers, [])
        self.assertEqual(layout.recurrent_layers, [])
        self.assertFalse(layout.is_hybrid)
        kv = layout.kv_tokens(8192)
        self.assertEqual(kv["total_kv_tokens"], kv["dense_kv_tokens"])

    def test_llama_shaped_config(self):
        cfg = {
            "num_hidden_layers": 48,
            "rope_theta": 500000.0,
            "max_position_embeddings": 131072,
        }
        layout = kl.analyze(cfg)
        self.assertEqual(len(layout.global_layers), 48)
        self.assertEqual(layout.routing_layers, [])
        self.assertEqual(len(layout.routing_layers_need_rope), 48)

    def test_summary_shape_stable(self):
        layout = kl.analyze(muse_cfg())
        s = layout.summary(seq_len=4096)
        for key in (
            "num_layers", "swa_layers", "global_layers", "recurrent_layers",
            "sliding_window", "nope_layers", "routing_layers",
            "routing_layers_need_rope", "is_hybrid", "kv",
        ):
            self.assertIn(key, s)


class CliTests(unittest.TestCase):
    def test_cli_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "config.json")
            with open(path, "w") as f:
                json.dump(muse_cfg(), f)
            import io, contextlib

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(kl.main([path, "--json", "--seq-len", "4096"]), 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["num_layers"], 52)
            self.assertEqual(out["sliding_window"], 2048)
            self.assertEqual(out["kv"]["swa_kv_tokens"], 39 * 2048)


if __name__ == "__main__":
    unittest.main()
