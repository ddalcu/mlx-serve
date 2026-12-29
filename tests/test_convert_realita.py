"""Exercise the full Realita snapshot layout on a tiny checkpoint."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx

from convert_minimax_h3_weights import main, load_shards
from test_convert_minimax_h3_omni import tiny_checkpoint


def test_realita():
    with TemporaryDirectory() as root:
        src = Path(root)
        out = src / "out"
        for name in ("transformer_realita", "text_encoder", "vae", "audio_vae", "processor"):
            (src / name).mkdir()
        (src / "LICENSE").write_text("fixture")
        (src / "processor/tokenizer.json").write_text("{}")
        dit = src / "transformer_realita"
        tiny_checkpoint(str(dit))
        shard = str(next(dit.glob("*.safetensors")))
        tensors = mx.load(shard)
        tensors.pop("transformer_blocks.0.attn.to_gate_compress.weight")
        tensors["time_embedder.linear_1.weight"] = mx.ones((256, 256))
        tensors["time_embedder.linear_2.bias"] = mx.ones((128,))
        mx.eval(*tensors.values())
        mx.save_safetensors(str(dit / "new.safetensors"), tensors)
        Path(shard).unlink()
        mx.save_safetensors(str(src / "text_encoder/t.safetensors"), {
            "model.language_model.embed_tokens.weight": mx.ones((8, 4)),
            "model.visual.pos_embed.weight": mx.ones((4, 4)),
            "model.language_model.layers.49.input_layernorm.weight": mx.ones((4,)),
            "model.language_model.layers.50.input_layernorm.weight": mx.ones((4,)),
            "model.language_model.norm.weight": mx.ones((4,)),
            "lm_head.weight": mx.ones((4, 8)),
        })
        for name in ("audio_vae", "vae"):
            (src / name / "config.json").write_text(json.dumps({
                "latents_mean": [1.0], "latents_std": [2.0], "decoder_num_attention_heads": 2,
            }))
        mx.save_safetensors(str(src / "audio_vae/a.safetensors"), {
            "encoder.block.0.weight_v": mx.array([[[3., 4.]]]),
            "encoder.block.0.weight_g": mx.array([[[10.]]]),
        })
        stem = "decoder.transformer_blocks.0."
        mx.save_safetensors(str(src / "vae/v.safetensors"), {
            **{stem + f"attn.to_{p}.bias": mx.arange(4) + i * 10 for i, p in enumerate("qkv")},
            stem + "ff.net.0.proj.bias": mx.arange(4),
        })
        with patch("sys.argv", ["convert", "--src", root, "--partition", "realita", "--out", str(out)]):
            assert main() == 0
        cfg = json.loads((out / "config.json").read_text())
        assert cfg["tasks"] == ["refa2v", "ref2va", "refa2va"]
        assert cfg["sigma_shift_scales"]["video"] == 5.0
        def load(name):
            return mx.load(str(out / (name + ".safetensors")))
        transformer = load("transformer")
        assert "blocks.0.attn.qkv_proj.weight" in transformer
        assert transformer["time_embedder.proj_in.weight"].dtype == mx.float32
        assert transformer["time_embedder.proj_out.bias"].shape == (128,)
        assert set(load("text_encoder")) == {
            "model.embed_tokens.weight", "visual.pos_embed.weight", "model.layers.49.input_layernorm.weight",
        }
        assert load("audio_vae")["encoder.block.0.weight"].tolist() == [[[6., 8.]]]
        vae = load("video_vae")
        assert vae[stem + "attn.to_qkv.bias"].tolist() == [0, 1, 10, 11, 20, 21, 2, 3, 12, 13, 22, 23]
        assert vae[stem + "ff.w1.bias"].tolist() == [2, 3, 0, 1]
        assert vae["latents_std"].tolist() == [2.]
        (dit / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"proj_in.weight": "missing.safetensors"},
        }))
        try:
            load_shards(dit)
        except SystemExit as err:
            assert "missing.safetensors" in str(err)
        else:
            raise AssertionError("incomplete snapshot accepted")


if __name__ == "__main__":
    test_realita()
