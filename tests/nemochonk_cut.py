"""Make a nine-sublayer benchmark from the raw NemoChonk Nano preview: text only, or with its vision tower (VISION=1).

SRC=/path/to/NemoChonk-Nano-95B-A7B-Preview CUT=/tmp/nano-cut python3 tests/nemochonk_cut.py
"""

import json
import os
from pathlib import Path
import shutil
import struct


VISION = os.environ.get("VISION") == "1"
TOWER = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


def keep(name):
    if name.startswith("layers."):
        return int(name.split(".")[1]) < 9
    return name.startswith(("tok_embeddings.", "wide_residual_readout.", "norm.", "output.") + (TOWER if VISION else ()))


def copy_shard(source, dest):
    with source.open("rb") as reader:
        size, = struct.unpack("<Q", reader.read(8))
        header = json.loads(reader.read(size))
        selected = {name: info for name, info in header.items() if keep(name)}
        if not selected:
            return []
        offset = 0
        spans = []
        for info in sorted(selected.values(), key=lambda t: t["data_offsets"][0]):
            start, end = info["data_offsets"]
            info["data_offsets"] = [offset, offset + end - start]
            offset += end - start
            if spans and spans[-1][1] == start:
                spans[-1][1] = end
            else:
                spans.append([start, end])

        encoded = json.dumps(selected, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with dest.open("xb") as writer:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for start, end in spans:
                reader.seek(8 + size + start)
                while start < end:
                    data = reader.read(min(end - start, 8 << 20))
                    if not data:
                        raise EOFError(source)
                    writer.write(data)
                    start += len(data)
        return selected.keys()


def main(src, cut):
    params = json.loads((src / "params.json").read_text())
    pattern = params["hybrid_layer_pattern"][:9]
    if pattern != "M-M-M*EME":
        raise ValueError("Expected the NemoChonk Nano preview layer pattern")
    params.update(hybrid_layer_pattern=pattern, n_layers=len(pattern))
    for key in ("mtp",) if VISION else ("vision_encoder", "multimodal", "mtp"):
        params.pop(key, None)
    if "sharing" in params["dsa"]:
        params["dsa"]["sharing"] = ",".join(params["dsa"]["sharing"].split(",")[:9])

    shards = [src / f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    for shard in shards:
        if not shard.is_file():
            raise FileNotFoundError(shard)
    cut.mkdir(parents=True)
    weights = {}
    for shard in shards:
        for name in copy_shard(shard, cut / shard.name):
            weights[name] = shard.name
    (cut / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    shutil.copyfile(src / "tekken.json", cut / "tekken.json")
    (cut / "params.json").write_text(json.dumps(params, indent=2))


if __name__ == "__main__":
    main(Path(os.environ["SRC"]), Path(os.environ["CUT"]))
