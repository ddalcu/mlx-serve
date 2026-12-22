#!/usr/bin/env python3
"""Create an untrained Realita pack in a new directory for HTTP integration tests.

Usage: python3 tests/make_realita_fixture.py ~/claude-tmp/realita-fixture
Large tensors are zero-filled sparse files. Tests can verify shapes, scheduling
and transport, but should not judge portrait fidelity or lip sync.
"""
import json
import math
import random
import struct
import sys
from pathlib import Path


class Weights(dict):
    def layer(self, name, *shape, bias=True):
        self[name + '.weight'] = shape
        if bias:
            self[name + '.bias'] = (shape[0],)

    def write(self, path):
        # Fixed-width vision and 3D convolutions would otherwise write GiBs per fixture.
        header, offset = {}, 0
        for k, shape in sorted(self.items(), key=lambda item: math.prod(item[1])):
            dtype = 'BF16' if math.prod(shape) > 250000 else 'F32'
            end = offset + math.prod(shape) * (2 if dtype == 'BF16' else 4)
            header[k] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
        data = json.dumps(header).encode()
        data += b' ' * (-len(data) % 8)
        rng = random.Random(42)
        with path.open('xb') as f:
            f.write(struct.pack('<Q', len(data)) + data)
            base = f.tell()
            f.truncate(base + offset)
            for name, spec in header.items():
                if name == 'model.embed_tokens.weight':
                    # Populate the byte vocabulary only, leaving the two vision delimiters at zero.
                    f.seek(base + spec['data_offsets'][0])
                    for _ in range(256 * 64):
                        f.write(struct.pack('<f', rng.uniform(-0.5, 0.5))[2:])
                    continue
                if spec['dtype'] != 'F32':
                    continue
                n = math.prod(spec['shape'])
                f.seek(base + spec['data_offsets'][0])
                if name.endswith(('latents_std', '.alpha')) or ('norm' in name and name.endswith('.weight')):
                    f.write(struct.pack('<f', 1) * n)
                elif name not in ('latents_mean', 'pre_block.attn.zero_k_bias'):
                    f.write(struct.pack(f'<{n}f', *(rng.uniform(-0.05, 0.05) for _ in range(n))))


def transformer():
    w = Weights()
    w.layer('video_patch_proj', 64, 96)
    w.layer('audio_patch_proj', 64, 32)
    w.layer('condition_proj', 64, 64)
    w.layer('time_embedder.proj_in', 64, 32)
    w.layer('time_embedder.proj_out', 32, 64)
    w['rope.inv_freq'] = (4,)
    for p in ('blocks.0.', 'token_refiner.blocks.0.'):
        for name, out in [('attn.qkv_proj', 192), ('attn.out_proj', 64), ('mlp.fc1', 128), ('mlp.fc2', 64)]:
            w.layer(p + name, out, 64, bias=False)
        for name in ('attn.q_norm', 'attn.k_norm', 'norm1', 'norm2'):
            w.layer(p + name, 32 if name.startswith('attn') else 64, bias=False)
    w.layer('blocks.0.adaln_proj.linear', 18 * 64, 32)
    w.layer('token_refiner.final_norm', 64, bias=False)
    w.layer('final_layer.adaln_proj.linear', 128, 32)
    w.layer('final_layer.norm', 64, bias=False)
    w.layer('final_layer.video_out', 96, 64)
    w.layer('final_layer.audio_out', 32, 64)
    return w


def text_encoder():
    w = Weights()
    w.layer('model.embed_tokens', 151654, 64, bias=False)
    p = 'model.layers.0.'
    for name in ('input_layernorm', 'post_attention_layernorm'):
        w.layer(p + name, 64, bias=False)
    for part in 'qkvo':
        w.layer(p + 'self_attn.' + part + '_proj', 32 if part in 'kv' else 64, 64, bias=False)
    for part in 'qk':
        w.layer(p + 'self_attn.' + part + '_norm', 32, bias=False)
    for part in ('gate', 'up', 'down'):
        shape = (64, 128) if part == 'down' else (128, 64)
        w.layer(p + 'mlp.' + part + '_proj', *shape, bias=False)
    w.layer('visual.patch_embed.proj', 1152, 3, 2, 16, 16)
    w.layer('visual.pos_embed', 2304, 1152, bias=False)
    for i in range(27):
        p = f'visual.blocks.{i}.'
        w.layer(p + 'norm1', 1152)
        w.layer(p + 'norm2', 1152)
        w.layer(p + 'attn.qkv', 3456, 1152)
        w.layer(p + 'attn.proj', 1152, 1152)
        w.layer(p + 'mlp.linear_fc1', 4304, 1152)
        w.layer(p + 'mlp.linear_fc2', 1152, 4304)
    for name in ['merger'] + [f'deepstack_merger_list.{i}' for i in range(3)]:
        p = 'visual.' + name + '.'
        w.layer(p + 'norm', 1152 if name == 'merger' else 4608)
        w.layer(p + 'linear_fc1', 4608, 4608)
        w.layer(p + 'linear_fc2', 64, 4608)
    return w


def video_vae():
    w = Weights(latents_mean=(24,), latents_std=(24,))
    w.layer('decoder.x_embedder', 32, 24)
    w['decoder.register_tokens'] = (1, 4, 32)
    w.layer('decoder.norm_out', 32)
    w.layer('decoder.proj_out', 3072, 32)
    w.layer('post_quant_conv', 24, 24, 1, 1, 1)
    p = 'decoder.transformer_blocks.0.'
    for name, out, inp in [('attn.to_qkv', 96, 32), ('attn.to_out', 32, 32), ('ff.w1', 256, 32), ('ff.w2', 32, 128)]:
        w.layer(p + name, out, inp)
    for name in ('norm1.weight', 'norm2.weight', 'scale1', 'scale2'):
        w[p + name] = (32,)
    ch = 128
    w.layer('encoder.conv_in', ch, 3, 3, 3, 3)
    for i, dim in enumerate((128, 256, 256, 512, 512, 1024)):
        for j in range(2):
            p = f'encoder.down.{i}.block.{j}.'
            w.layer(p + 'norm1', ch)
            w.layer(p + 'conv1', dim, ch, 3, 3, 3)
            w.layer(p + 'norm2', dim)
            w.layer(p + 'conv2', dim, dim, 3, 3, 3)
            if ch != dim:
                w.layer(p + 'nin_shortcut', dim, ch, 1, 1, 1)
            ch = dim
        if i < 4:
            w.layer(f'encoder.down.{i}.downsample.conv', dim, dim, 3, 3, 3)
    w.layer('encoder.norm_out', ch)
    w.layer('encoder.conv_out', 48, ch, 3, 3, 3)
    w.layer('quant_conv', 48, 48, 1, 1, 1)
    return w


def audio_vae():
    w = Weights(latents_mean=(32,), latents_std=(32,))
    ch = 8
    w.layer('encoder.block.0', ch, 1, 7)
    for i, stride in enumerate((2, 4, 4, 5, 5), 1):
        p = f'encoder.block.{i}.block.'
        for j in range(3):
            r = p + f'{j}.block.'
            w[r + '0.alpha'] = w[r + '2.alpha'] = (1, ch, 1)
            w.layer(r + '1', ch, ch, 7)
            w.layer(r + '3', ch, ch, 1)
        w[p + '3.alpha'] = (1, ch, 1)
        w.layer(p + '4', ch * 2, ch, 2 * stride)
        ch *= 2
    w['encoder.block.6.alpha'] = (1, ch, 1)
    w.layer('encoder.block.7', ch, ch, 3)
    p = 'pre_block.'
    for n in ('norm1', 'norm3'):
        w.layer(p + n, ch)
    for n in ('norm2', 'mlp.norm'):
        w.layer(p + n, 32)
    for n in ('q_bias', 'zero_k_bias', 'v_bias'):
        w[p + 'attn.' + n] = (ch,)
    w.layer(p + 'attn.qkv', ch * 3, ch, bias=False)
    w.layer(p + 'attn.proj', 32, 32)
    w.layer(p + 'proj', 32, ch)
    w.layer(p + 'mlp.w0', 64, 32)
    w.layer(p + 'mlp.w1', 64, 32)
    w.layer(p + 'mlp.w2', 32, 64)
    w.layer('mean_proj', 32, 32, 1)

    def activation(prefix):
        w[prefix + '.act.alpha'] = w[prefix + '.act.beta'] = (ch,)
        w[prefix + '.upsample.filter'] = w[prefix + '.downsample.lowpass.filter'] = (1, 1, 12)

    ch = 8
    w.layer('dec_in_proj', ch, 32, 1)
    w.layer('decoder.conv_pre', ch, ch, 7)
    for stage, kernel in enumerate((9, 9, 4, 4, 4, 4, 4)):
        w.layer(f'decoder.ups.{stage}.0', ch, ch, kernel)
        for block, k in enumerate((3, 7, 11)):
            prefix = f'decoder.resblocks.{stage*3+block}.'
            for j in range(6):
                activation(prefix + f'activations.{j}')
                w.layer(prefix + f'convs{1+j%2}.{j//2}', ch, ch, k)
    activation('decoder.activation_post')
    w.layer('decoder.conv_post', 1, ch, 7)
    return w


def create(path):
    path.mkdir(parents=True)
    for component in (transformer, text_encoder, audio_vae, video_vae):
        component().write(path / (component.__name__ + '.safetensors'))
    symbols = iter(range(256, 512))
    vocab = {chr(b if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174 else next(symbols)): b for b in range(256)}
    tokenizer = dict(added_tokens=[], pre_tokenizer=dict(type='ByteLevel'), decoder=dict(type='ByteLevel'),
                     model=dict(type='BPE', vocab=vocab, merges=[]))
    (path / 'tokenizer.json').write_text(json.dumps(tokenizer))
    config = dict(model_type='minimax_h3', tasks=['refa2v', 'ref2va', 'refa2va'], partition='realita',
                  transformer=dict(hidden_size=64, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                                   attention_head_dim=32, ffn_hidden_size=64, text_dim=64, timestep_input_dim=32,
                                   time_embed_hidden_size=64, time_embed_dim=32, rope_inv_freq_len=4),
                  text_encoder=dict(hidden=64, layers=1, heads=2, kv_heads=1, head_dim=32, intermediate=128),
                  video_vae=dict(layers=1, heads=2, head_dim=16))
    (path / 'config.json').write_text(json.dumps(config))


def check(path):
    config = json.loads((path / 'config.json').read_text())
    assert config['tasks'] == ['refa2v', 'ref2va', 'refa2va']
    for component, required in {
        'transformer': {'final_layer.video_out.weight': [96, 64]},
        'text_encoder': {'visual.merger.linear_fc2.weight': [64, 4608]},
        'audio_vae': {'mean_proj.weight': [32, 32, 1]},
        'video_vae': {'decoder.proj_out.weight': [3072, 32]},
    }.items():
        with (path / f'{component}.safetensors').open('rb') as f:
            hdr = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
            for key, shape in required.items():
                assert hdr[key]['shape'] == shape
            assert max(t['data_offsets'][1] for t in hdr.values()) + f.tell() == f.seek(0, 2)


if __name__ == '__main__':
    target = Path(sys.argv[1])
    create(target)
    check(target)
