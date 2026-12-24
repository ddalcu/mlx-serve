# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.32.4", "mlx-lm>=0.32.2"]
# ///
"""Compare Dory's Metal operations with MLX-LM using nonzero cache states."""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk


KERNELS = Path(__file__).resolve().parents[1] / "src/plugins/dory2/kernels"


def kernel(name, inputs, outputs, prefix=""):
    return mx.fast.metal_kernel(
        name="dory2_" + name,
        input_names=inputs.split(),
        output_names=outputs.split(),
        source=prefix + (KERNELS / (name + ".metal")).read_text(),
    )


def assert_close(name, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    error = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
    assert error.max().item() <= 1e-5, (name, error.max().item())


def test_gdp():
    prepare = {tile: kernel("prepare", "packed history weights sigtab dt log_a",
                            "vkq next_history gates", f"constexpr uint TILE = {tile};\n")
               for tile in (1, 16)}
    scans = {1: kernel("scan", "vkq gates prior", "result updated", "constexpr uint ROWS = 1;\n"),
             4: kernel("scan_wide", "vkq gates prior", "result updated")}
    decode = kernel("decode", "packed history weights sigtab dt log_a prior",
                    "result updated next_history", "constexpr uint ROWS = 4;\n")
    capture = kernel("scan", "vkq gates prior", "result updated states",
                     "#define CAPTURE\nconstexpr uint ROWS = 1;\n")
    finish = kernel("finish", "result packed norm", "output_data")
    bf = mx.bfloat16
    table = mx.sigmoid(mx.arange(65536).astype(mx.uint16).view(bf))
    mx.random.seed(42)

    def rand(*shape):
        return mx.random.normal(shape).astype(bf)

    for t in (1, 2, 16, 37, 127, 128, 513):
        packed = rand(1, t, 14720)
        history, weights = rand(1, 3, 11264), rand(11264, 4, 1)
        dt, log_a, norm = rand(96), rand(96), rand(3072)
        prior = mx.random.normal((1, 96, 32, 64))
        tile = 16 if t >= 128 else 1
        vkq, new_history, gates = prepare[tile](
            inputs=[packed, history, weights, table, dt, log_a],
            grid=(2816, (t+tile-1)//tile, 1), threadgroup=(32 if tile == 16 else 128, 1, 1),
            output_shapes=[(1, t, 11264), history.shape, (1, t, 384)],
            output_dtypes=[bf, bf, mx.float32],
        )
        rows = 4 if t >= 128 else 1
        y, state = scans[rows](
            inputs=[vkq, gates, prior], grid=(32, 3072 // rows, 1), threadgroup=(32, 2 if rows == 4 else 4, 1),
            output_shapes=[(1, t, 3072), prior.shape], output_dtypes=[bf, mx.float32],
        )
        if t == 16:
            yy, ss, states = capture(
                inputs=[vkq, gates, prior], grid=(32, 3072, 1), threadgroup=(32, 4, 1),
                output_shapes=[y.shape, prior.shape, (t, *prior.shape)],
                output_dtypes=[bf, mx.float32, mx.float32])
            assert mx.array_equal(yy, y).item() and mx.array_equal(ss, state).item()
            # Every rollback point must continue from the serial FP32 state.
            prev, hist = prior, history
            window = mx.concatenate([history, packed[:, :, :11264]], 1)
            for i in range(t):
                out, prev, hist = decode(
                    inputs=[packed[:, i:i+1], hist, weights, table, dt, log_a, prev],
                    grid=(32, 768, 1), threadgroup=(32, 8, 1),
                    output_shapes=[(1, 1, 3072), prior.shape, history.shape],
                    output_dtypes=[bf, mx.float32, bf])
                assert mx.array_equal(out, y[:, i:i+1]).item(), i
                assert mx.array_equal(prev, states[i]).item(), i
                assert mx.array_equal(hist, window[:, i+1:i+4]).item(), i
        result, = finish(
            inputs=[y, packed, norm], grid=(768, t, 1), threadgroup=(96, 1, 1),
            output_shapes=[y.shape], output_dtypes=[bf],
        )
        window = mx.concatenate([history, packed[:, :, :11264]], 1)
        conv = nn.silu(mx.conv1d(window, weights, groups=11264))
        v, k, q = mx.split(conv, [9216, 10752], -1)
        q, k = normalize_qk(q.reshape(1, t, 1, 8, 64), k.reshape(1, 3*t, 8, 64),
                            inv_scale=0.125, eps=1e-6)
        a = packed[:, :, 14336:14432].astype(mx.float32)
        decay = mx.exp(-mx.exp(log_a.astype(mx.float32)) * nn.softplus(a + dt))
        beta = mx.sigmoid(packed[:, :, 14432:]).reshape(1, t*3, 96)
        if t >= 128:
            serial_y, serial_state = scans[1](
                inputs=[vkq, gates, prior], grid=(32, 3072, 1), threadgroup=(32, 4, 1),
                output_shapes=[y.shape, prior.shape], output_dtypes=[bf, mx.float32])
            assert mx.array_equal(serial_y, y).item() and mx.array_equal(serial_state, state).item()
        assert_close("history", new_history, window[:, -3:])
        assert_close("vkq", vkq, mx.concatenate([v, k.reshape(1, t, -1), q.reshape(1, t, -1)], -1))
        assert_close("gate", gates, mx.concatenate([decay, beta.reshape(1, t, -1)], -1))
        # The unfused reference expands each token to three gated-delta steps.
        q = mx.concatenate([mx.zeros((1, t, 2, 8, 64), bf), q], 2).reshape(1, 3*t, 8, 64)
        g = mx.concatenate([decay[:, :, None], mx.ones((1, t, 2, 96))], 2).reshape(1, 3*t, 96)
        ref, final = gated_delta_kernel(q, k, v.reshape(1, t*3, 96, 32), g, beta, prior, None)
        ref = ref.reshape(1, t, 3, 3072)[:, :, -1, :]
        assert_close("scan", y, ref)
        assert_close("state", state, final)
        gated = ref.astype(mx.float32) * nn.silu(packed[:, :, 11264:14336].astype(mx.float32))
        grouped = mx.fast.rms_norm(gated.reshape(1, t, 8, 384), None, 1e-5)
        assert_close("result", result, (grouped.reshape(1, t, 3072) * norm).astype(bf))


def test_conditioning():
    transition = kernel("transition", "residual update gate norm scale shift",
                        "next_residual conditioned")
    plain = kernel("transition", "residual update norm", "next_residual conditioned", "#define PLAIN\n")
    relu2 = kernel("relu2", "activation", "output_data")
    bf = mx.bfloat16
    mx.random.seed(17)
    for t in (1, 37, 1024):
        shape = (1, t, 3072)
        x, y = [mx.random.normal(shape).astype(bf) for _ in range(2)]
        gate, norm, scale, shift = [mx.random.normal((3072,)).astype(bf) for _ in range(4)]
        res, h = transition(
            inputs=[x, y, gate, norm, scale, shift],
            grid=(768, t, 1), threadgroup=(768, 1, 1),
            output_shapes=[shape, shape], output_dtypes=[bf, bf],
        )
        p, z = plain(inputs=[x, y, norm], grid=(768, t, 1), threadgroup=(768, 1, 1),
                     output_shapes=[shape, shape], output_dtypes=[bf, bf])
        assert mx.array_equal(p, x+y).item()
        assert mx.array_equal(z, mx.fast.rms_norm(x+y, norm, 1e-5)).item()
        expected = x + gate * y
        assert mx.array_equal(res, expected).item()
        assert mx.array_equal(h, scale * mx.fast.rms_norm(expected, norm, 1e-5) + shift).item()
        a = mx.random.normal((1, t, 12288)).astype(bf)
        out, = relu2(inputs=[a], grid=(3072, t, 1), threadgroup=(256, 1, 1),
                     output_shapes=[a.shape], output_dtypes=[bf])
        assert mx.array_equal(out, mx.square(mx.maximum(a, 0))).item()


def test_matvec():
    folder = KERNELS
    header = (folder.parents[2] / "kernels/qmm/rowqmv_header.metal").read_text()
    body = (folder / "matvec.metal").read_text()
    mx.random.seed(2026)
    for op, k, n in [(1, 3072, 256), (2, 256, 3072), (3, 3072, 12288),
                     (0, 3072, 14720), (0, 3072, 3072)]:
        qmv = mx.fast.metal_kernel(
            name=f"dory2_matvec_{op}", input_names=["x", "w", "scales", "biases", "side"],
            output_names=["y"], header=header,
            source=f"constexpr int K = {k}, OP = {op};\n" + body,
        )
        x = mx.random.normal((1, 1, k), dtype=mx.bfloat16)
        w = mx.quantize(mx.random.normal((n, k), dtype=mx.bfloat16), group_size=64, bits=8)
        side = mx.random.normal((1, n), dtype=mx.bfloat16) if op in (1, 2) else x
        y, = qmv(inputs=[x, *w, side], grid=(32, n, 1),
                 threadgroup=(32, 2, 1),
                 output_shapes=[(1, 1, n)], output_dtypes=[mx.bfloat16])
        expected = mx.quantized_matmul(x, *w, group_size=64, bits=8)
        if op == 1:
            expected = expected * side
        elif op == 2:
            expected = expected + side
        elif op == 3:
            expected = mx.square(mx.maximum(expected, 0))
        assert mx.array_equal(y, expected).item(), (op, k, n)


def test_sparse():
    sparse = kernel("sparse", "x w sb", "y")
    bf = mx.bfloat16
    mx.random.seed(99)
    w = mx.quantize(mx.random.normal((3072, 12288), dtype=bf), group_size=64, bits=8)
    words = mx.contiguous(w[0].reshape(24, 128, 3072).transpose(0, 2, 1))
    pairs = mx.stack([w[1].T, w[2].T], axis=-1)
    affine = mx.contiguous(pairs.reshape(192, 24, 128, 2).transpose(1, 0, 2, 3))
    x = mx.random.normal((1, 1, 12288), dtype=bf)
    for threshold in (-10, 0, 1.1, 1.6, 10):
        h = mx.where(x > threshold, x*x, mx.array(0, dtype=bf))
        y, = sparse(inputs=[h, words, affine], grid=(32, 3072, 1), threadgroup=(32, 32, 1),
                    output_shapes=[(1, 1, 3072)], output_dtypes=[bf])
        assert mx.array_equal(y, mx.quantized_matmul(h, *w, group_size=64, bits=8)).item()


def test_blend():
    blend = kernel("update", "state candidate logits sigtab alpha exit_gate", "updated")
    bf = mx.bfloat16
    table = mx.sigmoid(mx.arange(65536).astype(mx.uint16).view(bf))
    mx.random.seed(98)
    for rows in (1, 6, 1023):
        shape = (1, rows, 3072)
        x, h, logits = [mx.random.normal(shape, dtype=bf) for _ in range(3)]
        alpha, gate = [mx.random.normal((3072,), dtype=bf) for _ in range(2)]
        out, = blend(inputs=[x, h, logits, table, alpha, gate], grid=(3072, rows, 1),
                     threadgroup=(256, 1, 1), output_shapes=[shape], output_dtypes=[bf])
        updated = x + (mx.sigmoid(logits) * alpha) * (h - x)
        assert mx.array_equal(out, x + gate * (updated - x)).item()


def test_verify():
    verify = kernel("verify", "x w scales biases side", "y")
    bf = mx.bfloat16
    mx.random.seed(7)
    for op, k, n in [(1, 3072, 256), (2, 256, 3072), (3, 3072, 12288),
                     (0, 12288, 3072), (0, 3072, 14720), (0, 3072, 5120),
                     (0, 3072, 3072), (0, 3072, 131072)]:
        w = mx.quantize(mx.random.normal((n, k), dtype=bf), group_size=64, bits=8)
        x = mx.random.normal((1, 16, k), dtype=bf)
        side = mx.random.normal((1, 16 if op == 2 else 1, n), dtype=bf)
        ref = mx.concatenate([mx.quantized_matmul(x[:, i:i+1], *w, group_size=64,
                              bits=8) for i in range(16)], axis=1)
        if op == 1:
            ref = ref * side
        elif op == 2:
            ref = ref + side
        elif op == 3:
            ref = mx.square(mx.maximum(ref, 0))
        for rows in (2, 3, 5, 8, 11, 16):
            tile = min(8, rows + rows % 2)
            y, = verify(inputs=[x[:, :rows], *w, side], grid=(32*((rows+tile-1)//tile), n, 1),
                        threadgroup=(32, 2, 1), template=[("K", k), ("B", tile), ("OP", op)],
                        output_shapes=[(1, rows, n)], output_dtypes=[bf])
            assert mx.array_equal(y, ref[:, :rows]).item(), (op, k, n, rows)


if __name__ == "__main__":
    test_blend()
    test_sparse()
    test_verify()
    test_matvec()
    test_conditioning()
    test_gdp()
