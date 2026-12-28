"""Live Phonon comparison. Build ReleaseFast first. Only this test needs ptts and numpy.

    python tests/test_phonon_tts.py ~/.mlx-serve/models/gradium/phonon-31m-en
"""
import argparse
import base64
import http.client
import io
import json
from pathlib import Path
import subprocess
import time
import wave


def main():
    import numpy as np
    import ptts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--text", default="Hello, how are you today?")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--port", type=int, default=18361)
    args = parser.parse_args()
    pack = args.pack.resolve()
    ptts.set_num_threads(4)
    ref = ptts.TTS(str(pack), lang=args.lang, device="cpu", quant="f32")

    def request(**options):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=30)
        conn.connect()
        body = dict(model=pack.name, input=args.text, language=args.lang, temperature=0.0)
        body.update(options)
        conn.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
        return conn.getresponse()

    def measure(label, chunks):
        start = time.perf_counter()
        frames = []
        for frame in chunks:
            if not frames:
                first = time.perf_counter() - start
            assert len(frame) > 0
            frames.append(frame)
        elapsed = time.perf_counter() - start
        assert len(frames) > 1
        samples = np.concatenate(frames)
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) > 0.01
        print(f"{label} {len(frames[0])} initial samples  first {first*1000:.2f} ms  total {elapsed*1000:.2f} ms  "
              f"{len(samples)/24000/elapsed:.1f}x realtime  {len(samples)} samples", flush=True)
        return samples

    def raw(text):
        with request(input=text, stream=True, response_format="pcm") as res:
            assert res.status == 200 and res.chunked, (res.status, res.read()[:300])
            assert res.getheader("Content-Type") == "audio/pcm"
            while chunk := res.read(3840):
                assert len(chunk) == 3840
                yield np.frombuffer(chunk, dtype="<i2")

    def reference(text):
        for frame in ref.stream(text, temperature=0.0):
            yield np.asarray(frame, dtype=np.float32).ravel()

    def spectrum(waveform):
        frames = np.lib.stride_tricks.sliding_window_view(waveform, 1024)[::240]
        return np.abs(np.fft.rfft(frames * np.hanning(1024))).ravel()

    def similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    server = subprocess.Popen(["zig-out/bin/mlx-serve", "serve", "--host", "127.0.0.1",
                               "--port", str(args.port), "--model-dir", str(pack.parent)])
    try:
        for _ in range(100):
            assert server.poll() is None, "test server exited during startup"
            try:
                with request(input="", stream=True, response_format="pcm") as bad:
                    assert bad.status == 400
                    break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise TimeoutError("test server did not start")
        # Prime both paths with the same input before measuring warm generation.
        list(reference(args.text))
        list(raw(args.text))
        want = measure("Gradium CPU f32 (4 threads)", reference(args.text))
        got = measure("mlx-serve over HTTP", raw(args.text))
        n = min(len(want), len(got))
        a, b = want[:n].astype(float), got[:n] / 32767.0
        print(f"waveform cosine {similarity(a,b):.6f}  spectrum cosine {similarity(spectrum(a),spectrum(b)):.6f}")
        with request(stream=True) as res:
            assert res.status == 200 and "text/event-stream" in res.getheader("Content-Type")
            events = [json.loads(line[6:]) for line in res if line.startswith(b"data: {")]
        frames = [base64.b64decode(event["data"]) for event in events if event["type"] == "audio"]
        assert len(frames) > 1 and all(len(f) == 3840 for f in frames)
        assert b"".join(frames) == got.tobytes()
        complete = next(e for e in events if e["type"] == "complete")
        with wave.open(io.BytesIO(base64.b64decode(complete["data"]))) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
            assert wav.readframes(wav.getnframes()) == got.tobytes()
        with request() as wav:
            assert wav.read() == base64.b64decode(complete["data"])
        with request(response_format="pcm") as pcm:
            assert pcm.read() == got.tobytes()
        print("PCM, WAV and SSE audio match byte for byte")
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=15)


if __name__ == "__main__":
    main()
