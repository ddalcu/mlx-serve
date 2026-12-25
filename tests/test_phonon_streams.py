"""Check independent raw Phonon streams on an already running server with a local multilingual pack."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11234)
    parser.add_argument("--baseline-port", type=int)
    args = parser.parse_args()
    voices = ["NIWIOv5vTi5eRMj8", "6PWnV0Nq4wu7RVBT", "NbpkqMVS3CJeq2j8", "gDT1nz7Ie36ZhL-C"]
    lines = ["It was a beautiful morning and the sky was " + color + "." for color in ["blue", "green", "red", "yellow"]]

    def speak(port, i, stop=False, repeat=1, stream=True):
        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        body = dict(model="gradium/phonon-40m-multilingual", language="en", input=" ".join([lines[i]] * repeat), voice=voices[i],
                    seed=i+7, stream=stream, response_format="pcm")
        try:
            conn.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
            with conn.getresponse() as r:
                assert r.status == 200, r.read()
                frame = r.read(3840)
                first = perf_counter()
                assert len(frame) == 3840
                data = frame if stop else frame + r.read()
                return first, perf_counter(), data
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=12) as pool:
        reference = None
        for port in [args.baseline_port, args.port]:
            if port is None:
                continue
            serial = [speak(port, i)[2] for i in range(4)]
            if reference is not None:
                assert serial == reference, "serial PCM changed from baseline"
            reference = serial
            start = perf_counter()
            runs = list(pool.map(lambda i: speak(port, i), range(4)))
            print(port, "first and last PCM (ms)", [(round((a-start)*1000),round((b-start)*1000)) for a,b,_ in runs], flush=True)
            assert [r[2] for r in runs] == serial, "interleaving changed PCM"

            # All twelve callers should get a first frame before any finish.
            start = perf_counter()
            wave = list(pool.map(lambda i: speak(port, i % 4), range(12)))
            print(port, "twelve streams first and last PCM (ms)",
                  [(round((a-start)*1000), round((b-start)*1000)) for a, b, _ in wave], flush=True)
            assert [r[2] for r in wave] == serial * 3, "twelve-way interleaving changed PCM"
            if port == args.port:
                assert max(r[0] for r in wave) < min(r[1] for r in wave), "a caller waited for a whole sentence"

            # Reuse a freed slot while the longest of four streams is still talking.
            long = pool.submit(speak, port, 0, repeat=8)
            short = list(pool.map(lambda i: speak(port, i), range(1, 4)))
            assert [r[2] for r in short] == serial[1:]
            start = perf_counter()
            first, _, pcm = speak(port, 1)
            _, end, speech = long.result()
            print(port, "fifth stream first PCM (ms)", round((first-start)*1000),
                  "before long stream ended (ms)", round((end-first)*1000), flush=True)
            assert pcm == serial[1]
            if port == args.baseline_port:
                reference_long = speech
            if port == args.port:
                assert first < end, "a freed PCM slot stayed idle until the last speaker finished"
                # Buffered synthesis runs without GPU lookahead, including at text chunk boundaries.
                assert speech == speak(port, 0, repeat=8, stream=False)[2], "streaming changed long PCM"
                if args.baseline_port is not None:
                    assert speech == reference_long
                assert max(r[0] for r in runs) < min(r[1] for r in runs), "streams ran serially"
                jobs = [pool.submit(speak, port, i, i==1) for i in range(4)]
                for i, job in enumerate(jobs):
                    assert job.result()[2] == (serial[i][:3840] if i==1 else serial[i])
                assert speak(port, 1)[2] == serial[1]
                print("PCM parity, overlap, cancellation and reuse passed")

            # One lengthy utterance outlives three waves of short answers.
            # Even the third wave should be able to use otherwise idle slots.
            long = pool.submit(speak, port, 0, repeat=20)
            for _ in range(3):
                start = perf_counter()
                wave = list(pool.map(lambda i: speak(port, i % 4), range(6)))
                assert [r[2] for r in wave] == (serial * 2)[:6]
            last_join = max(r[0] for r in wave)
            _, end, speech = long.result()
            print(port, "third wave last join (ms)", round((last_join-start)*1000),
                  "before long stream ended (ms)", round((end-last_join)*1000), flush=True)
            if port == args.baseline_port:
                long_reference = speech
            if port == args.port:
                if args.baseline_port is not None:
                    assert speech == long_reference, "long speaker changed under sustained arrivals"
                assert last_join < end, "long speaker held idle slots after two waves"


if __name__ == "__main__":
    main()
