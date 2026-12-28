[English](building.md) · [简体中文](zh-CN/building.md)

# Building from source

You only need this if you're hacking on mlx-serve. To just use it, grab [the app](https://github.com/ddalcu/mlx-serve/releases/latest) or `brew install mlx-serve`.

## Prerequisites

- macOS 26.2+ with Apple Silicon (M1/M2/M3/M4/M5) — the bundled MLX is built at deployment target 26.2 so the M5 neural-accelerator (NAX) kernels ship enabled
- Xcode 26.2+ with the Metal Toolchain component — mlx + mlx-c are pinned submodules compiled by `scripts/build-mlx.sh`, not brew packages, so the NAX kernels the brew bottle silently omits are included. Xcode 26 ships the Metal compiler as a separate download, so if `xcrun -sdk macosx metal --version` fails, run `xcodebuild -downloadComponent MetalToolchain` first
- cmake: `brew bundle install --file=Brewfile` from the repo root. cmake builds the mlx submodules
- [Zig 0.17](https://ziglang.org/download/) — staged automatically by `./scripts/fetch-zig.sh` into `.zig-toolchain/`

## App + server

One script builds everything:

```bash
git clone --recurse-submodules https://github.com/ddalcu/mlx-serve && cd mlx-serve
brew bundle install --file=Brewfile
./app/build.sh
open "app/MLX-Serve.app"
```

`app/build.sh` snaps the pinned submodules back to their commits, stages llama.cpp and Zig, builds mlx + mlx-c with NAX kernels asserted, compiles the Swift app and the Zig server, then bundles and signs. With no signing identity in the environment it signs ad-hoc and skips notarization, so no Apple developer account is needed. Releases are cut by `.github/workflows/release.yml`.

## Server only

```bash
git submodule update --init                          # mlx, mlx-c and the absorbed libraries
./scripts/fetch-zig.sh                               # stages the pinned Zig at .zig-toolchain/
export PATH="$PWD/.zig-toolchain:$PATH"
./scripts/fetch-llama.sh && ./scripts/build-mlx.sh   # once, and again on a pin bump
zig build -Doptimize=ReleaseFast                     # always ReleaseFast; Debug is 2-4x slower
```

For benchmark runs, `GET /props` exposes the same revision as `./zig-out/bin/mlx-serve --version` and the startup log.
For example, `mlx-serve 26.12.6 (source 123456abcdef) (fast)` reports `123456abcdef` in `settings.revision`.
The revision gets `-dirty` for tracked edits or `-unknown` if Git cannot check for edits.

A direct Zig build uses the nearest reachable release tag (`vYY.M.N`). A shallow checkout without a reachable
tag falls back to `app/Info.plist`, which can lag behind the latest release. A source archive without Git metadata
shows `(source)`. An explicit `-Dversion=<version>` takes precedence and omits the source label. Both cases omit `settings.revision`.

### Incremental builds on macOS

Run `zig build check` for a type check of the server and tests without LLVM code generation.
Use `zig build -Doptimize=ReleaseFast --summary all` for a runnable server.
Look for `success` beside a compiled object and `cached` beside reused ones.

macOS builds the host, MLX engine, engine modules and plugin groups separately by default.
Zig rebuilds every object that imports a changed file, including through a test block.
Keep the build flags and cache directory the same between runs.
`-Dunit-groups=N` caps plugin groups. The default selects up to eight groups, or twelve on Macs with at least 12 cores and 48 GiB of RAM.
Use `-Dunits=false` to compare with a single compilation unit.

## Linux and Windows (NVIDIA)

Every release attaches `mlx-serve-linux-x64-cuda13.tar.gz` (RTX 20 to 50 series) and `mlx-serve-linux-arm64-cuda13.tar.gz` (GH200, Jetson Thor, DGX Spark). They need an NVIDIA driver 580 or newer, the CUDA 13 toolkit, cuDNN 9, OpenBLAS/LAPACKE and the Avahi dns_sd compat library. Unpack into an empty folder (the tarball has no top-level directory) and run `zig-out/bin/mlx-serve`; it finds its libraries next to itself.

To build on Linux, run `./scripts/build-linux.sh` from a fresh checkout. On Windows, `powershell -File scripts\build-windows.ps1` builds `mlx-serve.exe` into `dist\mlx-serve-windows-x64.zip`; it needs the Visual Studio 2022 C++ tools, CMake, Ninja, Git, the CUDA 13.0 toolkit and cuDNN 9, and running it needs an NVIDIA driver with CUDA 13 and cuDNN 9. Kernels, per-device defaults and memory: [CUDA.md](CUDA.md).

## Hermetic tests (Linux too)

The per-step preview encoder (`src/sdk/media/preview.zig` + `src/sdk/media/jpeg.zig` + `src/sdk/media/latent_rgb.zig`) links no MLX, so any machine, a Linux Cloud Agent included, can build and run it with no GPU:

```bash
./scripts/fetch-zig.sh
export PATH="$PWD/.zig-toolchain:$PATH"
zig build preview-test
```

The same step exists on a Mac and builds the same hermetic artifact, but it is **not** a way to build without a staged mlx: `verifyBrewDeps` and `verifyMlxStage` run at configure time for every step, so `lib/mlx/` must already be built. On a Mac `zig build test` also compiles those files as part of the full suite.
