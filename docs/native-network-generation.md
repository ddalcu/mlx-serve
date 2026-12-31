# Native app client and network model server

Run the MLX-Serve macOS app on both Macs. The client runs a small local server
for LAN discovery and forwarding; image, video and prompt-writing inference
runs on the Mac hosting the selected model. Model weights stay on that host.

## Build and run

On each Apple Silicon Mac (macOS 26.2+, Xcode 26.2+ with the Metal Toolchain),
check out this branch and build from the repository root:

```bash
git submodule update --init
FAST_DEV=1 APPLE_DEVELOPER_ID=- APPLE_TEAM_ID=- SKIP_NOTARIZE=1 bash app/build.sh
open app/MLX-Serve.app
```

The script stages the pinned Zig toolchain and libraries and builds both the
Swift app and its ReleaseFast server. Ad-hoc signing needs no Apple developer
account. See [building from source](building.md) for prerequisites and release builds.

## Configure chud as the model server

1. Download the image model, an image-to-video model, and any text models you
   want to use for prompt writing on chud.
2. Open Settings → Cluster. Under **Over your network**, enable **Share my
   models on this network**. Set **Shown to others as** to `chud`.
3. Share all models, or select the image, video and prompt-writing models you
   need. Restart the server to apply launch settings. Allow incoming network
   connections if macOS asks.

For a command-line host instead of chud's app, the equivalent is:

```bash
./zig-out/bin/mlx-serve --serve --lan-share all --lan-name chud
```

## Configure yinyang as the native client

1. Open Settings → Cluster and enable **Use models shared by other Macs**.
   Restart the server. Keep both Macs on a network that permits Bonjour
   discovery and direct connections between them.
2. In Create → Image, choose chud's image model from **On Your Network**,
   enter a prompt and generate. No image weights are needed on yinyang.
3. In Create → Video, choose chud's image-to-video model from **On Your
   Network**, attach a first-frame picture from yinyang, enter a motion prompt
   and generate. The picture is sent as bytes; chud needs no access to its path.
4. Click **Enhance…** beside either prompt. Use **Prompt writer** to select a
   text model, including a `model · chud` entry, then **Write** or **Try again**.
   The choice is remembered independently of the chat model. Select **Use chat
   model** to follow chat again. A vision model can also inspect the attached
   picture; a text-only model receives the text and the sheet explains that it
   could not see the picture.

Results are saved on yinyang. A missing selected writer is reported rather than
silently sending the prompt to a different model. If chud requires an API key,
enter it for chud in yinyang's Cluster settings. If no network models appear,
check sharing on chud, discovery on yinyang, server restarts, the firewall and
whether the network blocks Bonjour. Neither Mac needs Thunderbolt clustering.

If a text provider and LAN peer have the same name, chat requests keep using
that provider. Image and video requests use the advertised LAN model instead.
This avoids the chat-only provider error without renaming either connection.
Remote generation also leaves memory admission to chud, rather than warning
about the model fitting in yinyang's RAM. HEIC/TIFF keyframes are converted to
lossless PNG for upload; unreadable selected keyframes produce an error.
