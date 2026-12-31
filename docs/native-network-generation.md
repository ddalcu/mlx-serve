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
   model** to follow chat again. For an attached first frame, choose a vision writer. It receives
   the picture along with your motion instructions. A text-only writer shows
   an error before sending the request.
5. Check **Disable audio** to request a silent clip, omit audio inputs and
   save the MP4 without an audio track. A backend may still synthesize sound
   internally. The checkbox persists across launches.

Results are saved on yinyang. A missing selected writer is reported rather than
silently sending the prompt to a different model. If chud requires an API key,
enter it for chud in yinyang's Cluster settings. If no network models appear,
check sharing on chud, discovery on yinyang, server restarts, the firewall and
whether the network blocks Bonjour. Neither Mac needs Thunderbolt clustering.

If Bonjour is unavailable, add chud as a provider using its reachable
base URL (for example, `http://chud.local:11234/v1`). The provider must
advertise image or video capabilities in `/v1/models`. If a provider and LAN
peer have the same name, chat and advertised provider media use the provider.
Otherwise an advertised LAN model handles media requests.
This avoids the chat-only provider error without renaming either connection.
Remote generation also leaves memory admission to chud, rather than warning
about the model fitting in yinyang's RAM. HEIC/TIFF keyframes are converted to
lossless PNG for upload; unreadable selected keyframes produce an error.

## Use a LoRA stored on the model host

Start the rebuilt server on chud with a dedicated directory of trusted adapters.
For example, with a folder containing `style.safetensors`, run

```bash
MLX_SERVE_LORA_DIR=/Users/chud/.mlx-serve/loras ./zig-out/bin/mlx-serve --serve --lan-share all --lan-name chud
```

This publishes the directory path in model listings and lets generation clients
use its direct .safetensors entries, including targets of links placed there.
Only share a folder controlled by the server operator. Leave the variable unset
to keep sharing off. Raw filesystem paths still require a local client.

On a supported Image or Video model, open **Style LoRAs → Add LoRA from model
host…**. Check the displayed directory and complete the URL, for example
`file:///Users/chud/.mlx-serve/loras/style.safetensors`. Click **Add** and adjust the scale.
The client never opens that file. A host that doesn't advertise a folder needs
the updated server and the setting above.
