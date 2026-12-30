# Avatar on macOS

Open **Create → 3D → Avatar**. Describe a person, choose **Add** next to **Reference photo**, or do both. Use a clear front view with the ears, chin and top of the head in frame. You can replace or remove the reference before generating.

- **Prompt only** generates a frontal portrait.
- **Photo only** uses the reference as the starting portrait. For a direct local fit without an image model, choose **1** view with **Auto** or **Original** hair.
- **Photo and prompt** uses a reference editor to apply the description to the photo before generating other angles.

Choose the number of views and hair style, select a compatible image model when needed, then click **Generate Avatar**. Each angle uses the same front portrait to keep the identity consistent. Three views add the left and right turns. The default seven include profiles, the back and the crown. **16 Ultra** adds nine expressions.

Use **Skin** to orbit the fitted head. Double-click to reset. **Compare** shows the front reference beside the model. **Clay** shows the geometry with optional wireframe and landmarks. Expand **Appearance**, **Expressions** or **Voice** to adjust or preview the result.

### Image generation and appearance

The default Qwen Image 2.1 Turbo 8-bit model generates the additional views at 1024 × 1280. Ming Image 0.2 Design 8-bit also supports reference editing. MOSS Image SFT 8-bit can create the initial portrait. For that model, choose one view and set Hair to Original, then switch to an editor for more angles.

**Hair** defaults to **Auto**. When creating from a prompt, Auto looks for explicit English scalp instructions such as “bald with a beard”, “silver buzz cut” or “long blonde hair”. Otherwise it estimates the style and color from the portrait. A manual style takes precedence. The estimate assumes a centered, evenly lit head and may miss very short or light hair. Pick a style to override it.

| Style | What it does |
|---|---|
| Auto | Uses prompt cues, a saved choice or the reference photo |
| Original | Uses the view set's photographed texture without adding fibers |
| Bald | Generates a clean scalp and leaves it bare |
| Buzz cut | Adds short, tapered scalp stubble |
| Short | Adds a shaped crop and swept fibers |
| Long | Fits simulated shoulder-length strands from the reference views |

For a clean scalp, the app saves the source as `reference.png`. Long also generates matching hair views in `hair/`. Including the original, Long uses 2, 6, 14 or 23 images for 1, 3, 7 or Ultra. A saved smile can replace one generated edit. New sets store the generated style and color in `hair.json`. Reopen with **Auto** to restore them. Use **Scalp hair** on a clean set to refit the same views without generating images. On older sets, Auto checks the original portrait before adding strands. If hair is already baked into your skin texture, add the front image as the reference photo and regenerate with **Bald** selected.

**Hair color** starts with the requested shade or From photo. Choose Blonde, Platinum, Brunette, Black, Auburn or Silver and adjust Highlights without generating another image. The Swift fit estimates pigment, part, temple direction, outline and wave from centered studio views. The Metal preview animates a layered, shoulder-length style with compliant length and bend constraints, weighted transparency and a light-space density grid. Unusual camera crops, backgrounds and inconsistent views may need a manual color choice. Individual locks are approximations. Strands can intersect the body on large turns.

The native preview adds eyelashes and brow fibers. **Facial hair** and **Facial hair color** control added stubble and beards separately. None hides added fibers. Any beard in the source photograph remains in the skin texture. **Gaussian skin detail** is experimental. It attaches small anisotropic patches to the moving triangles, using detail from the front photo. It requires no training. Skin lighting estimates the original irradiance and uses wrapped diffuse light, local color diffusion and photo gradients.

**16 Ultra** adds nine frontal photographs. The seven neutral angles fit the identity. Each additional face fit supplies an expression relative to the front. The **Expressions → Preset** menu previews the poses. If the input already has a visible gap between the lips, Ultra keeps the original as the smile reference and generates a relaxed front. With one smiling photo, **Relax mouth** closes the captured mouth. Visible teeth contribute color to the existing dental surfaces. Covered surfaces are estimates.

On single-face portraits, Vision aligns the lids, eye pivots and lips to the frontal reference when reliable landmarks are available. The renderer uses the two eyeballs, their corneal shells, both dental arches and the tongue from the v4 mesh. Lid movement and lip texture selection are independent. The oral shader uses captured enamel tint, and the ear shader blends profile and rear views. Speech approximates tongue contact from the current text and playback level. The app does not recover an individual dental scan or exact phoneme timing.

Use **Show in Finder** to locate the reference images in the app’s Images/Avatars folder. To reuse a set, choose its view count and hair setting, then **Open view folder**. Supply `front.png` for one view, add `l45.png` and `r45.png` for three, and add `l90.png`, `r90.png`, `back.png` and `top.png` for seven. For Ultra also include `smile.png`, `open.png`, `round.png`, `wide.png`, `blink.png`, `laugh.png`, `angry.png`, `surprise.png` and `sad.png`. Left and right refer to the direction the nose points in the image. Keep the whole head and neck in frame against a plain gray background with consistent lighting.

The preview uses the fitted v4 rig and Stella’s native Metal face vertex shader. The front and turned portraits contribute to a shared head shape. Rear and crown textures use the head outline for alignment. Generated views can change details such as ears or tattoos. Hidden surfaces use estimated skin where the photos provide no coverage.

### Talk to the avatar

Start the server with a chat model, generate or reopen an avatar, and expand **Voice**. Use **Speech to text** and **Text to speech** to choose installed models before starting voice. Chat default follows the existing conversation. An explicit transcription model sends text even to an audio-capable chat model. The overrides end when voice stops. **Talk to avatar** starts microphone input using the current chat. If there is no active chat, the app creates one. Voice uses that conversation’s agent, model and tool settings. **Interrupt** cuts off a reply and resumes listening. **End voice** disconnects. Leaving the editor ends a session started here.

The preview samples spoken audio during playback. The system voice supplies word ranges. Mouth shapes and expressions use the text and sound level, with approximate timing. This is a live preview. Exported meshes do not include the conversation, simulated hair motion or audio.

### Export

**Export GLB** writes a static mesh in metres. With a fitted portrait it includes the head shape and three embedded 4096 × 4096 textures for base color, tangent-space normals and metallic/roughness, even when the preview is set to Clay. Buzz cut and Short bake the scalp shading into the skin atlas. Long hair exports as static double-sided ribbons with the selected pigment. Gaussian detail, brow and lash fibers, and optional beard or stubble are preview-only. The full strand shading and simulation run in the native preview. Normals and roughness are estimated from image detail.

## Local pack

For the ad-hoc macOS development build, stage the existing Face Talk assets once. The first directory contains `tflite/glr_head_small` and `tflite/gmr_head`, each with a model and metadata. The second supplies the Apple Silicon LiteRT 2.5.0 library.

```sh
bash scripts/install-gnm.sh /path/to/v4_0 /path/to/ai_edge_litert /path/to/face-talk/public/stella/gnm.bin
```

The installer leaves an existing `~/.mlx-serve/gnm` untouched. The command checks both model hashes and the runtime hash before use. The GMR weight reader is specific to this exact v4 camera signature. No weights, rig, or LiteRT binaries are distributed here. A hardened distribution would need a properly signed runtime.

To enable identity fitting, skin and prompt creation, add the original v4 template and the compiled Stella face shader from your native Face Talk build. The installer checks the asset hashes and stages the neutral vertices, joints, UV coordinates and shader under `~/.mlx-serve/gnm/portrait`.

```sh
bash scripts/install-gnm-portrait.sh /path/to/v4_0/gnm_head.npz /path/to/face-talk/mac/build/Metal
```

## Portrait fitting and verification

The app runs `mlx-serve gnm-fit <pack> <width> <height>` as a local helper to keep the FP32 policy independent of chat inference. It accepts one tightly packed RGB24 image up to 8192 pixels per dimension and 16,777,216 pixels total. Its response starts with `GNP1` and contains 651 little-endian float32 values for identity (253), translation (3), expression (383) and four rotation vectors (12). Python is only needed for the Google reference test.

Check the fit against the pinned Google camera model and exercise the Metal pipeline with a frontal portrait. Set `GNM_PORTRAIT_OUTPUT` to an existing scratch directory to save the source, front and turned renders and a textured GLB. For a live prompt test, set `GNM_IMAGE_PORT` to a dedicated local test server and `GNM_IMAGE_MODEL` to the Qwen Image 2.1 Turbo 8-bit pack directory. That test generates a frontal portrait and reuses it as the reference for two turns. It loads and unloads the model.

```sh
python3 tests/test_gnm_identity.py zig-out/bin/mlx-serve portrait.png "$HOME/.mlx-serve/gnm"
GNM_PORTRAIT_SOURCE="$PWD/portrait.png" bash app/test.sh --filter GNMPortraitTests
```

Verify the one-, three- and seven-view reconstructions on a Mac with Metal. Set `GNM_HAIR=1` when the folder contains the generated haircut. Each output directory contains an exported GLB and three native preview renders.

```sh
GNM_SET=/path/to/views GNM_SET_OUTPUT=/path/to/results GNM_COUNTS=137 \
  bash app/test.sh --filter GNMViewTests.testViewSetToTexturedGLB
```

To exercise the Ultra fit, dental surfaces and long hair, supply a 16-image clean scalp folder. To render speech frames at 30 fps, also set `GNM_SPEECH_WAV` to a short mono speech clip and `GNM_SPEECH_TEXT` to its transcript.

```sh
GNM_ULTRA=/path/to/long GNM_SET_OUTPUT=/path/to/output \
  bash app/test.sh --filter GNMPerformanceTests
```
