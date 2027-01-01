# Swift macOS app (MLX Core)

Rules for `app/`. The stories behind them: `../docs/gotchas/app.md`; service contracts: `../docs/reference.md`; repo policy: root `../AGENTS.md`. One bullet is one rule, at most 360 characters: the trap, the answer, the guard.

## Build

- **Ship only through `bash app/build.sh`**: it signs, sets entitlements and builds BOTH bundle binaries (MLXCore, mlx-serve). A stale sibling is the classic "still doesn't work".
- **`FAST_DEV=1 bash app/build.sh` is the iteration build**: debug Swift, bundle updated in place, stops at a signed .app. The engine stays ReleaseFast unless `ZIG_DEBUG=1` (Zig crashes only, 2-4x slower). If it acts strangely, delete `app/MLX-Serve.app`. Guard: `tests/test_release_workflow_gates.sh`.
- No signing identity: `APPLE_DEVELOPER_ID='-' APPLE_TEAM_ID='-' SKIP_NOTARIZE=1 bash app/build.sh`. Swift only: `cd app && swift build -c release`.
- Never force a global Swift language mode through SwiftPM (the app is in Swift 5 mode, dependencies pick their own). swift-sdk stays >= 0.12.1: 0.10.x fails in the MAS Xcode project.
- **A source build reports the release its code is** (`scripts/dev-version.sh`) and runs the checkout's `zig-out/bin/mlx-serve`: a wrong version or path fails every plugin install from source. Guards: `tests/test_dev_version.sh`, `ServerBinaryPathTests`.
- **The bundle's version is stamped from the release being cut**, after the copy and before `codesign`, never taken from the committed plist: unstamped, the updater nagged forever. CalVer's time zone is pinned in release.yml and build.sh together.
- **A Finder-copied asset carries `com.apple.FinderInfo` and codesign refuses the whole bundle**, blaming the binary. Guard: `tests/test_resource_xattrs.sh`.
- **`Resources/guest/vz-agent` ships in every bundle variant**: build.sh and release.yml both stage it and fail without it. `com.apple.security.virtualization` goes in both signing branches.
- `swift build` binaries and xctest cannot boot VMs; the live check is `SANDBOX_SMOKE=1 <MLXCore binary>`.

## Where things live

- **Turns**: `ChatTurnEngine` (one turn per session, `TurnLedger`), `AgentEngine` (history, dispatch, retries), `AgentPrompt` (system prompt, tool JSON, `SkillManager`), `ToolExecutor` (handlers).
- **On disk** (`~/.mlx-serve/`): chats, sidebar and terminals in `mlx-serve.db` (`ChatStore`, `SidebarStore`), `attachments/` (`AttachmentStore`), `agents/index.json` (`AgentStore`), `usage.db` (`UsageStore`), `model-settings.json` (the server's file).
- **Server**: `ServerManager` (process, resident models), `APIClient` (HTTP, SSE), `ServerOptions` (launch flags, `toCLIArgs`), `AgentBudget` (agent CLI budgets as the server serves them, never derived).
- **Benchmarks** (`BenchmarkRunner`) read the server's `timings`, never a client stopwatch, put a nonce at the FRONT of the prompt, and target `server.residentChatModel`. Headless: `MLXCore bench`.

### One door each

A second copy of any of these is how it broke before.

| Need | Use |
|---|---|
| Settings for a turn, on any surface | `AgentResolution.resolve(agent:defaults:)`, then `TurnConfig.from` |
| Model id for a chat request | `server.chatRequestModelId(selectedPath:)`; to display, `server.chatModelInfo`; never `modelInfo` (it can be a media model) |
| Apply a picked chat model | `AppState.applyChatModelPick` |
| Start button | `AppState.startServer(loadingSelection:)` |
| Show a pane, the picker, a terminal | `AppState.showModels` / `showTasks` / `showSettings` / `showCreate`, `showModelPalette()`, `startTerminal(agentId:)` |
| Present a window or panel | `AppActivation` (goes `.regular` first, or it opens half focused); file pickers `OpenPanel.make()` (shows hidden files) |
| Read an environment variable | `LoginShellEnv`: a Finder-launched app has no shell environment |
| Hub URL and token | `DownloadManager.hubBase()`, `hfHeaders(for:)`; never a literal `huggingface.co` |
| Download a file | `DownloadManager.download` / `downloadGguf`, on `DownloadSession.shared` |
| Default agent workspace | `AppState.setDefaultAgentWorkspace` |
| Video player, pictures | `AVPlayerViewRepresentable` (SwiftUI's `VideoPlayer` crashes), `MediaImage.load` (downsampled off-main) |

## Server process and settings

- **The process that spawned a child kills it, on `willTerminateNotification`** (`ServerManager.init`): `deinit` never runs at app exit. `queue: nil` keeps delivery synchronous; `.main` may never get its turn. Guard: `ServerQuitTeardownTests`.
- **`kill`, a closed terminal and ^C quit like Cmd-Q** (`QuitSignals`). AppKit refuses `terminate` while a sheet is open, so it then posts `willTerminate` itself. Guard: `QuitSignalsTests`.
- **"Keep running on Cmd-Q" redirects the menu item** (`QuitCommand`), never `applicationShouldTerminate`: a cancel there also swallows the tray's Quit, updates and logout.
- **A crash restart is `CrashRestartPolicy`'s answer**: only a server that was `.running` comes back; a failed load or a memory failure would recur at once.
- **`ServerOptions` defaults mirror the Zig defaults**: change both and the `toCLIArgs` guard together; memory-critical caps are always emitted. `enableMetrics` is ON on purpose. Guard: `testDefaultLaunchOmitsAllMatchDefaultFlags`.
- **A flag the app cannot emit does not exist**: there is no passthrough. A new field needs its `toCLIArgs` arm and its `SettingsReset` section; prefer a slider to typed text, since the server exits on a value it cannot parse.
- **Changing a persisted default does nothing for existing users**: the decoder restores the stored value. Ship a migration, or pin the value (the sandbox image is pinned). `UserDefaults.bool` reads false for a key nobody set.
- **A hand-written tolerant decoder must list EVERY key**: one it forgets resets on each launch, with no error.
- **The server starts headless with the app; loading a model is a separate setting** (`StartupModelChoice`). Automatic selection repair only updates the saved pick, never starts or loads. Guards: `StartupModelChoiceTests`, `ModelSelectionReconcileTests`.
- **A model switch is a hot switch** (`AppState.modelSwitchAction`): `/v1/load-model` with the ABSOLUTE path (a basename 404s) and `"default": true`, else the old model stays the default. Restart only mid-boot or as the fallback.
- **Per-model settings apply by unload + load** (`ModelSettingsSheet`), never a restart, and `ServerOptions` has no per-model field. Read the server's advertised `context_length` first (`effectiveContextLength`).
- **A poll stores its reading only when it moved** (`noteLoadProgress`): `@Published` announces equal values too, and every view redraws. Gauges sample only while visible (`WindowVisibility`; `onDisappear` never fires for a covered window).
- **`/metrics.json` counters restart with the server** (`UsageLedger`): the first look is a baseline, and a counter that fell counts whole. `UsageTracker` is the one reader, through `APIClient.pollSession`: `session` waits forever on a closed port.
- **A pipe's `readabilityHandler` clears itself on empty data (EOF)**: left installed it burns a core for as long as the `Process` lives. Guard: `ProcessCaptureTests`.

## Models and downloads

- **The hub cache root follows `huggingface_hub`'s order** (`HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache`), and a configured root that is not on disk is nil, never the default. Guard: `HuggingFaceRootTests`.
- **A chunked `.partial` is sparse, so its size is not the resume point** (`ChunkedFileDownloader`): progress lives in the `.partial.parts` sidecar, written AFTER the bytes land, and the two are moved and removed together. A file is done only when banked bytes equal its size. Guard: `ChunkedDownloadTests`.
- **A download has one progress fraction, the whole transfer** (`DownloadState.progress`). The model pill's bar is only for the model this chat waits on (`ChatModelPill.chatDownload`).
- **A folder that cannot load is listed as broken** (`ModelDefect`): never dropped, never pickable, always deletable. Guards: `ModelDefectTests`, `DefectDeletionTests`.
- **`holdsWeightLayout` is the one test for "a model is here"**: some packs have no root JSON at all, only a `transformer/` with real `.safetensors`.
- **Another tool's model folder is added in two places**: `ModelRoots.scanRoots` (what the server scans) and `DownloadManager` (what the picker lists), with its own `LocalModelSource` case. Only a tool's canonical folder qualifies (`ToolModelRoots`).
- **Deleting a model that another tool owns names its path**, and its trash is armed by a lock button first (`ModelRowActions`).
- **An MLX repo can hold one model per quant subfolder** (`MlxVariantScan`): each downloads to its own `<org>/<repo>-<folder>`, never nested, because discovery walks exactly two levels.
- **A community media pack gets a Download button only once its file tree shows the family's ready markers** (`mediaStructureVerified`). Cancel with `cancelBundle`; finish with `server.rescanModels()`. Guard: `CustomMediaRepoTests`.
- **A file added to a pack later is never a ready marker** (it would offer the whole pack again): fetch it on demand INTO the pack's resolved folder (`TurboLoraFetch`, `CoverWeightsFetch`); anywhere else makes a fragment that reads as a broken model.
- **"Is this voice here?" is its bundle's ready markers** (`VoiceCloneMenuModel.bundleOnDisk`), never `config.json`, which lands early in the download.
- **HF's `safetensors.parameters` counts logical elements**: size a quantized repo by the bit width in its id (`HFModel.estimateWeightBytes`).
- **A new arch goes on both `model_type` lists in one commit**, spelled as checkpoints ship it: Zig `supported_model_types` and Swift `HFModels.supportedModelTypes`. An empty `vision_config` is not a vision tower. Guard: `SupportedModelTypeSyncTests`.
- **Drafters live in `~/.mlx-serve/drafters/`, outside every model root** (discovery would read them as chat models), and are set per model (`DrafterSocket`), never as a launch flag.
- **One list recommends models** (`RecommendedModelPick.tiers`). "Fits" means `SystemMemoryInfo.usableBytes`, what the GPU can get, never physical RAM. Guards: `RecommendedModelsTests`, `RAMFitnessTests`.
- **The model pill names what the NEXT message goes to** (`ChatModelSelection.pillState`). A hot switch leaves `server.status` at `.running`, so loading reads from `AppState.loadingModelPath`; an HF-cache model's registry id is a commit hash, so show our label.
- **A LAN or custom model adopts its family's local preset** (`LanPick.base(of:)`, `CustomMediaModels`): the preset shapes the request, and a blanket fallback sent H3 sizes it cannot render.
- **Plugin install** (`PluginManager`) takes only `scripts/build.sh` from the plugins repo, builds against the RUNNING release's kit, and installs with our own `mlx-serve plugin install --yes`. Catalog titles, icons and links are untrusted input. Guards: `PluginCatalogTests`, `PluginListingTests`.

## Turns, tools and history

- **A request that ends on a tool result is sent as it stands**: a "Continue..." in the user's voice pushed every chat into summary mode. Guard: `ToolRoundHistoryTests`.
- **Our own notices never enter the history**: truncation is data on the message (`ChatMessage.truncationNotice`), a failure is its own row (`ChatErrorNotice`). A model that reads them back imitates them. An unknown failure shows the server's words, never a guessed diagnosis.
- **`finish_reason: "length"` has two causes** (`TruncationNotice.Cause`): a token cap may continue the turn, a repetition loop ends it, or the model reads its own loop and resumes it. Guard: `TruncationNoticeTests`.
- **Reasoning round-trips**: both history builders send `reasoning_content`, and the token budget bills it. History images ride every turn; Gemma's `x-mlx-pixels` only the latest. Guards: `ReasoningHistoryRoundTripTests`, `AgentHistoryImagesTests`.
- **A superseded or cancelled turn writes nothing** (`TurnLedger` cleanup token): a cancelled stream ENDS rather than throws, so check for Stop after every wait (stream, approval, tool, MCP start). Per-turn budgets key on the token. Guard: `MultiTurnEngineTests`.
- **Read a server stream with `bytes.sseLines`, never `bytes.lines`**, which also splits on U+2028/2029/U+0085; our JSON carries those raw.
- **A callback's deadline is `firstResult(within:)`, never a task group**: a group waits for every child, even a stuck one.
- **Whatever removes a session calls `chatEngine.stopIfOrphaned()`**, else an invisible turn runs on. Guard: `OrphanedTurnTests`.
- **`ChatDetailView` is reused across tabs**: per-chat state is keyed by session id and synced in `.onAppear` AND `.onChange(of: sessionId)`. Guard: `PerSessionUIStateTests`.
- **State for a message that does not exist yet is held, never written to `messages.last`** (`AppState.pendingRevisionSeed`): the agent loop appends its replies later. It lands at the turn's exit (`finishRevisions`). Continue extends the version shown; Regenerate adds one.
- **A chat may be cut only at `ChatTurn.isBoundary`** (delete, branch): never between a tool call and its results. A branch copies the settings, not the folder grant or the task link. Guards: `ChatTurnTests`, `ChatForkTests`.
- **Hiding a tool is not enough, dispatch refuses it too** (`disallowedToolRefusal`, `mcpEnabled`, `dispatchTools`): models re-call tools from history. Switching Tools off revokes them mid-turn (`TurnLedger.revokeTools`). Guard: `AgentCapabilityGateTests`.
- **Every tool has an `AgentToolKind` case and a group**, else it cannot be gated or reached. Renaming one needs `Agent.renamedTools`: the decoder drops names it does not know.
- **A chat's tool switches subtract from what the agent allows**, inside the resolver (`AppDefaultsSnapshot.disabledTools`), never at a turn site.
- **A file tool needs a working folder in every mode** (`resolveAndConfine`) and asks `FileToolSandboxGate` first; a new one gets a case in `FileToolSandboxGateTests`.
- **An error sent back to a model names the missing key against the keys it sent**, with a real example, never an empty one. Only the loop, which knows `maxTokensHit`, may say "cut off". A flag beside a long text value is typed boolean. Guards: `EditFileRecoveryTests`, `AgentWriteFileRecoveryTests`.
- **Fix model-output bugs from the captured bytes** (`mlx-serve.db`, `last-agent-request.json`), never a made-up analogue.
- **Tool-call `arguments` is a JSON string**, not a nested object. A tool card is built from `SerializedToolCall`, results paired by index. Background handles restart at `bg1` each launch. Guards: `ToolCallDisplayTests`, `ProcessCardControlsTests`.
- **The chat's `generate_*` tools run one job per user turn, at preview settings** (`MediaTurnBudget`, `MediaChatDefaults`): every number is clamped in `MediaToolArgs`, an unknown music value is omitted, and a refusal starts with "NOT GENERATED" or a small model claims success.
- **A web source is shown only when the result carries an http(s) URL** (`WebSourceExtractor`): never invent a citation.
- **Attachments are files, and the history carries paths** (`AttachmentStore`): keep the original bytes only for formats the SERVER decodes (PNG, JPEG, GIF, WebP) and re-encode the rest, or the picture silently leaves the prompt. The extension names the stored bytes.
- **Attachment files are written on send, and only deleting a chat or a message removes them**, minus what a branch still names. `truncateMessages` never does: Regenerate reuses them. Guard: `AttachmentStoreTests`.
- **`ChatStore` saves only the difference**: the key is `(session_id, id)`, an edit is an `UPDATE` (a replaced row sorts last), a row that does not decode stays on disk. A new `ChatSession` field needs a column or a place in `keysWithoutColumn`. Guard: `ChatStoreTests`.
- **`TaskRun.summary` is a 280-character label**: full results come from `fullLastAssistantText`, and Telegram splits at 4096.
- **Built-in skills are seeded per file** (`SkillManager.builtinSkills`, the `.seeded` ledger), so new ones reach old installs and deleted ones stay deleted. Keep triggers narrow: a false hit injects the whole body.

## Agents and voice

- **With no agent, a turn behaves exactly as before agents existed** (`AgentResolutionTests`). The tool loop and plain chat have different default temperatures, so carry the agent's raw override, never a decided number.
- **A session's agent is set when the session is created** (`AppState.startChat(withAgent:)`) and never changes. Editing the agent applies live. A control the agent decides shows its value and says so (`ChatModeToggles.resolve`). Guard: `ComposerModeControlTests`.
- **A voice turn goes to that agent's own thread** (`AppState.sessionForAgent`), which becomes the active chat; task and Telegram sessions are never adopted. Guard: `AgentSessionThreadTests`.
- **A persona REPLACES the system prompt, all but its grounding** (`composeSystemPrompt`), and voice guidance, which comes last, must not claim an identity: either one overrode who the agent is. Guards: `AgentTurnConfigTests`, `VoicePromptTests`.
- **An agent's model is never downloaded implicitly**, and a spoken switch that cannot happen is declined out loud (`AgentModelSwitch`).
- **An agent switch remounts the sandbox but never writes the global default workspace** (`AgentWorkspaceSwitch`).
- **`AgentWriter.parse` and `fallbackDraft` stay byte-identical to the iPhone's**; Mac-only changes go in `AgentComposer.draftAgent`.
- **The speaking voice is re-read per utterance** (`ActiveAgentVoice`, then Settings), and an agent's `.system` must win over a global clone. Resolve the clone model against what is on DISK, or every sentence falls back silently. Guard: `VoiceCloneModelResolutionTests`.
- **Voice clips are a library** (`VoiceClipLibrary`): an upload never overwrites another. Snapshot the listing per appearance, not per render.
- **The chat window's voice and the tray's are two controllers** (`chatVoice`, `voice`), and chat voice is bound to one session (`boundSessionId`), never the active tab. Guard: `VoiceModeControllerTests`.
- **Wake phrases are matched longest first** and collisions refused when saved (`WakeWord`); the phrase follows the active agent.
- **No audio graph at launch**: build it on first use, or macOS asks for the microphone as the app opens. The speech threshold follows the room's noise floor, never a fixed level.
- **A test that builds a `VoiceModeController` injects fakes for its sounds** (`loadingCue:`, `chime:`): the real engine aborts the test process on a Mac with speakers.

## Create panes and media

- **A preset DECLARES what its backend can do** (`supportsLoRA`, `supportsReferences`, `stepsAreFixed`, `Model3DFamily`), and the capability gates the request FIELDS as well as the controls: picked files outlive a preset switch, and one stray field is a 400.
- **A quality floor is a note under the control, not a range limit** (`testedStepsFloor`): few-step LoRAs need the low end. Only the unattended chat path clamps to it. Guard: `H3ReachableRangeTests`.
- **`ResolutionGrid` mirrors the server**: image sizes round UP to the grid, video sizes to the nearest since the server refuses an off-grid canvas, and out of range disables Generate. `ResolutionOption.custom` carries -1, so read `concreteResolution`. Guard: `CustomResolutionTests`.
- **An edit defaults to the source picture's size** (`ResolutionOption.matchSource`, which omits `size`).
- **A pane unmounts on navigation, so a field outside its settings blob is lost** (`stickySnapshot`, saved by one `onChange`). Guard: `MediaGenSettingsTests` round-trips every field.
- **Prompt help follows the backend** (`VideoModelPreset.promptFormat`, `MusicPrompt.builtinStyles(for:)`): H3 wants a labelled document, LTX prose. Template text is the model's own published wording, verbatim, listed only where we tried it.
- **A model that draws text gets a layout with every string quoted** (`rendersDenseText`), and Enhance never describes how a named subject looks: the chat model's wrong detail wins over the image model. Guard: `PromptRewriterTests`.
- **The pane shows the mode the request will RUN** (`effectiveMode`, `effectiveFast`), which can differ from the stored one: audio-to-video goes two-stage, Turbo turns the fast recipe off. The Quality switcher reads the values (`VideoQualityMatch`).
- **`AudioModelPreset.all` holds only models that clone**; Kokoro answers `ref_audio` with a 400, so voice code names `.kokoro82M` directly.
- **Every generation shows a meter**, indeterminate when the engine reports no total, with elapsed time from `TimelineView(.periodic)`. A chat job (`generateForAgent`) never touches its pane's state.
- **Feed `AVAssetWriter`'s whole audio track before the frame loop**, or it deadlocks at real sizes only. A dropped frame fails the mux and deletes the file, never a `continue`.
- **A Finder drag is `.fileURL` and nothing else**: register that and check the type in `validateDrop` (`MediaDropValidation`). A drag we cannot read is accepted, not refused. Guard: `MediaDropTests`.

## Sandbox, terminals, MCP, browser

- **Sandbox text is CRLF** and Swift sees `"\r\n"` as ONE character: normalize before collapsing `\r`, split with `\.isNewline`. The port forwarder binds 127.0.0.1 and ::1.
- **What is placed at spawn is respawned when the setting changes**: MCP servers on a sandbox toggle (`placementChanged`), the share on a workspace change (`noteWorkspaceChanged`). A Settings pick restarts live sessions; a chat-tab pick declines while one is pinned.
- **Agent CLIs in the guest run over ssh** (`SandboxSSH`): our own keys, `known_hosts` reset per boot, port 22 left out of the general forwarder. Agent config mirrors what the CLI's own setup SAVES, not its docs. Guard: `SandboxAgentRegistryTests`.
- **A terminal session belongs to `TerminalSessionStore`, never to a view**: `dismantleNSView` must not terminate it, or closing a window kills it. Host shell scripts `exec` their shell, else the row closes on open. Guard: `TerminalSessionListTests`.
- **An abandoned MCP connect must call `client.disconnect()`**: losing the race does not stop it, and each one spins a thread forever. Guard: `MCPConnectLeakTests`.
- **The MCP marketplace writes over the stored entry**: hand-edited `command`, `env` and tokens survive, and an input writes only when it changed. Guard: `MCPTests`.
- **`BrowserManager` owns the one navigation delegate** and mirrors url and title by KVO; pages read a zero `outerWidth` (flagged as headless) unless `WindowFrameUIDelegate` answers. Guard: `BrowserHostWindowTests`.

## SwiftUI and AppKit traps

- **An environment object is read where the view is INSTALLED**: a pane moved to another window, or shown in a sheet, needs its objects injected there, and `SomeView().subview` never gets any. The crash comes at first render, with no compile error. Guard: `SheetEnvironmentAuditTests`.
- **Panes are modes of the ONE chat window** (`ChatWorkspace`), not scenes: `openWindow(id:)` on an unknown id does nothing, silently.
- **Two sheets on one window is one sheet and one nobody sees**, and an ancestor's `.alert(item:)` shadows a descendant's. A blocking sheet needs a real way out: AppKit will not close a window that holds one.
- **A `ForEach($rows)` action that removes a row captures its id first**: reading the binding afterwards traps or hits the next row. A lazy row's identity is its data id, never its index.
- **Real sibling Buttons, never a parent `.onTapGesture` around them**: the child clicks die silently. A `DisclosureGroup` toggles only on its chevron.
- **A control's hit area is its button, not its fill or clip**: put padding, height and `contentShape` on the button; `.clipShape` clips drawing only. A `.bordered` control keeps its own height, so draw two controls that must match, and measure them, don't eyeball.
- **`.frame(maxWidth:)` without `alignment:` centres.** An overlay is proposed the size of what it covers, so size it explicitly.
- **A menu shortcut outranks the focused field** (`performKeyEquivalent`), so one on an editing chord routes the key back (`ChatDeleteShortcut`). A focused `NSTextField` is really its `NSTextView` field editor. Interface shortcuts carry Cmd: a bare Ctrl-C belongs to the terminal.
- **`.buttonStyle(.plain)` rows never take focus**: selecting one resigns the composer (`KeyboardFocus.resignTextEditor`), and a text view takes focus on the EDGE of `isFocused`, never on every update. Guard: `KeyboardFocusTests`.
- **A key handler keeps the input it was registered with**: `.id(input)` the shortcut button, re-register an `NSEvent` monitor on change.
- **Never write scroll state synchronously from a scroll-geometry callback**: it runs inside the layout flush, and AppKit throws. Go through `ChatDetailView.applyScroll`.
- **A `.global` frame is not republished when a view only moves** (full screen): measure in one named coordinate space. `onGeometryChange` returns the answer (a Bool, an Int), never the raw size.
- **No system call, file stat or picture decode from a `body` or `init`**: both re-run per streamed batch. Hold the answer (`HeldValue`). The `App` struct holds `AppState` and never observes it.
- **Continuous motion is a Core Animation layer or a `LiveCanvas`**: `repeatForever` and `TimelineView(.animation)` re-render the whole window every frame.
- **A container stores its `@ViewBuilder` content built, not as a closure**: SwiftUI cannot see a closure change and keeps the old content.
- **Hide a toolbar's material, never the bar** (`.toolbarBackground(.hidden)`): the traffic lights live in it. Changing content never goes in a `ToolbarItem`, which cannot re-measure; new chat controls go in the composer row.
- **`.background(.regularMaterial)` fills the safe areas**: pass `ignoresSafeAreaEdges: []`. Frost comes from `scrollEdgeEffectStyle`; a hand-drawn band swallows clicks.
- **A popover or menu over the composer takes its focus**: the slash menu (`SlashSkillMenu`) is an overlay and hover cards (`HoverCard`) are a window that can never be key. Opening a menu sends no hover exit.
- **An icon-only button takes `.hoverCard`, not `.help`**: it shows the card and gives VoiceOver the label and hint. Outside the chat's own reply buttons, bare Close, Copy, Play, Pause and Stop take `.plainLabel`, as does a `ToolbarItem` button, where the hover anchor may never be placed. A click that deletes or stops something has a `warning`.
- **An IME composition owns the composer until it commits**: a recovered steering note waits. Guards: `SteeringNotesTests`, `ComposerMarkedTextTests`.
- **Every resizable scene is `.windowManagerRole(.principal)`**, or the menu-bar app's windows cannot go full screen.
- **One huge view expression can take the type-checker ten minutes**: when a build time jumps, split the last view you wrote.
- **A redesign drops controls quietly**: test that an action is reachable at all, not where it sits (`AgentsPanelTests`). Never draw a control that does nothing when clicked.

## Transcript, text and look

- **The transcript is a plain `VStack`, never lazy**: a lazy stack's height is an estimate and scrolls aimed at it land on nothing. A chat opens on its last `TranscriptWindow.rowLimit` rows, at the end by LAYOUT (`defaultScrollAnchor`), never by a jump.
- **Content that resizes above the reader keeps their place** (`rowWillResize`, `rowDidResize`). Guard: `ChatScrollTests`.
- **Transcript rows are `Equatable`**: a new input joins `MessageBubble`'s `==`. Whatever is baked into rendered text (theme, size, density) joins the render cache key (`MarkdownText.attributedString`).
- **Model and user text is `Text(verbatim:)`, never `L10n.text`**; while it streams it is one view per line (`StreamingLines`), selectable only once it stops.
- **The markdown renderer is our own** (`MarkdownText.parseBlocks`): a block it does not name becomes a paragraph. List depth comes from a stack of indents, not a count of spaces. Guards: `MarkdownListTests`, `MarkdownBlockStylingTests`.
- **Text tables ignore paragraph spacing and indents**: air is a cell `.margin` or `.padding`. Row rules are `.maxY` only, or they double.
- **Inline code is found by `inlinePresentationIntent`, not the font**, and its ground is drawn per line fragment. Guard: `InlineCodeGroundTests`.
- **Code blocks are their own views; prose between them stays one text view**, or drag selection breaks at every heading. Lexer spans are UTF-16. An unknown language gets no colour. Guards: `SyntaxHighlighterTests`, `CodeBlockFoldTests`.
- **LaTeX renders only in assistant Markdown**: invalid or unfinished input stays literal, and copy restores the delimiters. Guard: `LaTeXSegmenterTests`.
- **Only the user's turn is a bubble**; the reply is the column, whose width is one setting (`ChatMetrics.proseWidth`). Footer actions are always visible and never move.
- **The context readout may pass 100%**; only its bar is clamped. After a rejected request, its own counts win. Guard: `ContextWindowStatsTests`.
- **Text takes a role or a step, never a point size** (`.font(.app(.body))`, `AppType`): macOS has no dynamic type. Only the transcript has its own size setting. `.font()` never reaches a `Button`, `Picker`, `Menu` or `Alert` title: pass a label view. Guard: `SystemTypeTests`.
- **Text over a `TextEditor` takes `.clearOfEditorScroller()`.** To lighten a ground, blend `textBackgroundColor` toward `labelColor`; thinning a label colour darkens it.
- **The sidebar has one gray and one lit row** (`SidebarRowStyle`, `SidebarSelection`). `.listStyle(.sidebar)` adds a margin nothing removes, so the conversation list is a `ScrollView`.
- **A placeholder title is a concept, not the string "New Chat"** (`ChatSessionTitle`); an agent's thread shows the agent's live name.

## Debugging

- `print()` is invisible when launched via `open`: run the binary directly.
- The last agent request is `~/.mlx-serve/last-agent-request.json` (replay with curl); history is `sqlite3 ~/.mlx-serve/mlx-serve.db` (`chat_messages.body` is JSON); server logs are in `~/.mlx-serve/logs/`.
- Drive the agent loop headless: `TESTING_MODE=1` starts TestServer on :8090 (POST `/test/agent`, then poll `/test/agent/status`).
- Microphone prompts: `/usr/bin/log show --predicate 'process == "tccd"'` (zsh's own `log` hides it).
