import Foundation

/// Prompts for the "Enhance…" wand on the Image and Video panes (Music has its
/// own in `MusicPromptRewriter`): turns what the user typed into a prompt
/// shaped like the selected model's built-in examples, or for a video longer
/// than one shot, into a storyboard. Pure — the sheet
/// streams the reply via `AgentComposer`.
enum PromptRewriter {

    struct Request: Equatable {
        let system: String
        let user: String
        /// 0 = no cap, the server allows the rest of the context: a capped reply let a thinking model spend it all on the
        /// think. The think itself is bounded by the effort.
        var maxTokens = 0
        var reasoningEffort = "medium"
        /// The clip's first frame, shown to a chat model that can see it.
        var firstFrame: Data? = nil
        /// What the model must do with the picture; said only when it is sent.
        var firstFrameRule = ""
        /// The first picture is the one an image edit changes, not a video's opening frame.
        var editsFirstFrame = false
        /// Reference pictures (`<Picture 1>`, `<Picture 2>`, …), in order, after any first frame.
        var references: [Data] = []
        /// Everything a chat model that can see is shown, in order.
        var images: [Data] { (firstFrame.map { [$0] } ?? []) + references }
        /// MOSS-Image: the canvas a layout draft in the reply compiles to (`finish`).
        var layoutCanvas: MossLayout.Canvas? = nil

        /// The user message, with each picture's rule when the pictures go along.
        func user(seeingImage: Bool) -> String {
            guard seeingImage else { return user }
            var out = user
            if firstFrame != nil { out += "\n\n" + firstFrameRule }
            if !references.isEmpty { out += "\n\n" + PromptRewriter.referencesRule(count: references.count, afterFirstFrame: firstFrame != nil) }
            return out
        }
    }

    /// The video's frame 0 is the picture and the rest follows the text, so a
    /// prompt describing another look makes H3 and LTX cut away from it.
    private static let firstFrameRule = """
        The video starts EXACTLY on the attached picture: it is the first frame. \
        Describe what it shows as it is (the same people, clothes, setting, lighting and camera framing) \
        and continue the action from there. Never contradict it: a prompt that describes a different look \
        makes the video cut away from the picture.
        """

    /// Video models speak only words written out in their notation; speech described without its words comes out as
    /// gibberish.
    private static func speechRule(_ format: VideoPromptFormat) -> String {
        let notation = format == .ltx
            ? "in double quotes, naming its language (\"speaking English\")"
            : "inside <d>[Language] …</d> right after the speaker's id, as in (S1) says <d>[English] …</d>"
        return "Write every spoken, sung or rapped line word for word \(notation). Use the language the user asks for, "
            + "else the language of the words they give, else English. When the user implies speech but gives no words, "
            + "write short lines that fit the clip: never describe talking, singing or rapping without its words."
    }

    /// A reference model follows its pictures, so a prompt that describes a subject differently
    /// fights them.
    static let editSourceRule = "The attached picture is the one being edited. Write the change in terms of what it actually shows, "
        + "and name what must stay as it is in it (the subject, their face, the pose, the background) unless the request changes it."

    static func referencesRule(count: Int, afterFirstFrame: Bool) -> String {
        let names = count == 1 ? "is <Picture 1>" : "are <Picture 1> to <Picture \(count)>"
        return "The attached reference pictures \(names), in the order attached" + (afterFirstFrame ? " after the first frame" : "")
            + ". Describe each subject as its picture shows it (face, hair, clothing, setting) and never contradict a picture: the video follows the references."
    }

    /// `denseText`: the model renders whole layouts of text (`rendersDenseText`),
    /// so a picture with text is written as Qwen's own prompt enhancer writes it.
    /// `mossCanvas`: MOSS-Image, whose reply may be a pixel layout draft for
    /// that canvas (compiled by `finish`).
    /// `detailedCaption`: MiniMax-H3-Image, whose text-to-image prompt is one detailed caption.
    /// `source`: the picture an edit changes, shown to a chat model that can see it.
    static func image(text: String, editing: Bool, groups: [ImagePromptExampleGroup], denseText: Bool,
                      mossCanvas: MossLayout.Canvas? = nil, detailedCaption: Bool = false, source: Data? = nil) -> Request {
        // An edit repertoire has up to eight groups: two each keeps the system prompt short.
        let examples = groups.flatMap { $0.examples.prefix(2) }.map(\.body)
        if detailedCaption && !editing {
            return request(noun: "image prompt", shape: detailedCaptionShape, examples: examples, text: text)
        }
        if editing {
            var r = request(noun: "image edit instruction",
                            shape: "Write ONE imperative instruction about the picture being edited, like the examples: what to change and what must stay the same.",
                            examples: examples, text: text)
            r.firstFrame = source
            r.firstFrameRule = editSourceRule
            r.editsFirstFrame = source != nil
            return r
        }
        if let canvas = mossCanvas {
            var r = request(noun: "image prompt", shape: mossShape(canvas), examples: examples, text: text)
            r.layoutCanvas = canvas
            return r
        }
        return request(noun: "image prompt", shape: denseText ? textLayoutShape : proseShape,
                       examples: examples, text: text)
    }

    /// The reply as it goes into the prompt field: cleaned, and a MOSS-Image
    /// draft compiled to the model's layout form.
    static func finish(_ reply: String, request: Request) -> String {
        let text = clean(reply)
        guard let canvas = request.layoutCanvas else { return text }
        return MossLayout.compile(text, canvas: canvas) ?? text
    }

    private static let proseShape = """
        Write one or two sentences of plain prose like the examples: subject, setting, lighting, composition, medium. \
        Put any text that must appear in the picture in double quotes, word for word: never drop, shorten or reword it.
        """

    /// MiniMax-H3-Image was trained on long captions written by MiniMax's expander (MiniMax-H3-Image-PE): what the
    /// image is, then each element where it sits, then the light. Written from its published examples, not copied.
    private static let detailedCaptionShape = """
        Write ONE paragraph of plain English that describes the whole picture in detail, like the examples:
        - Open with what the image is (a photograph, an illustration, a poster, a screenshot), its viewpoint and framing.
        - Then the main subject: what it is, how it looks, what it wears, its pose and expression, what it holds or touches.
        - Then every other element, each placed in the frame (on the left, in the upper right corner, behind the subject).
        - Close with the setting, the light (its direction and colour), the palette and the lens or medium.
        Keep every fact the user gave: names, numbers, colours and how many main subjects there are. \
        A named character, person, place or product keeps its exact name and gets no looks the user did not give \
        (face, hair, costume, colours): the image model already knows it, and a wrong detail overrides that. \
        Describe only what can be seen: no moods, stories or sounds. \
        Put any text in the picture in double quotes, word for word, and say where it sits; \
        a poster, chart, menu or screen is described region by region in reading order. \
        Write in English whatever the language of the request, keeping quoted text as given. Aim for 120 to 220 words.
        """


    /// Condensed from the text-image rules of Qwen-Image's prompt enhancer
    /// (QwenLM/Qwen-Image `prompt_utils_2512.py`, Apache-2.0; see NOTICE).
    /// A label the prompt only implies is a label the model invents, and an
    /// invented label renders as gibberish.
    private static let textLayoutShape = """
        First decide whether the picture shows text: an infographic, poster, slide, chart, menu, sign, label or screen.
        If it shows no text, write one or two sentences of plain prose like the photographic examples: subject, setting, lighting, composition, medium.
        If it shows text, describe the whole layout like the infographic examples:
        - Open with the kind of image, its style, background, colour palette and how it is divided.
        - Then describe each region in reading order (header, sections, cards, chart, footer), one paragraph each; a hyphen may start an item, written as a descriptive phrase.
        - Put every piece of visible text in double quotation marks, word for word, and say where it sits and its font, weight, colour and size.
        - Keep the user's own text exactly as written: names, numbers, punctuation and capitalization.
        - Where the user implies text without giving it (a chart, steps, a list, prices), write the exact short labels, numbers and words yourself. Never write a vague placeholder such as "some statistics" or "a list of features".
        - Keep every label short: headings and phrases, never paragraphs.
        - End with: All text is crisp, correctly spelled and perfectly legible. There is no other text in the image.
        """

    /// Condensed from MOSS-Image's own prompt enhancer skill
    /// (OpenMOSS/MOSS-Image `skills/moss-image-prompt-enhancer`, Apache-2.0;
    /// see NOTICE). The model drafts top-left pixel boxes; `MossLayout` does
    /// the coordinate arithmetic it should never do itself.
    private static func mossShape(_ c: MossLayout.Canvas) -> String {
        """
        Choose the deliverable. For an ordinary scene, photograph or illustration write a caption: cohesive prose describing the subject and action, setting, framing, medium, lighting, materials, palette and mood, with spatial relations in words and any visible text in double quotes, word for word. \
        When exact text placement, a poster, several panels or controlled object positions matter, write a layout instead: ONE JSON object on a \(c.width)x\(c.height) pixel canvas:
        {"width":\(c.width),"height":\(c.height),"bbox_coord_space":"abs","bbox_format":"xyxy","summary":{"meta":["poster"],"canvas":"single","caption":"the whole scene and its style"},"items":[{"label":"text","caption":"its typography and colour","text":"the exact words","bbox":[x_min,y_min,x_max,y_max]},{"label":"object","caption":"how it looks","bbox":[x_min,y_min,x_max,y_max]}]}
        - Boxes are pixels from the top-left corner: x in 0...\(c.width), y in 0...\(c.height).
        - label is object, character or text; a text item carries the exact visible characters in "text", with \\n for a line break.
        - Write the real copy, never placeholders; keep the user's own wording exactly, in its language; size each text box so its words stay legible.
        - summary.canvas is single, multi_panel or collage.
        Reply with the caption as plain prose, or with the layout JSON alone.
        """
    }

    static let silenceRule = "Make a silent video. No dialogue, vocals, music, ambience or sound effects. Set any overall_soundscape and non_diegetic_music fields to N/A."

    static func video(text: String, format: VideoPromptFormat, seconds: Int, firstFrame: Data? = nil, disableAudio: Bool = false,
                      references: [Data] = []) -> Request {
        let labels = H3PromptExamples.sections(for: format)
        let shape = (labels.isEmpty
            ? "Write ONE paragraph of 4-8 sentences like the examples: subject, action, camera movement, lighting, setting, sound."
            : "Write the prompt in the exact labelled format of the examples, with these labels in order, each on its own line: \(labels.joined(separator: ", ")). Keep any <Picture N>, <Video N> or <Audio N> references verbatim.")
            + " " + (disableAudio ? silenceRule : speechRule(format))
        var r = request(noun: "video prompt", shape: shape,
                        examples: H3PromptExamples.examples(for: format).prefix(3).map(\.body), text: text,
                        note: "The clip is \(seconds) seconds long. Describe only what happens in that time: no more action than fits.")
        r.firstFrame = firstFrame
        r.firstFrameRule = firstFrameRule
        r.references = references
        return r
    }

    /// A storyboard plan: shots headed `=== SHOT n | Ns ===` (`Storyboard.parse`).
    /// Each shot is generated alone from the previous shot's last frame, which
    /// is why every shot restates the cast and keeps one continuous place.
    static func storyboard(idea: String, format: VideoPromptFormat, totalSeconds: Int,
                           shotSeconds: ClosedRange<Int>, firstFrame: Data? = nil, disableAudio: Bool = false) -> Request {
        let labels = H3PromptExamples.sections(for: format)
        let shape = (labels.isEmpty
            ? "one paragraph of 4-8 sentences: subject, action, camera movement, lighting, setting, sound."
            : "the exact labelled format of the examples, with these labels in order, each on its own line: \(labels.joined(separator: ", ")).")
            + " " + (disableAudio ? silenceRule : speechRule(format))
        let shots = max(1, Int((Double(totalSeconds) / Double(shotSeconds.upperBound)).rounded(.up)))
        return Request(system: """
            You plan a long video as a storyboard of shots for a generative video model. \
            Each shot is generated on its own: it starts from the last frame of the shot before it and the model sees ONLY that shot's prompt. So:
            - Describe every recurring character, outfit, place and visual style again in EVERY shot, in the same words.
            - Shots flow continuously: a shot begins exactly where the previous one ended, so move the camera or the action rather than cutting to a new scene.
            - \(disableAudio ? silenceRule : "Keep the sound and music descriptions the same from shot to shot unless the story changes them.")
            - Give each shot one beat of action, no more than fits in its length.
            - Each shot lasts between \(shotSeconds.lowerBound) and \(shotSeconds.upperBound) seconds. Prefer long shots: every join is a seam.
            Write each shot's prompt as \(shape)
            Reply with ONLY the shots. Head each one with a line exactly like `=== SHOT 1 | \(shotSeconds.upperBound)s ===` (its number and its length in seconds), then its prompt. No preamble, no markdown.

            Examples of one shot's prompt format:

            \(H3PromptExamples.examples(for: format).prefix(2).map(\.body).joined(separator: "\n\n---\n\n"))
            """,
            user: "Story:\n\n\(idea)\n\nTotal length: \(totalSeconds) seconds, about \(shots) shots.",
            firstFrame: firstFrame,
            firstFrameRule: firstFrameRule + " Shot 1 opens on it, and every later shot keeps that look.")
    }

    private static func request(noun: String, shape: String, examples: [String], text: String, note: String = "") -> Request {
        Request(system: """
                You rewrite \(noun)s for a generative model. \(shape)
                Keep the user's intent; make it more specific and evocative. Reply with ONLY the rewritten \(noun), no preamble, no surrounding quotes, no markdown.

                Examples of the expected format:

                \(examples.joined(separator: "\n\n---\n\n"))
                """,
                user: "Rewrite this \(noun):\n\n\(text)" + (note.isEmpty ? "" : "\n\n\(note)"))
    }

    /// Model replies sometimes wear a fence or quotes; the editor gets the bare
    /// text. Only a WRAPPING pair goes: a prompt that ends on quoted text keeps
    /// its closing quote.
    static func clean(_ reply: String) -> String {
        let text = AgentWriter.stripFences(reply).trimmingCharacters(in: .whitespacesAndNewlines)
        let quotes = CharacterSet(charactersIn: "\"\u{201C}\u{201D}")
        guard text.count >= 2, let first = text.unicodeScalars.first, let last = text.unicodeScalars.last,
              quotes.contains(first), quotes.contains(last) else { return text }
        let inner = text.dropFirst().dropLast()
        guard inner.unicodeScalars.allSatisfy({ !quotes.contains($0) }) else { return text }
        return inner.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
