import Foundation
import CoreGraphics
import simd

enum GNMHairStyle: String, CaseIterable, Codable {
    case automatic = "Auto", original = "Original", bald = "Bald", buzz = "Buzz cut", short = "Short", long = "Long"

    var hasFibers: Bool { self == .long || self == .short || self == .buzz }
    var needsScalp: Bool { self == .bald || hasFibers }
    var instruction: String {
        switch self {
        case .bald: return " A completely bald, clean-shaven scalp, from forehead to nape. Preserve all requested facial hair."
        case .buzz: return " A closely buzzed haircut, even short stubble on the scalp."
        case .short: return " A short textured haircut with tapered sides."
        case .long: return " Long natural hair reaching the shoulders."
        default: return ""
        }
    }
}

// Store only the resolved appearance with the view set. The description may contain private details.
struct GNMHairChoice: Equatable, Codable {
    var style: GNMHairStyle
    var color: GNMHairColor = .automatic

    init(_ selection: GNMHairStyle = .automatic, prompt: String = "") {
        style = selection
        guard !prompt.isEmpty, selection != .original, selection != .bald else { return }
        let normalized = prompt.lowercased().replacingOccurrences(of: #"[^a-z0-9]+"#, with: " ", options: .regularExpression)
        // Remove descriptions of other features before interpreting "short", "long" or a pigment.
        let shades = "grey|gray|silver|white|brown|black|red|auburn|blonde?|platinum|ginger|golden|chestnut|salt and pepper"
        let modifiers = "long|short|dark|light|thick|wavy|straight|curly|flowing|" + shades
        let other = "beard(?:ed)?|stubble|goatee|moustache|mustache|eyebrows?|lashes|eyes?|glasses|shirt|jacket"
        let words = normalized.replacingOccurrences(
            of: "\\b(?:(?:" + modifiers + "|full|facial|bushy) +)*(?:" + other + ")\\b"
                + #"|\b(?:no|without) facial hair\b|\b(?:not|never) (?:bald|shaved|a buzz cut)\b"#,
            with: " ", options: .regularExpression)
        func has(_ pattern: String) -> Bool {
            words.range(of: #"\b(?:"# + pattern + #")\b"#, options: .regularExpression) != nil
        }
        let description = "(?:(?:" + modifiers + "|very|jet|pure|thin|natural|fine|silky|cropped|buzz|shoulder length) +)*"
        let locks = description + #"(?:hair(?:ed)?|haircut|hairstyle|waves|locks|curls|braids|cut|bob|pixie|crop)"#
        if selection == .automatic {
            if has(#"bald|hairless|(?:clean |fully |completely |smoothly )?shaven (?:head|scalp)|shaved (?:head|scalp)|head shaved|(?:no|without) (?:scalp |head )?hair"#) {
                style = .bald
                return
            }
            if has(#"buzz(?:ed)? ?cut|buzzed (?:head|hair)|crew cut"#) { style = .buzz }
            else if has(#"(?:long|shoulder length|waist length) +"# + locks + #"|shoulder length|ponytail|hair (?:is )?long|hair (?:down )?to (?:the |her |his )?shoulders"#) { style = .long }
            else if has(#"short +"# + locks + #"|pixie cut|bob cut|cropped hair|hair (?:is )?short"#) { style = .short }
        }
        for (pattern, tint) in [
            ("platinum(?: blonde?)?|white", GNMHairColor.platinum), ("blonde?|golden", .blonde),
            ("silver|grey|gray|salt and pepper", .silver), ("red|ginger|auburn", .auburn),
            ("black", .black), ("chestnut|brown|brunette", .brown)
        ] {
            if has("(?:" + pattern + ") +" + locks + "|hair (?:is |color )?(?:" + pattern + ")") {
                color = tint
                return
            }
        }
        if has("platinum blonde?") { color = .platinum }
        else if has("blonde?") { color = .blonde }
        else if has("brunette") { color = .brown }
    }

    func resolved(_ detected: GNMHairStyle) -> Self {
        var copy = self
        if style == .automatic {
            copy.style = !detected.hasFibers && color != .automatic ? .short : detected
        }
        return copy
    }
}

enum GNMHairColor: String, CaseIterable, Codable {
    case automatic = "From photo", blonde = "Blonde", platinum = "Platinum", brown = "Brunette"
    case black = "Black", auburn = "Auburn", silver = "Silver"

    func rgb(_ groom: GNMGroom) -> SIMD3<Float> {
        switch self {
        case .automatic: return groom.tint
        case .blonde: return SIMD3(0.81,0.725,0.565)
        case .platinum: return SIMD3(0.96,0.90,0.79)
        case .brown: return SIMD3(0.255,0.167,0.114)
        case .black: return SIMD3(0.069,0.061,0.056)
        case .auburn: return SIMD3(0.59,0.23,0.112)
        case .silver: return SIMD3(0.69,0.70,0.73)
        }
    }
}

enum GNMFacialHair: String, CaseIterable {
    case none = "None", stubble = "Stubble", beard = "Beard"
}

struct GNMStyle: Equatable {
    var color = GNMHairColor.automatic
    var highlights: Float = 0.5
    var facial = GNMFacialHair.none
    var facialColor = GNMHairColor.brown
    var splats = true
}

// Fit a small set of guide parameters in normalized image space. The paired
// clean scalp drives the face rig. Only the original views contribute fibers.
struct GNMGroom {
    typealias V = SIMD3<Float>
    var tint = V(0.18,0.128,0.092)
    var part: Float = 6
    var width: Float = 1
    var length: Float = 1
    var wave: Float = 1
    var flow = SIMD2<Float>(0,0)
    var hairline: Float = 0
    var views = 0
    private(set) var detected = GNMHairStyle.original
    private var front = [SIMD2<Float>]()
    private var rear = [SIMD2<Float>]()

    // The outline is measured from the crown down in 4 px bands. Bound
    // the correction because generated cameras can shift or zoom the bust.
    func outline(at y: Float, side: Int, profile: Bool) -> Float {
        let rows = profile ? rear : front
        guard rows.count >= 2 else { return 0 }
        let t = max(0,min(Float(rows.count-1), (419-y)*0.14))
        let i = min(Int(t), rows.count-2)
        return rows[i][side] + (rows[i+1][side]-rows[i][side])*(t-Float(i))
    }

    init(images: [GNMAngle: CGImage] = [:]) {
        var tints = [V](), lengths = [Float](), widths = [Float](), waves = [Float]()
        for angle in GNMViewCount.seven.angles {
            guard let image = images[angle], let view = Sample(image) else { continue }
            tints.append(view.tint)
            if angle == .front {
                detected = view.detected
                part = view.part
                hairline = view.hairline
                flow = view.flow
                front = view.outline
            }
            if angle == .l90 || angle == .r90 {
                let side = angle == .l90 ? 1 : 0
                if rear.isEmpty { rear = Array(repeating: .zero,count:view.outline.count) }
                for i in rear.indices { rear[i][side] = view.outline[i][side] }
            }
            if angle == .top {
                part = 0.75 * part + 0.25 * view.part
                continue
            }
            if [.front,.l45,.r45].contains(angle) { widths.append(view.width) }
            if view.length > 0.55 {
                lengths.append(view.length)
                waves.append(view.wave)
            }
        }
        views = tints.count
        guard views > 0 else { return }
        func median(_ v: [Float]) -> Float { v.sorted()[v.count/2] }
        let mid = tints.sorted { $0.y < $1.y }[views/2]
        tint = 0.65 * tints[0] + 0.35 * mid
        if !widths.isEmpty { width = median(widths) }
        if !lengths.isEmpty { length = median(lengths); wave = median(waves) }
    }

    private struct Sample {
        let tint: V
        let detected: GNMHairStyle
        let part, width, length, wave, hairline: Float
        var flow = SIMD2<Float>()
        var outline = [SIMD2<Float>]()

        init?(_ image: CGImage) {
            let w = 192, h = 240
            guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4*w,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
                let data = ctx.data else { return nil }
            defer { withExtendedLifetime(ctx) {} }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x:0,y:0,width:w,height:h))
            let bytes = data.assumingMemoryBound(to: UInt8.self)
            func rgb(_ x: Int, _ y: Int) -> V {
                let i = 4*(y*w+x)
                return V(Float(bytes[i]),Float(bytes[i+1]),Float(bytes[i+2])) / 255
            }
            let bg = (rgb(8,6)+rgb(183,6))*0.5
            func foreground(_ c: V) -> Bool {
                abs(c.y-bg.y) > 0.08 || abs(c.x-c.z) > 0.05
            }
            guard let top = (1...72).first(where: { y in
                (62...130).filter { foreground(rgb($0,y)) }.count > 9
            }) else { return nil }
            var colors = [V]()
            for y in (top+6)...(top+21) {
                for x in 48...144 where abs(x-96) > 6 {
                    let c = rgb(x,y)
                    if foreground(c) { colors.append(c) }
                }
            }
            guard colors.count > 60 else { return nil }
            colors.sort { $0.y < $1.y }
            let base = colors[colors.count*58/100]
            let bright = colors[colors.count*89/100]
            tint = simd_clamp(0.78*base + 0.22*bright + V(repeating: 0.025), V(repeating: 0.028), V(repeating: 0.98))
            func hair(_ x: Int,_ y: Int) -> Bool {
                let c = rgb(x,y)
                return foreground(c) && simd_distance(base,c) < max(0.15,simd_distance(base,bright)*1.45)
            }
            // A bare crown has the same chromaticity as the upper forehead.
            // Compare on the same subject so skin tone and exposure cancel.
            func patch(_ y: Int) -> V {
                var c = V.zero
                for j in y..<(y+6) { for i in 84..<108 { c += rgb(i,j) } }
                return c / 144
            }
            let scalp = patch(top+10), brow = patch(top+41)
            let contrast = abs(scalp.y - brow.y) / max(0.15,brow.y)
            let chroma = simd_distance(simd_normalize(scalp+0.01),simd_normalize(brow+0.01))
            var sides = 0
            for sign in [-1,1] {
                for y in top+90..<top+136 {
                    if (39...73).filter({ hair(96+sign*$0,y) }).count >= 7 { sides += 1 }
                }
            }
            if chroma < 0.068 && contrast < 0.19 { detected = .bald }
            else if sides >= 38 { detected = .long }
            else if chroma < 0.10 && contrast < 0.39 && scalp.y < brow.y { detected = .buzz }
            else if contrast > 0.30 || chroma > 0.11 { detected = .short }
            else { detected = .original }
            // Detect the light ridge at the part, independently of highlights
            // on either side. A low contrast reference uses a central part.
            var score: Float = 0, best = 96
            for x in 70...122 {
                var sum: Float = 0
                for y in (top+10)...(top+30) {
                    sum += rgb(x,y).y - (rgb(x-5,y).y + rgb(x+5,y).y)*0.5
                }
                if sum > score { score = sum; best = x }
            }
            part = score > 0.17 ? Float(best-96)*1.45 : 0
            let line = (top+16...top+57).first { y in
                (best-7...best+7).filter { hair($0,y) }.count <= 3
            } ?? top+32
            hairline = max(-6,min(7, Float(line-top-28)*0.55))
            var edges = [Int](), bottom = 104
            for y in (top+48)..<235 {
                let row = (3..<189).filter { hair($0,y) }
                if row.count > 10 { bottom = y }
                if y < top+109, let l = row.first, let r = row.last, l < 78, r > 114 { edges.append(r-l) }
            }
            for j in 0..<56 {
                var spans = SIMD2<Float>()
                for dy in 0...5 {
                    let y = min(239,top+j*4+dy)
                    for side in 0...1 {
                        let sign = 2*side-1
                        if let x = (22...92).reversed().first(where: { hair(96+sign*$0,y) && hair(96+sign*($0-1),y) }) {
                            spans[side] += Float(x)/6
                        }
                    }
                }
                outline.append(spans)
            }
            width = edges.isEmpty ? 1 : min(1.15,max(0.85,Float(edges.sorted()[edges.count/2])/116))
            length = min(1.18,max(0,Float(bottom-top-82)/125))
            var variation: Float = 0
            if edges.count > 5 {
                for i in 5..<edges.count { variation += Float(min(7,abs(edges[i]-edges[i-5]))) }
            }
            wave = max(0.45,min(1.4,0.45 + variation/Float(max(1,edges.count))*0.17))
            // Structure tensor of each temple. The weak eigenvector follows
            // the fibers. A clamped slope prevents a single edge dominating.
            for side in 0...1 {
                var xy: Float = 0, xx: Float = 0
                let start = side == 0 ? 34 : 122
                for y in top+22...top+84 {
                    for x in start...start+35 where hair(x,y) {
                        let dx = rgb(x+1,y).y-rgb(x-1,y).y
                        let dy = rgb(x,y+1).y-rgb(x,y-1).y
                        if dx*dx+dy*dy < 0.02 { xy += dx*dy; xx += dx*dx }
                    }
                }
                flow[side] = min(0.72,max(-0.72,-xy/(xx+0.01)))
            }
        }
    }
}
