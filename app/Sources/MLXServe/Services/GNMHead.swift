import Foundation
import Accelerate
import simd

struct GNMEdit: Equatable {
    var expression: Float = 1
    var turn: Float = 0
    var smile: Float = 0
    var opening: Float = 0
    var closure: Float = 0
    var preset: GNMAngle?
    var presetDelta: [Float] = []
}

enum GNMError: LocalizedError {
    case invalidPortrait, invalidRig, image, message(String)
    var errorDescription: String? {
        switch self {
        case .invalidPortrait: return "The portrait fit is incomplete or invalid."
        case .invalidRig: return "Install the Face Talk v4 avatar pack in ~/.mlx-serve/gnm using scripts/install-gnm.sh."
        case .image: return "Could not process the avatar image."
        case .message(let detail): return detail
        }
    }
}

// Face Talk's v4 binary stores each local PCA basis on a sparse vertex list.
// Expand the int16 rows once, then use a single matrix-vector multiply per region.
struct GNMHead {
    static let poseSize = 394
    static let count = 17821
    static let folder = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".mlx-serve/gnm")
    let triangles: [UInt16]
    private(set) var landmarks = [UInt16]()

    static func load(identity: [Float]? = nil) throws -> GNMHead {
        let url = folder.appendingPathComponent("gnm.bin")
        let meta = folder.appendingPathComponent("tflite/glr_head_small/metadata.json")
        guard let data = try? Data(contentsOf: url),
              let bytes = try? Data(contentsOf: meta),
              let root = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any],
              let signatures = root["signatures"] as? [[String: Any]],
              let tasks = signatures.first?["tasks"] as? [[String: Any]],
              let landmarks = tasks.first?["landmarks"] as? [String: Any],
              let ids = landmarks["landmark_indices"] as? [Int],
              ids.count == 729, ids.allSatisfy({ (0..<count).contains($0) })
        else { throw GNMError.invalidRig }
        var head = try GNMHead(data: data, identity: identity)
        head.landmarks = ids.map(UInt16.init)
        return head
    }
    let smile: [Float]
    private var shapes: [GNMAngle: [Float]]
    private let tongue: [Float]
    private var mouth = [Float]()
    private(set) var pupils = [SIMD2<Float>]()
    var hasOpenMouth: Bool { !mouth.isEmpty }

    mutating func calibrate(_ front: GNMPortrait, _ expressions: [GNMReference]) {
        // Keep the lower crowns just behind the inner lip as in Stella's fitted rig.
        for i in 13236..<14676 { rest[i] -= SIMD3(0,0.0022,0.0025) }
        for i in 15609..<17049 { rest[i].y += 0.0011 }
        var base = [Float](repeating: 0, count: 11) + front.expression
        let p = pose(base)
        let skull = transforms(base, camera: front.rotations).1
        if let delta = GNMPart.registration(front, points: pose(base,camera: front.rotations), skull: skull, pupils: &pupils) {
            for i in rest.indices {
                let x = rest[i]*1000
                let side = x.x > 0 ? 0 : 1
                if i < 12466 {
                    let socket = simd_length(SIMD3(abs(x.x)-31, x.y-301, x.z-111))
                    let lip = simd_length(SIMD3(x.x*0.63, x.y-233, x.z-128))
                    rest[i] += delta[side] * (1-simd_smoothstep(Float(15),30,socket))
                    rest[i] += delta[2] * (1-simd_smoothstep(Float(12),25,lip))
                } else if i < 13236 || i >= 17049 {
                    rest[i] += delta[side]
                } else {
                    rest[i] += delta[2]
                }
            }
            for i in 0...1 { joints[i+2] += delta[i] }
        }
        if p[12282].y - p[12280].y > 0.0012 {
            mouth = Array(front.expression[200..<382])
            shapes[.smile] = Array(repeating: 0, count: 200) + mouth + [0]
            relaxMouth(&base)
        }
        for ref in expressions {
            guard let fit = ref.fit else { continue }
            var delta = zip(fit.expression, base.dropFirst(11)).map(-)
            // Vowels must not move the eyes and a blink must not open the mouth.
            switch ref.angle {
            case .round, .wide, .open:
                for i in 0..<200 { delta[i] = 0 }
            case .blink:
                for i in 200..<383 { delta[i] = 0 }
            default: break
            }
            shapes[ref.angle] = delta
        }
    }

    // The fitted tongue basis has 32 coefficients independent of jaw opening.
    func articulateTongue(_ amount: Float, row: inout [Float]) {
        for i in tongue.indices { row[361+i] += tongue[i] * amount * 0.26 }
    }

    // Only lower-face coefficients select the lip reference. Eye closure
    // is measured independently on each posed lid.
    func activation(_ delta: [Float]) -> SIMD2<Float> {
        var best = SIMD2<Float>.zero
        for (index, angle) in GNMAngle.allCases.dropFirst(7).enumerated() {
            guard angle != .blink, let shape = shapes[angle] else { continue }
            var cross: Float = 0, power: Float = 0, energy: Float = 0
            for i in 200..<350 {
                let a = shape[i], b = delta[11+i]
                cross += a*b
                power += a*a
                energy += b*b
            }
            let corr = cross / max(1e-7,sqrt(power*energy))
            let amount = min(1,cross/max(1e-7,power)) * simd_smoothstep(Float(0.55),0.96,corr)
            if amount > best.y { best = SIMD2(Float(index+6),amount) }
        }
        return best
    }

    func preset(_ pose: GNMAngle?) -> [Float] {
        guard let pose else { return [] }
        var delta = [Float](repeating: 0, count: Self.poseSize)
        relaxMouth(&delta)
        apply(pose, weight: 1, to: &delta)
        return Array(delta.dropFirst(11))
    }

    func relaxMouth(_ row: inout [Float]) {
        for i in mouth.indices { row[211+i] -= mouth[i] }
    }

    func apply(_ angle: GNMAngle, weight: Float, to row: inout [Float]) {
        guard weight > 0, angle != .front else { return }
        if let shape = shapes[angle] {
            for i in shape.indices { row[11+i] += shape[i] * weight }
        } else if angle == .blink {
            row[9] += weight
            row[10] += weight
        } else if angle == .open {
            Self.openJaw(&row, weight: weight)
        }
    }
    private(set) var rest: [SIMD3<Float>]
    private var joints: [SIMD3<Float>]
    private let weights: [SIMD4<Float>]
    private let regions: [Region]

    private struct Region {
        var ids: [UInt16]
        var basis: [Float]
        var components: Int

        func add(to points: inout [SIMD3<Float>], values: [Float], offset: Int) {
            let count = ids.isEmpty ? points.count : ids.count
            var delta = [Float](repeating: 0, count: 3 * count)
            values.withUnsafeBufferPointer { r in
                vDSP_mmul(r.baseAddress! + offset, 1, basis, 1, &delta, 1,
                          1, vDSP_Length(count * 3), vDSP_Length(components))
            }
            for j in 0..<count {
                let index = ids.isEmpty ? j : Int(ids[j])
                points[index] += SIMD3(delta[j*3], delta[j*3+1], delta[j*3+2])
            }
        }
    }

    init(data: Data, identity: [Float]? = nil) throws {
        var cursor = 0
        func take<T>(_ type: T.Type, _ count: Int) throws -> [T] {
            let size = count * MemoryLayout<T>.stride
            guard size <= data.count - cursor else { throw GNMError.invalidRig }
            defer { cursor += size }
            return data.withUnsafeBytes { bytes in
                let slice = UnsafeRawBufferPointer(rebasing: bytes[cursor..<(cursor + size)])
                return Array(slice.bindMemory(to: T.self))
            }
        }
        func vecs(_ n: Int) throws -> [SIMD3<Float>] {
            let xyz = try take(Float.self, n * 3)
            return (0..<n).map { i in SIMD3(xyz[i*3], xyz[i*3+1], xyz[i*3+2]) }
        }
        let n = Self.count
        guard data.count == 37_374_824, try take(UInt32.self, 1)[0] == 1792 else { throw GNMError.invalidRig }
        cursor += 1792
        var vertices = try vecs(n)
        var centers = try vecs(4)
        let skin = try take(Float.self, n*4)
        weights = (0..<n).map { i in SIMD4(skin[4*i], skin[4*i+1], skin[4*i+2], skin[4*i+3]) }
        triangles = try take(UInt16.self, 35324*3)
        guard triangles.allSatisfy({ $0 < n }) else { throw GNMError.invalidRig }
        let jointBasis = try take(Float.self, 253 * 12)
        if let identity {
            // The rig's default bind pose already includes Stella's identity.
            // Fit the subject to the unmodified v4 template instead.
            let file = Self.folder.appendingPathComponent("portrait/neutral.bin")
            guard identity.count == 253, let neutral = try? Data(contentsOf: file),
                  neutral.count == 12 * (n + 4) else { throw GNMError.invalidRig }
            let xyz = neutral.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let template = (0..<(n+4)).map { i in SIMD3(xyz[3*i], xyz[3*i+1], xyz[3*i+2]) }
            vertices = Array(template.prefix(n))
            centers = Array(template.suffix(4))
            Region(ids: [], basis: jointBasis, components: 253).add(to: &centers, values: identity, offset: 0)
        }
        cursor += 4 * (253 * 11 + 383 * 2)
        let moods = try take(Float.self, 383 * 20)
        func shape(_ i: Int) -> [Float] { Array(moods[i*383..<(i+1)*383]) }
        smile = shape(10)
        tongue = Array(shape(19)[350..<382])
        shapes = [.smile: smile, .laugh: smile, .wide: shape(5), .round: shape(12),
                  .surprise: shape(0), .angry: shape(3), .sad: shape(11)]
        var parts = [Region]()
        var identityOffset = 0
        for (i, expected) in [68, 170, 3, 80, 100, 100, 150, 32, 1].enumerated() {
            let header = try take(UInt32.self, 2)
            let count = Int(header[0]), length = Int(header[1])
            guard count == expected, length <= n else { throw GNMError.invalidRig }
            let ids = try take(UInt16.self, length + length % 2).prefix(length)
            guard ids.allSatisfy({ $0 < n }) else { throw GNMError.invalidRig }
            let scale = try take(Float.self, count)
            let size = (length == 0 ? n : length) * 3
            let packed = try take(Int16.self, count * size + (count * size) % 2)
            if i > 0 && i < 4 && identity == nil { continue }
            let rows = i == 0 ? [50, 12, 13] : Array(0..<count)
            var basis = [Float]()
            basis.reserveCapacity(rows.count * size)
            for r in rows {
                let gain = scale[r]
                for j in r*size..<(r+1)*size { basis.append(Float(packed[j]) * gain) }
            }
            let region = Region(ids: Array(ids), basis: basis, components: rows.count)
            if i > 0 && i < 4, let identity {
                region.add(to: &vertices, values: identity, offset: identityOffset)
                identityOffset += count
            } else {
                parts.append(region)
            }
        }
        guard cursor == data.count else { throw GNMError.invalidRig }
        rest = vertices
        joints = centers
        regions = parts
    }

    // Face Talk's speech_opening direction in mm at fixed mouth width.
    static func openJaw(_ row: inout [Float], weight: Float) {
        let axis: [Float] = [-0.05211091, 0.01677860, 0.00044827, -0.08321754, -0.03841235,
                             -0.00308174, 0.01996428, 0.00269814, -0.00983732, 0.00700295]
        for i in axis.indices { row[211+i] += axis[i] * 15 * weight }
    }

    // The v4 ears group has the same indexing on both sides of the skull.
    static func isEar(_ i: Int) -> Bool {
        switch i >= 8485 ? i - 6128 : i {
        case 2357..<2488, 2750..<2852, 2927..<3048, 4353..<4384, 4385..<4465,
             4467..<4486, 4953..<4969, 4972..<4975, 5005..<5029: return true
        default: return false
        }
    }

    // Give the generated short crop physical volume. The displaced surface
    // follows the head bones and retains the subject's own hairline in UVs.
    mutating func addCrop() {
        let normals = GNMStellaRenderer.normals(rest, triangles)
        for i in 0..<12466 where !Self.isEar(i) {
            let p = rest[i] * 1000
            let top = simd_smoothstep(Float(326), 402, p.y)
            let front = simd_smoothstep(Float(24), 100, p.z)
            let edge = 248 + 108 * front
            let mask = simd_smoothstep(edge, edge + 31, p.y)
            let length = mask * (0.004 + 0.016 * top)
            let flow = SIMD3<Float>(0.12, 0.12, -0.17) * top
            rest[i] += length * (normals[i] + flow)
        }
    }

    // The v4 template has UVs per triangle corner. Split only vertices
    // on atlas seams, since glTF uses a single index for all attributes.
    func glb(points: [SIMD3<Float>], skin: (uv: [SIMD2<Float>], png: Data, normal: Data, roughness: Data),
             hair: (mesh: GNMHair, positions: [SIMD3<Float>], png: Data?)? = nil) throws -> Data {
        var indices = triangles
        var vertices = [SIMD3<Float>]()
        var coords = [SIMD2<Float>]()
        var normals = [Float]()
        guard skin.uv.count == triangles.count else { throw GNMError.invalidRig }
        let smooth = GNMStellaRenderer.normals(points, triangles)
        var seen = [SIMD3<UInt32>: UInt16]()
        for (i, id) in triangles.enumerated() {
            let uv = skin.uv[i]
            let key = SIMD3(UInt32(id), uv.x.bitPattern, uv.y.bitPattern)
            if let index = seen[key] {
                indices[i] = index
            } else {
                guard let index = UInt16(exactly: vertices.count) else { throw GNMError.invalidRig }
                seen[key] = index
                indices[i] = index
                vertices.append(points[Int(id)])
                coords.append(uv)
                let n = smooth[Int(id)]
                normals.append(contentsOf: [n.x, n.y, n.z])
            }
        }
        var lo = vertices[0], hi = vertices[0]
        var positions = [Float]()
        positions.reserveCapacity(vertices.count * 3)
        for p in vertices {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
            positions.append(contentsOf: [p.x, p.y, p.z])
        }
        var bin = Data()
        var views = [[String: Int]]()
        func append(_ bytes: UnsafeRawBufferPointer) {
            views.append(["buffer": 0, "byteOffset": bin.count, "byteLength": bytes.count])
            bin.append(contentsOf: bytes)
            while bin.count % 4 != 0 { bin.append(0) }
        }
        positions.withUnsafeBytes(append)
        indices.withUnsafeBytes(append)
        var accessors: [[String: Any]] = [
            ["bufferView": 0, "componentType": 5126, "count": vertices.count, "type": "VEC3",
             "min": [lo.x, lo.y, lo.z], "max": [hi.x, hi.y, hi.z]],
            ["bufferView": 1, "componentType": 5123, "count": indices.count, "type": "SCALAR"]
        ]
        let primitive: [String: Any] = ["attributes": ["POSITION": 0, "TEXCOORD_0": 2, "NORMAL": 3], "indices": 1, "material": 0]
        var doc: [String: Any] = [
            "asset": ["version": "2.0"], "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0]]
        ]
        coords.withUnsafeBytes(append)
        normals.withUnsafeBytes(append)
        skin.png.withUnsafeBytes(append)
        skin.normal.withUnsafeBytes(append)
        skin.roughness.withUnsafeBytes(append)
        accessors.append(["bufferView": 2, "componentType": 5126, "count": coords.count, "type": "VEC2"])
        accessors.append(["bufferView": 3, "componentType": 5126, "count": coords.count, "type": "VEC3"])
        doc["images"] = (4...6).map { ["bufferView": $0, "mimeType": "image/png"] as [String: Any] }
        doc["textures"] = (0...2).map { ["source": $0] }
        let pbr: [String: Any] = ["baseColorTexture": ["index": 0],
                                  "metallicRoughnessTexture": ["index": 2], "metallicFactor": 0]
        doc["materials"] = [["pbrMetallicRoughness": pbr, "normalTexture": ["index": 1]]]
        var primitives = [primitive]
        if let hair {
            let start = views.count, index = accessors.count
            let xyz = hair.positions.flatMap { [$0.x, $0.y, $0.z] }
            let bounds = hair.positions.reduce((SIMD3<Float>(repeating: 10), SIMD3<Float>(repeating: -10))) {
                (simd_min($0.0, $1),simd_max($0.1, $1))
            }
            let lower = bounds.0, upper = bounds.1
            xyz.withUnsafeBytes(append)
            hair.mesh.indices.withUnsafeBytes(append)
            hair.mesh.uv.withUnsafeBytes(append)
            accessors.append(["bufferView": start, "componentType": 5126, "count": hair.positions.count, "type": "VEC3",
                              "min": [lower.x,lower.y,lower.z], "max": [upper.x,upper.y,upper.z]])
            accessors.append(["bufferView": start+1, "componentType": 5123, "count": hair.mesh.indices.count, "type": "SCALAR"])
            accessors.append(["bufferView": start+2, "componentType": 5126, "count": hair.mesh.uv.count, "type": "VEC2"])
            var finish: [String:Any] = ["metallicFactor": 0, "roughnessFactor": 0.81]
            if let png = hair.png {
                png.withUnsafeBytes(append)
                doc["images"] = (doc["images"] as? [[String:Any]] ?? []) + [["bufferView": start+3, "mimeType": "image/png"]]
                doc["textures"] = (doc["textures"] as? [[String:Int]] ?? []) + [["source": 3]]
                finish["baseColorTexture"] = ["index": 3]
            } else {
                finish["baseColorFactor"] = [0.021,0.014,0.009,1]
            }
            doc["materials"] = (doc["materials"] as? [[String:Any]] ?? []) +
                [["name": "Hair", "pbrMetallicRoughness": finish, "doubleSided": true]]
            primitives.append(["attributes": ["POSITION": index, "TEXCOORD_0": index+2], "indices": index+1, "material": 1])
        }
        let size = bin.count
        doc["meshes"] = [["primitives": primitives]]
        doc["buffers"] = [["byteLength": size]]
        doc["bufferViews"] = views
        doc["accessors"] = accessors
        var json = try JSONSerialization.data(withJSONObject: doc)
        while json.count % 4 != 0 { json.append(0x20) }
        let header: [UInt32] = [0x46546C67, 2, UInt32(json.count + size + 28), UInt32(json.count), 0x4E4F534A]
        var file = header.withUnsafeBytes { Data($0) }
        file.append(json)
        [UInt32(size), 0x004E4942].withUnsafeBytes { file.append(contentsOf: $0) }
        file.append(bin)
        return file
    }

    func pose(_ row: [Float], camera: [SIMD3<Float>]? = nil) -> [SIMD3<Float>] {
        var points = rest
        var offset = 8
        for part in regions {
            part.add(to: &points, values: row, offset: offset)
            offset += part.components
        }
        let (neck, skull) = transforms(row, camera: camera)
        let gaze = SIMD3(row[6],row[7],0)
        let left = skull * joint(2, gaze + (camera?[2] ?? .zero))
        let right = skull * joint(3, gaze + (camera?[3] ?? .zero))
        for i in points.indices {
            let p = SIMD4(points[i], 1), w = weights[i]
            let a = (neck * p) * w.x + (skull * p) * w.y
            let b = (left * p) * w.z + (right * p) * w.w
            let v = a + b
            points[i] = SIMD3(v.x, v.y, v.z)
        }
        return points
    }

    private func joint(_ index: Int, _ v: SIMD3<Float>) -> simd_float4x4 {
        let angle = simd_length(v)
        guard angle > 1e-8 else { return matrix_identity_float4x4 }
        let q = simd_quatf(angle: angle, axis: v/angle)
        var m = simd_float4x4(q)
        m.columns.3 = SIMD4(joints[index] - q.act(joints[index]), 1)
        return m
    }

    func transforms(_ row: [Float], camera: [SIMD3<Float>]? = nil) -> (simd_float4x4, simd_float4x4) {
        let neck = (camera.map { joint(0, $0[0]) } ?? matrix_identity_float4x4) * joint(0, SIMD3(row[0],row[1],row[2]))
        let skull = neck * (camera.map { joint(1, $0[1]) } ?? matrix_identity_float4x4) * joint(1, SIMD3(row[3],row[4],row[5]))
        return (neck, skull)
    }
}
