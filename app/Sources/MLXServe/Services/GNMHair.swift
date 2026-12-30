import AppKit
import Metal
import simd

// One simulated centerline per lock. Followers expand in the vertex shader,
// so neither live playback nor a camera orbit reads geometry back to the CPU.
final class GNMHair {
    typealias V = SIMD3<Float>
    typealias M = simd_float4x4
    private static let steps = 40, fibers = 34, fineCount = 10, perLayer = 128
    private static let exportSteps = steps/2
    private let guides: Int
    private let groom: GNMGroom
    private let rest, velocity: MTLBuffer
    let positions: MTLBuffer
    private let compute: MTLComputePipelineState
    private let pipeline, resolve, fibersPass: MTLRenderPipelineState
    private let readOnly, overlay, closest: MTLDepthStencilState
    private let deposit, integrate: MTLComputePipelineState
    let density: MTLBuffer
    private(set) var light = matrix_identity_float4x4
    private var previousSkull: M?

    static func targets(_ p: MTLRenderPipelineDescriptor) {
        p.colorAttachments[1].pixelFormat = .rgba16Float
        p.colorAttachments[2].pixelFormat = .r16Float
    }
    private var time: Double?

    init(device: MTLDevice, library: MTLLibrary, scalp: [V], samples: Int = 1, groom: GNMGroom = GNMGroom()) throws {
        self.groom = groom
        let points = Self.groom(scalp, groom)
        guides = points.count / (Self.steps + 1)
        let bytes = points.count * MemoryLayout<V>.stride
        guard let rest = device.makeBuffer(bytes: points, length: bytes, options: .storageModeShared),
              let positions = device.makeBuffer(length: bytes, options: .storageModeShared),
              let velocity = device.makeBuffer(length: bytes, options: .storageModePrivate),
              let step = library.makeFunction(name: "simulateHair") else { throw GNMError.image }
        self.rest = rest
        self.positions = positions
        self.velocity = velocity
        compute = try device.makeComputePipelineState(function: step)
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = library.makeFunction(name: "strandVertex")
        p.fragmentFunction = library.makeFunction(name: "strandColor")
        p.depthAttachmentPixelFormat = .depth32Float
        let color = p.colorAttachments[0]!
        color.pixelFormat = .bgra8Unorm
        p.rasterSampleCount = samples
        Self.targets(p)
        color.writeMask = []
        for i in 1...2 {
            let target = p.colorAttachments[i]!
            target.isBlendingEnabled = true
            target.destinationRGBBlendFactor = .one
            target.destinationAlphaBlendFactor = .one
        }
        pipeline = try device.makeRenderPipelineState(descriptor: p)
        p.vertexFunction = library.makeFunction(name: "resolveVertex")
        p.fragmentFunction = library.makeFunction(name: "resolveStrands")
        color.writeMask = .all
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .sourceAlpha
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        for i in 1...2 { p.colorAttachments[i].writeMask = [] }
        resolve = try device.makeRenderPipelineState(descriptor: p)
        p.vertexFunction = library.makeFunction(name: "strandVertex")
        p.fragmentFunction = library.makeFunction(name: "surfaceStrand")
        fibersPass = try device.makeRenderPipelineState(descriptor:p)
        let d = MTLDepthStencilDescriptor()
        guard let overlay = device.makeDepthStencilState(descriptor: d) else { throw GNMError.image }
        self.overlay = overlay
        d.depthCompareFunction = .lessEqual
        guard let readOnly = device.makeDepthStencilState(descriptor: d),
              let deposit = library.makeFunction(name: "depositHair"),
              let integrate = library.makeFunction(name: "integrateHair"),
              let density = device.makeBuffer(length: 96*128*32*4, options: .storageModePrivate)
        else { throw GNMError.image }
        d.isDepthWriteEnabled = true
        guard let closest = device.makeDepthStencilState(descriptor:d) else { throw GNMError.image }
        self.closest = closest
        self.readOnly = readOnly
        self.density = density
        self.deposit = try device.makeComputePipelineState(function: deposit)
        self.integrate = try device.makeComputePipelineState(function: integrate)
    }

    // Walk the part from the forehead to the nape, sweeping each layer
    // out over the temples. Control points are in millimetres on the v4 rig.
    private static func groom(_ scalp: [V], _ fit: GNMGroom) -> [V] {
        let top = scalp.prefix(12466).filter { $0.y > 0.31 }
        let peak = (top.map(\.y).max() ?? 0.407) * 1000
        let radius = (top.map { abs($0.x) }.max() ?? 0.078) * 1000
        var points = [V]()
        var seed: UInt32 = 137
        func rand() -> Float {
            seed = seed &* 1664525 &+ 1013904223
            return Float(seed >> 8) / 16777216
        }
        // Fit the root to the upper scalp, then distribute underlayers
        // down the sides instead of making every lock emerge at the part.
        let dome = top.filter { $0.y > 0.327 }.map { $0 * 1000 }
        func scalpRoot(_ target: V) -> V {
            var nearest = target, distance: Float = .infinity
            for q in dome {
                let d = simd_distance_squared(q,target)
                if d < distance { nearest = q; distance = d }
            }
            let n = simd_normalize(nearest - V(0,315,20))
            let offset = target-nearest
            let tangent = offset - n * simd_dot(n,offset)
            return nearest + tangent * min(1,4/max(0.1,simd_length(tangent))) - n*0.8
        }
        for sign: Float in [-1, 1] {
            for layer in 0..<4 {
                for i in 0..<perLayer {
                    let u = (Float(i) + rand()) / Float(perLayer)
                    let depth = (Float(layer) + rand()) / 4
                    let z = 109 + fit.hairline - u * (168+fit.hairline) + 3.8 * (rand()-0.5)
                    let front = pow(1 - u, 5)
                    let back = simd_smoothstep(Float(0.48), 1, u)
                    let side = cos(back * (1.53 + depth * 0.06))
                    let part = fit.part * (1 - back) + 2 * sin(u*8) + 0.9 * sin(u*73)
                    let h = top.lazy.filter { abs($0.z * 1000 - z) < 6 && abs($0.x) < 0.018 }.map { $0.y * 1000 }.max()
                    let root = min(peak + 1, h ?? (peak - 42 * front - 55 * back)) - 2*front + 4*(1-front)*(1-back)
                    let lift = 1 + 9 * depth - 3 * front + 2 * sin(29*u) + 1.4 * rand()
                    let width = radius + 1 + (17 + 29*(fit.width-1))*depth
                    let x = width * side
                    let far = sin(back * 1.75)
                    let rear = -(73 + 19 * depth) * far
                    let sweep = z + 11 * front + rear * 0.23
                    let temple = z - front * 46 + rear * 0.46
                    let phase = u * 37 + 1.3 * sin(u * 18) + sign * 1.4 + depth * 2.4 + 0.7 * sin(79*u)
                    let length = min(181, max(24,43 + 183*(1-fit.length) + rand()*22 + 10*front + 11*sin(phase)))
                    let curl = (6 + 8 * rand()) * fit.wave
                    let spread = pow(1-depth, 3.3) * (64-22*front) * (1-0.82*back)
                    let start = scalpRoot(V(part+sign*(spread-0.9+2*rand())*side,root-spread*0.28+4*front,z-spread*far*0.43))
                    let bend = fit.flow[sign < 0 ? 0 : 1] * 13 * front
                    let fringe = front * (12 + depth * 12)
                    let out = max(abs(start.x)+3, (12+6*rand())*side+0.63*spread)
                    let raised = max(start.y + 1.6, root + lift - front*2 - 0.29*spread)
                    var knots = [
                        start,
                        V(part*0.65 + sign*out, raised, sweep - spread*far*0.19),
                        V(sign * max(out, x*(0.71 - 0.22*front)), min(root+lift-23-fringe, 387+depth*6), sweep+rear*0.12+front),
                        V(sign * x * (0.96 - 0.21 * front) + bend, 309 + depth * 8, temple + 46 * front),
                        V(sign * x * (1.01 - 0.09 * front), 265, temple + 6 * front)
                    ]
                    for j in 1...4 {
                        let t = Float(j) * 0.25
                        let forward = 1 - simd_smoothstep(Float(0.16), 0.48, u)
                        let endZ = (106 + depth * 20) * forward + (z * 0.82 + rear * 0.49) * (1 - forward)
                        let offset = 7 * sin(phase + t*7)
                        let xx = x * (1 + 0.17*t) + offset - (52 - depth * 42) * t * forward + 10 * sin(t * 10 + phase)
                        knots.append(V(sign * xx, 273 + (length - 273) * t, knots[4].z * (1-t) + endZ * t + offset - 22*sin(t*3.14)*forward + 14*t*far))
                    }
                    for k in 0...steps {
                        let t = Float(k) / Float(steps)
                        let f = t * Float(knots.count - 1)
                        let j = min(Int(f), knots.count - 2)
                        let a = knots[max(0,j-1)], b = knots[j], c = knots[j+1], d = knots[min(j+2,knots.count-1)]
                        let r = f - Float(j)
                        let v = (c-a)*0.5, w = (d-b)*0.5
                        var p = b + (c-b)*(r*r*(3-2*r))
                        p += v * (r*(1-r)*(1-r)) - w * (r*r*(1-r))
                        let wave = simd_smoothstep(Float(0.26), 0.59, t) * curl
                        p.x += wave * sin(24*t + phase)
                        p.z += wave * cos(22*t + phase)
                        let orientation = sign < 0 ? 0 : 1
                        let rearView = p.z < -42
                        let edge = fit.outline(at:p.y,side:orientation,profile:rearView)
                        if edge > 30 {
                            let lower = simd_smoothstep(Float(0.24),0.55,t)
                            let target = edge*1.68
                            let reference: Float = rearView ? 91 : 91+17*lower
                            let delta = min(13,max(-9,target-reference)) * lower
                            if rearView { p.z -= delta*far }
                            else { p.x += sign*delta*side }
                        }
                        points.append(p * 0.001)
                    }
                }
            }
        }
        // Shorter interior locks grow out from the occipital ridge and
        // cover the nape when the outer layers separate in a turn.
        for i in 0..<(2*perLayer) {
            let theta = (Float(i % perLayer)+rand())/Float(perLayer)*3.32-1.66
            let axis = V(sin(theta),0,-cos(theta))
            let start = scalpRoot(V(0,344+rand()*14,23)+axis*76)
            let y = 49 + 34*rand() + 145*(1-fit.length)
            let phase = 5*theta + 1.5*rand()
            for k in 0...steps {
                let t = Float(k)/Float(steps)
                let full = simd_smoothstep(Float(0),0.18,t)
                var p = V(0,0,23-18*t)+axis*(86+9*t+4*sin(13*t+phase))
                p.x += 5*sin(17*t+phase)
                p = start + (p-start)*full
                p.y = start.y + (y-start.y)*t
                points.append(p*0.001)
            }
        }
        return points
    }

    func advance(_ command: MTLCommandBuffer, skull: M, neck: M, time now: Double, view: M? = nil) throws {
        guard let enc = command.makeComputeCommandEncoder() else { throw GNMError.image }
        let delta = now - (time ?? (now - 1))
        time = now
        var dt: Float = delta < 0 || delta > 0.25 ? -1 : Float(delta)
        let step = dt > 0 ? skull * (previousSkull ?? skull).inverse : matrix_identity_float4x4
        previousSkull = skull
        let matrices = [skull, neck, neck.inverse, step, skull.inverse]
        enc.setComputePipelineState(compute)
        for (i, buffer) in [rest, positions, velocity].enumerated() { enc.setBuffer(buffer, offset: 0, index: i) }
        enc.setBytes(matrices, length: matrices.count * 64, index: 3)
        enc.setBytes(&dt, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: guides, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: compute.threadExecutionWidth, height: 1, depth: 1))
        enc.endEncoding()
        guard let view else { return }
        let rotation = simd_quatf(from: simd_normalize(V(0.48,0.42,0.77)), to: V(0,0,1))
        light = M(rotation) * view
        let origin = light * skull * SIMD4(0,0.25,0.02,1)
        light.columns.3 -= SIMD4(origin.x,origin.y,origin.z,0)
        guard let clear = command.makeBlitCommandEncoder() else { throw GNMError.image }
        clear.fill(buffer: density, range: 0..<density.length, value: 0)
        clear.endEncoding()
        guard let shadow = command.makeComputeCommandEncoder() else { throw GNMError.image }
        shadow.setBuffer(density, offset: 0, index: 0)
        shadow.setBuffer(positions, offset: 0, index: 1)
        shadow.setBytes(&light, length: 64, index: 2)
        for (state, count) in [(deposit, guides * Self.steps), (integrate, 96*128)] {
            shadow.setComputePipelineState(state)
            shadow.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: state.threadExecutionWidth, height: 1, depth: 1))
        }
        shadow.endEncoding()
    }

    func draw(_ enc: MTLRenderCommandEncoder, view: M, projection: M, style: GNMStyle) {
        enc.setCullMode(.none)
        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(readOnly)
        enc.setVertexBuffer(density, offset: 0, index: 3)
        enc.setVertexBytes(&light, length: 64, index: 4)
        enc.setVertexBuffer(positions, offset: 0, index: 0)
        enc.setVertexBytes([view, projection], length: 128, index: 1)
        var color = SIMD4(style.color.rgb(groom), style.highlights)
        var primary = UInt32(guides * Self.fibers)
        enc.setVertexBytes(&primary, length: 4, index: 5)
        enc.setVertexBytes(&color, length: 16, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 2 * (Self.steps+1),
                           instanceCount: guides * Self.fibers)
        enc.setDepthStencilState(overlay)
        enc.setRenderPipelineState(resolve)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.setRenderPipelineState(fibersPass)
        enc.setDepthStencilState(closest)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 2 * (Self.steps+1),
                           instanceCount: guides * Self.fineCount, baseInstance: guides * Self.fibers)
    }

    // glTF has no standard dynamic strands. Export one tapered ribbon per
    // guide, without advancing or resetting the interactive simulation.
    var indices: [UInt16] {
        var result = [UInt16]()
        for i in 0..<guides {
            for k in 0..<Self.exportSteps {
                let b = UInt16(2 * (i * (Self.exportSteps+1) + k))
                result += [b,b+1,b+2,b+2,b+1,b+3]
            }
        }
        return result
    }

    var uv: [SIMD2<Float>] {
        var result = [SIMD2<Float>]()
        for i in 0..<guides {
            for k in 0...Self.exportSteps {
                let y = Float(k) / Float(Self.exportSteps)
                let x = Float(i % 8) / 8
                result += [SIMD2(x,y), SIMD2(x+0.125,y)]
            }
        }
        return result
    }

    func ribbons(skull: M) -> [V] {
        let p = rest.contents().assumingMemoryBound(to: V.self)
        var xyz = [V]()
        for i in 0..<guides {
            let a = Float(i)*2.4
            for k in 0...Self.exportSteps {
                let j = i*(Self.steps+1)+k*2
                let width = 0.006 * (1 - simd_smoothstep(Float(0.75), 1, Float(k) / Float(Self.exportSteps)))
                let axis = simd_normalize(p[j + (k == Self.exportSteps ? 0 : 2)] - p[j - (k == 0 ? 0 : 2)])
                let offset = simd_normalize(simd_cross(axis,V(sin(a),0,cos(a)))) * width
                for q in [p[j]-offset,p[j]+offset] {
                    let v = skull * SIMD4(q,1)
                    xyz.append(V(v.x,-v.y,-v.z))
                }
            }
        }
        return xyz
    }

    static func texture(_ tint: V, highlights: Float) throws -> Data {
        guard let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 512, pixelsHigh: 256,
            bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 24), let rgb = image.bitmapData else { throw GNMError.image }
        for y in 0..<256 {
            for x in 0..<512 {
                let i = y*image.bytesPerRow + x*3
                let tone = 0.86 + 0.18*sin(Float(x)*2.2) + 0.21*sin(Float(x)*0.11)
                let light = highlights * pow(max(0, sin(Float(x)*0.135)), 6)
                let value = tint * (tone - 0.13 * cos(Float(y)*0.036)) + V(0.37,0.29,0.19)*light
                for j in 0...2 { rgb[i+j] = UInt8(clamping: Int(value[j]*255)) }
            }
        }
        guard let png = image.representation(using: .png, properties: [:]) else { throw GNMError.image }
        return png
    }

    static let shader = """
    constant uint intervals = \(steps);
    constant uint followers = \(fibers);
    constant uint layerSize = \(perLayer);
    float3 shadowCell(float3 p, constant float4x4 &light) {
        return (light*float4(p,1)).xyz * float3(222,222,70) + float3(48,64,16);
    }
    kernel void depositHair(device atomic_uint *bins [[buffer(0)]], device const float3 *p [[buffer(1)]],
                            constant float4x4 &light [[buffer(2)]], uint id [[thread_position_in_grid]]) {
        uint i = id + id/intervals;
        float3 a = shadowCell(p[i],light), b = shadowCell(p[i+1],light);
        for (uint j = 0; j < 6; j++) {
            int3 q = int3(mix(a,b,(j+0.5f)/6));
            if (all(q>=0) && all(q<int3(96,128,32)))
                atomic_fetch_add_explicit(bins+(q.y*96+q.x)*32+q.z,1,memory_order_relaxed);
        }
    }
    kernel void integrateHair(device uint *bins [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        uint sum = 0;
        for (uint i=0; i<32; ++i) {
            uint k = 32*id+i, n = bins[k];
            bins[k] = sum+n/2;
            sum += n;
        }
    }
    float transmittance(float3 p, constant float4x4 &light, device const uint *bins) {
        float3 q = clamp(shadowCell(p,light)-0.5, float3(0),float3(94.99,126.99,31));
        uint3 a = uint3(q);
        float2 f = fract(q.xy);
        uint i = (a.y*96+a.x)*32+a.z;
        float v = mix(mix(float(bins[i]),float(bins[i+32]),f.x),
                      mix(float(bins[i+3072]),float(bins[i+3104]),f.x),f.y);
        return exp(-0.024*v);
    }
    float3 contact(float3 q, constant float4x4 *m) {
        float3 body = (m[2]*float4(q,1)).xyz;
        float2 delta = body.xz - float2(0,0.008);
        float radius = mix(0.062,0.088,smoothstep(0.19,0.27,body.y));
        body.xz += delta * max(0.0f, radius / max(0.0001f,length(delta)) - 1);
        // Separate the front and rear locks around the cut bust. A floor
        // alone lets a strand reappear underneath the shoulder in profile.
        float2 radii = float2(0.143,0.106);
        float2 chest = body.xz + float2(0,0.014);
        float extent = 1.0 - smoothstep(0.102,0.194,body.y);
        float distance = length(chest / radii);
        body.xz += chest*max(0.0f, extent/max(distance,0.0001f)-1);
        float3 world = (m[1]*float4(body,1)).xyz;
        float3 head = (m[4]*float4(world,1)).xyz;
        float3 r = float3(0.078,0.107,0.099);
        float3 v = (head-float3(0,0.299,0.024))/r;
        head += r*v*max(0.0f,1.0/max(0.001f,length(v))-1.0);
        return (m[0]*float4(head,1)).xyz;
    }
    kernel void simulateHair(device const float3 *rest [[buffer(0)]],
                             device float3 *points [[buffer(1)]], device float3 *velocity [[buffer(2)]],
                             constant float4x4 *m [[buffer(3)]], constant float &dt [[buffer(4)]],
                             uint id [[thread_position_in_grid]]) {
        uint base = id * (intervals + 1);
        uint steps = uint(max(1.0f,ceil(dt * 100)));
        float h = max(0.0f,dt) / float(steps);
        float3 down = -m[1][1].xyz;
        // Advance the whole chain together. Contact corrections must not
        // become unbounded momentum at the next link or on a short frame.
        for (uint j = 0; j < steps; ++j) {
            float3 parent = 0, previousTarget = 0, grand = 0, prior = 0;
            for (uint k = 0; k <= intervals; ++k) {
                uint i = base+k;
                float t = float(k)/float(intervals);
                float4 p = float4(rest[i],1);
                float loose = smoothstep(0.38, 0.98, t);
                float3 target = mix((m[0]*p).xyz, (m[1]*p).xyz, loose * 0.58);
                if (t > 0.38) target = contact(target,m);
                float3 q = target, v = 0;
                if (t > 0.38 && dt >= 0) {
                    q = points[i];
                    if (j == 0 && h > 0) {
                        float3 carried = (m[3]*float4(q,1)).xyz;
                        q += (carried-q)*(0.65-0.58*loose);
                    }
                    v = velocity[i] * exp(-10.5*h) + h * ((target-q) * (430-337*loose) + down * (1.2*loose));
                    q += v*h;
                    float3 edge = q - parent;
                    float length0 = distance(target,previousTarget);
                    // Compliant length and two-edge bend constraints.
                    float3 span = q - grand;
                    float bend = 1.0 / (1.0 + 0.00017 / max(h*h,1e-8f));
                    q += span * (distance(target,prior)/max(1e-6f,length(span))-1) * bend;
                    edge = q-parent;
                    q += edge*(length0/max(1e-6f,length(edge))-1)/(1+0.000012/max(h*h,1e-8f));
                    float3 d = q - target;
                    float limit = 0.006 + 0.039 * loose;
                    q = contact(target + d * min(1.0f,limit/max(1e-6f,length(d))),m);
                    if (h > 1e-6) {
                        v = mix(v,(q-points[i])/h,0.36);
                        v *= min(1.0f,0.45f/max(1e-6f,length(v)));
                    }
                }
                grand = parent;
                prior = previousTarget;
                parent = points[i] = q;
                velocity[i] = v;
                previousTarget = target;
            }
        }
    }

    float fiberNoise(uint x) {
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        return float(x ^ (x >> 16)) * 2.3283064e-10;
    }
    struct HairOut { float4 pos [[position]]; float3 color; float edge; float alpha; };
    vertex HairOut strandVertex(uint id [[vertex_id]], uint strand [[instance_id]],
                                device const float3 *xyz [[buffer(0)]], constant float4x4 *m [[buffer(1)]],
                                constant float4 &pigment [[buffer(2)]], device const uint *bins [[buffer(3)]],
                                constant float4x4 &lightMatrix [[buffer(4)]], constant uint &primary [[buffer(5)]]) {
        bool fine = strand >= primary;
        uint guide = fine ? (strand-primary)/\(fineCount) : strand/followers;
        uint k = id / 2;
        float age = float(k) / float(intervals);
        float a = fiberNoise(strand*7+1), b = fiberNoise(strand*7+2), c = fiberNoise(strand*7+3);
        float wisp = pow(c, 19.0f);
        float s = age * (1-0.069*a*a-0.19*wisp);
        float f = s*float(intervals);
        uint j = min(uint(f), intervals-1);
        uint i = guide*(intervals+1)+j;
        float u = f-float(j);
        float3 left = xyz[i+1]-xyz[i-uint(j>0)];
        float3 right = xyz[i+1+uint(j+1<intervals)]-xyz[i];
        float3 center = mix(xyz[i],xyz[i+1],u*u*(3-2*u)) + 0.5*u*(1-u)*((1-u)*left - u*right);
        float3 tangent = normalize(mix(left,right,u));
        float3 T = (m[0]*float4(tangent,0)).xyz;
        float angle = 6.28318*b + 2.0*s + 0.5*sin(17*s+a*6);
        float radius = (0.0046+0.0023*s+0.011*wisp) * sqrt(a);
        radius *= (0.74 + 0.26*smoothstep(0.0,0.2,s))*(0.79+0.21*sin(s*15+guide*0.3));
        float3 offset = float3(cos(angle), sin(31*s+b*9)*0.86, sin(angle));
        offset += float3(0.3,0.8,0.6) * sin(s*45+7*c) * (0.08+wisp*0.20);
        float3 pos = center + (offset - dot(offset,tangent)*tangent)*radius;
        float3 view = (m[0]*float4(pos,1)).xyz;
        float3 eye = normalize(-view);
        float3 normal = normalize(cross(T,eye));
        float edge = id % 2 == 0 ? -1 : 1;
        float width = (0.000089 + 0.000061*c) * (1.0-0.78*smoothstep(0.77,1.0,age));
        float size = max(width,view.z*(fine?0.00034:0.00052));
        float4 clip = m[1] * float4(view + normal*size*edge,1);
        float group = float(guide%layerSize)*0.232 + 0.52*float(guide/layerSize);
        float clump = sin(group+0.65*sin(2.38*group));
        float streak = fiberNoise(guide+3);
        float variation = fine ? 0.54 + 0.72*fiberNoise(strand*7+4) : 0.51 + 0.43*fiberNoise(strand*7+4) + 0.40*streak;
        variation *= 0.96 + 0.15*clump;
        float ribbon = guide < 8*layerSize ? exp(-0.018*powr(abs(float(guide%layerSize)-6.0),2.0)) : 0;
        float light = (0.23*pow(streak,5.0f)+0.18*pow(b,8.0f)+0.81*ribbon*streak)*pigment.w;
        float3 base = pigment.rgb * mix(float3(0.98,0.92,0.87),float3(1),pigment.g) + light*(1-pigment.rgb)*float3(0.82,0.67,0.50);
        float3 H = normalize(eye + normalize(float3(-0.54,-0.77,-0.46)));
        float th = dot(T,H) + 0.09*(a-0.5);
        float shine = 0.145*exp(-84*th*th) + 0.049*exp(-23*(th+0.32)*(th+0.32));
        float root = 0.42 + 0.58*smoothstep(0.0,0.145+0.049*streak,s);
        float layer = float((guide/layerSize)%4) / 3.0;
        root *= 0.76 + 0.31*layer;
        float3 backLight = normalize(float3(0.73,-0.41,0.55));
        float tt = dot(T,backLight) + dot(T,eye);
        float through = exp(-12*tt*tt)*pow(saturate(-dot(eye,backLight)),2.0f);
        base += through*float3(0.20,0.13,0.068)*sqrt(pigment.rgb);
        float3 rgb = (base + shine * float3(1,0.91,0.81)) * variation * root * (1 - 0.18*s);
        float3 local = (lightMatrix*float4(pos,1)).xyz;
        float direct = saturate(dot(normalize(local-float3(0,0.01,0)),float3(0,0,-1)));
        rgb *= (0.68+0.34*direct)*(0.55+0.45*transmittance(pos,lightMatrix,bins));
        float strength = (1.0-0.75*wisp)*(1-smoothstep(0.88,1.0,age))*smoothstep(0.0,0.055,s);
        return {clip, rgb, edge, strength * width/size};
    }
    fragment half4 surfaceStrand(HairOut v [[stage_in]]) {
        float alpha = saturate(v.alpha)*(1-smoothstep(0.08,1.0,abs(v.edge)));
        if (alpha < 0.025) discard_fragment();
        return half4(half3(v.color), half(0.61*alpha));
    }
    struct Coverage { half4 sum [[color(1)]]; half thickness [[color(2)]]; };
    fragment Coverage strandColor(HairOut v [[stage_in]]) {
        float alpha = saturate(v.alpha) * (1 - smoothstep(0.16,1.0,abs(v.edge)));
        float weight = alpha * exp2(clamp(74.0*(0.47-1/v.pos.w),-10.0,6.0));
        return {half4(float4(v.color,1)*weight),half(alpha)};
    }
    vertex float4 resolveVertex(uint id [[vertex_id]]) {
        return float4(id==1?3:-1,id==2?3:-1,0,1);
    }
    fragment half4 resolveStrands(half4 sum [[color(1)]], half thickness [[color(2)]]) {
        return half4(sum.rgb/max(sum.a,0.000001h),1.0h-exp(-1.5h*thickness));
    }
    """
}
