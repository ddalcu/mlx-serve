import Metal
import simd

// A root or a Gaussian stays on one triangle. Its barycentric coordinates
// come from the instance ID, so expressions need only the posed vertex buffer.
struct GNMSurfaceDetail {
    typealias Anchor = SIMD4<UInt16>
    private let pipeline: MTLRenderPipelineState
    private let depth: MTLDepthStencilState
    private let roots: MTLBuffer
    private let beardStart, skinStart, cropStart, count: Int

    static func anchors(_ head: GNMHead, hair: GNMHairStyle = .original) -> [Anchor] {
        var roots = [Anchor](), beard = [Anchor](), skin = [Anchor](), crop = [Anchor]()
        for side in [0,18] {
            for j in 1..<8 {
                let a = UInt16(GNMPart.rims[side+j]), b = UInt16(GNMPart.rims[side+j+1])
                roots += Array(repeating: Anchor(a,b,a,1),count: 16)
            }
        }
        for i in stride(from: 0,to: head.triangles.count,by: 3) {
            let a = head.triangles[i], b = head.triangles[i+1], c = head.triangles[i+2]
            guard max(a,b,c) < 12466 else { continue }
            let p = head.rest[Int(a)]*1000, q = head.rest[Int(b)]*1000, r = head.rest[Int(c)]*1000
            let mid = (p+q+r)/3
            let x = abs(mid.x), y = mid.y
            if (hair == .buzz || hair == .short) && y > 217 && (y > 305 || mid.z < 78),
               !GNMHead.isEar(Int(a)), !GNMHead.isEar(Int(b)), !GNMHead.isEar(Int(c)) {
                let area = simd_length(simd_cross(q-p,r-p))*0.5
                crop += Array(repeating: Anchor(a,b,c,hair == .buzz ? 4 : 5), count: Int(min(700,area*2.7)))
            }
            guard y > 178, y < 363, mid.z > 62, x < 69 else { continue }
            let norm = simd_cross(q-p,r-p)
            guard norm.z > 0 else { continue }
            let area = min(55,simd_length(norm)*0.5)
            let brow = (x-34)/24
            if abs(brow)<1, abs(y-(321-6*brow*brow)) < 7 {
                roots += Array(repeating: Anchor(a,b,c,0), count: Int(1+area*2.5))
            }
            let jaw = y < 213+0.68*x && (y > 192 || mid.z > 99)
            let moustache = y > 244 && y < 254 - 0.23*x && x < 30
            if (jaw || moustache) && (abs(y-232) > 14 || x > 34) {
                beard += Array(repeating: Anchor(a,b,c,2), count: Int(area*1.7+0.5))
            }
            if mid.z > 88 && y > 200 && abs(y-233)+max(0,x-28)>17 &&
                (abs(y-302)>13 || abs(x-32)>20) {
                skin += Array(repeating: Anchor(a,b,c,3), count: Int(area*2.7+0.5))
            }
        }
        return roots + beard + skin + crop
    }

    init(device: MTLDevice, library: MTLLibrary, head: GNMHead, samples: Int, hair: GNMHairStyle) throws {
        let all = Self.anchors(head, hair: hair)
        count = all.count
        beardStart = all.firstIndex { $0.w >= 2 } ?? count
        skinStart = all.firstIndex { $0.w >= 3 } ?? count
        cropStart = all.firstIndex { $0.w >= 4 } ?? count
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = .lessEqual
        guard let roots = device.makeBuffer(bytes: all, length: count*MemoryLayout<Anchor>.stride),
              let depth = device.makeDepthStencilState(descriptor: d) else { throw GNMError.image }
        self.roots = roots
        self.depth = depth
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = library.makeFunction(name: "surfaceVertex")
        p.fragmentFunction = library.makeFunction(name: "surfaceColor")
        p.rasterSampleCount = samples
        p.depthAttachmentPixelFormat = .depth32Float
        if hair == .long { GNMHair.targets(p) }
        let color = p.colorAttachments[0]!
        color.pixelFormat = .bgra8Unorm
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .sourceAlpha
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipeline = try device.makeRenderPipelineState(descriptor: p)
    }

    func draw(_ enc: MTLRenderCommandEncoder, positions: MTLBuffer, normals: MTLBuffer, photo: MTLBuffer,
              texture: MTLTexture, matrices: [simd_float4x4], style: GNMStyle, groom: GNMGroom, rest: MTLBuffer) {
        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(depth)
        enc.setCullMode(.none)
        for (i,b) in [roots,positions,normals,photo].enumerated() { enc.setVertexBuffer(b,offset:0,index:i) }
        enc.setVertexTexture(texture,index:0)
        enc.setVertexBytes(matrices,length:192,index:4)
        var hair = SIMD4(style.facialColor.rgb(groom),style.facial == .beard ? Float(1) : 0)
        enc.setVertexBytes(&hair,length:16,index:5)
        enc.setVertexBuffer(rest,offset:0,index:6)
        var scalp = SIMD4(style.color.rgb(groom), style.highlights)
        enc.setVertexBytes(&scalp,length:16,index:7)
        enc.drawPrimitives(type:.triangleStrip,vertexStart:0,vertexCount:8,
                           instanceCount:style.facial == .none ? beardStart : skinStart)
        if count > cropStart {
            enc.drawPrimitives(type:.triangleStrip,vertexStart:0,vertexCount:8,
                instanceCount:count-cropStart,baseInstance:cropStart)
        }
        if style.splats && cropStart > skinStart {
            enc.drawPrimitives(type:.triangleStrip,vertexStart:0,vertexCount:4,
                instanceCount:cropStart-skinStart,baseInstance:skinStart)
        }
    }

    static let shader = """
    struct DetailOut { float4 pos [[position]]; half4 color; float2 local; };
    vertex DetailOut surfaceVertex(uint id [[vertex_id]], uint seed [[instance_id]],
                device const ushort4 *anchors [[buffer(0)]], device const float3 *vertices [[buffer(1)]],
                device const float3 *normals [[buffer(2)]], device const float4 *photo [[buffer(3)]],
                constant float4x4 *m [[buffer(4)]], constant float4 &tint [[buffer(5)]],
                device const float3 *rest [[buffer(6)]], constant float4 &scalp [[buffer(7)]],
                texture2d<float> source [[texture(0)]]) {
        constexpr sampler linearSampler(coord::normalized,filter::linear,address::clamp_to_edge);
        ushort4 ids = anchors[seed];
        float a = fiberNoise(5*seed+1), b = fiberNoise(5*seed+2), c = fiberNoise(5*seed+3);
        float r = sqrt(a);
        float3 w = ids.w==1 ? float3(1-a,a,0) : float3(1-r,r*(1-b),r*b);
        float3 p = vertices[ids.x]*w.x+vertices[ids.y]*w.y+vertices[ids.z]*w.z;
        float3 n = normalize(normals[ids.x]*w.x+normals[ids.y]*w.y+normals[ids.z]*w.z);
        float4 ref = photo[ids.x]*w.x+photo[ids.y]*w.y+photo[ids.z]*w.z;
        float2 uv = ref.xy/max(0.001f,ref.w);
        float3 sample = source.sample(linearSampler,uv,level(0)).rgb;
        float edge = (id&1) ? 1 : -1;
        float3 z = m[2][2].xyz, up = m[2][1].xyz;
        float3 side = normalize(cross(up,n));
        float3 eye = normalize(-(m[0]*float4(p,1)).xyz);
        float3 normal = (m[0]*float4(n,0)).xyz;
        if (ids.w==3) {
            // Two tangent radii and the surface normal define the covariance
            // of a thin anisotropic splat. Keep its color residual in photo space.
            float2 xy = float2(edge, id>1 ? 1 : -1)*2.6;
            float2 px = 1.0/float2(source.get_width(),source.get_height());
            float3 avg = (source.sample(linearSampler,uv+float2(px.x,0),level(0)).rgb
                        + source.sample(linearSampler,uv-float2(px.x,0),level(0)).rgb
                        + source.sample(linearSampler,uv+float2(0,px.y),level(0)).rgb
                        + source.sample(linearSampler,uv-float2(0,px.y),level(0)).rgb)*0.25;
            float3 color = clamp((sample-avg)*2.6,-0.065,0.065);
            float alpha = 0.32*smoothstep(0.55,0.88,ref.z)*smoothstep(0.35,0.85,dot(normal,eye));
            float3 tangent = side*cos(c*6.28)+cross(n,side)*sin(c*6.28);
            p += n*0.00006 + tangent*xy.x*0.00024 + cross(n,tangent)*xy.y*0.00016;
            return {m[1]*(m[0]*float4(p,1)),half4(float4(color,alpha)),xy};
        }
        float3 radial = p-m[2][3].xyz;
        float s = sign(dot(radial,m[2][0].xyz));
        float t = float(id/2)/3;
        float3 axis, rgb;
        float width = 0.00016, alpha = 0.55;
        if (ids.w>=4) {
            float3 home = (rest[ids.x]*w.x+rest[ids.y]*w.y+rest[ids.z]*w.z)*1000;
            float mask = cropMask(home);
            if (mask < 0.01) return {float4(2,2,2,1),half4(0),float2(0)};
            bool buzz = ids.w==4;
            float rise = smoothstep(307.0,397.0,home.y);
            float jitter = fiberNoise(5*seed+4);
            float strand = fiberNoise(5*seed+5);
            float bend = sin(home.x*0.105+home.z*0.072)*0.22;
            float3 flow = -z*(0.48+rise) + m[2][0].xyz*(0.33*rise+bend+0.86*(jitter-0.5))-up*(1.0-rise);
            flow -= n*dot(n,flow);
            float h = buzz ? 0.0012+0.0016*c : mix(0.003,0.016,rise)*(0.52+0.58*c);
            axis = (flow + n*(buzz ? 0.83 : 0.58-0.48*t))*h*mask;
            width = buzz ? 0.00014 : 0.00018;
            alpha = mask*(buzz ? 0.42 : 0.68)*(0.54+0.46*smoothstep(290.0,355.0,home.y));
            float gloss = (0.1+0.8*pow(strand,3.0))*scalp.w;
            rgb = scalp.rgb*(0.58+0.47*strand+gloss)*(0.76+0.24*rise);
        } else if (ids.w==1) {
            axis = (z*0.83 + up*(t*0.9-0.10) + m[2][0].xyz*s*(0.12+0.35*b))*(0.003+0.004*c);
            // The blink reference already includes the downturned lashes.
            uint eyeOffset = ids.x < 6128 ? 0 : 6128;
            float gap = dot(vertices[1034+eyeOffset]-vertices[1022+eyeOffset],up);
            alpha *= smoothstep(0.0025,0.0065,gap);
            p += z*0.0004;
            width = 0.000145;
            rgb = float3(0.078,0.054,0.039);
        } else if (ids.w==0) {
            float band = abs(dot(radial,m[2][0].xyz));
            axis = (side*s + up*(0.72-15*band+0.38*(b-0.5)) + n*0.12)*(0.002+0.003*c);
            alpha *= 1-smoothstep(0.21,0.48,sample.g);
            rgb = sample*0.45;
        } else {
            float y = dot(radial,up);
            float h = mix(0.001+0.002*c,0.009+0.020*c,tint.w);
            float3 dir = y > 0.243 ? side*s*0.82-up*0.64 : side*(b-0.5)*0.6-up;
            axis = (dir+0.43*n+0.18*z)*h;
            rgb = tint.rgb*(0.54+0.5*b);
            alpha = mix(0.43,0.82,tint.w);
        }
        p += n*0.00009 + t*axis;
        float3 view = (m[0]*float4(p,1)).xyz;
        view += normalize(cross((m[0]*float4(axis,0)).xyz,eye))*edge*width*(1-0.8*t);
        return {m[1]*float4(view,1),half4(float4(rgb,alpha*(1-0.72*t))),float2(edge,4)};
    }
    fragment half4 surfaceColor(DetailOut d [[stage_in]], half4 skinLight [[color(0)]]) {
        if (d.local.y > 3) return half4(d.color.rgb,d.color.a*half(exp(-0.5*d.local.x*d.local.x)));
        // Apply just the measured high frequencies to the shaded surface.
        return half4(saturate(skinLight.rgb+d.color.rgb),d.color.a*half(exp(-0.5*dot(d.local,d.local))));
    }
    """
}
