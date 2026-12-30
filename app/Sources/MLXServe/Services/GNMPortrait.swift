import AppKit
import CoreGraphics
import MetalKit
import simd

struct GNMPortrait {
    static var installed: Bool {
        let dir = GNMHead.folder.appendingPathComponent("portrait")
        return ["neutral.bin", "face.metallib", "uv.bin"].allSatisfy { FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) }
    }

    private static let fitSize = 4 + 651 * 4
    let source: CGImage
    let identity: [Float]
    let translation: SIMD3<Float>
    let rotations: [SIMD3<Float>]
    let expression: [Float]

    // The renderer supplies the camera transform separately from the editable pose.
    var row: [Float] { [Float](repeating: 0, count: 11) + expression }

    static func fit(_ data: Data) throws -> [Float] {
        guard data.count == fitSize, data.prefix(4) == Data("GNP1".utf8) else { throw GNMError.invalidPortrait }
        var values = [Float](repeating: 0, count: 651)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0, from: 4..<fitSize) }
        guard values.allSatisfy({ $0.isFinite }), values[255] > 0 else { throw GNMError.invalidPortrait }
        return values
    }

    init(data: Data, source: CGImage) throws {
        let fit = try Self.fit(data)
        self.source = source
        identity = Array(fit[0..<253])
        translation = SIMD3(fit[253], fit[254], fit[255])
        expression = Array(fit[256..<639])
        rotations = stride(from: 639, to: 651, by: 3).map { SIMD3(fit[$0], fit[$0+1], fit[$0+2]) }
    }
}

// Face-only adaptation of Face Talk's mac/Metal/StellaRenderer.swift. Reuse
// its compiled face.vertex, uniforms and attribute layout. The fragment stage
// replaces Stella's baked complexion with the source-camera texture.
final class GNMStellaRenderer {
    private typealias V = SIMD3<Float>
    private typealias M = simd_float4x4
    let device: MTLDevice
    let portrait: GNMPortrait
    private let queue: MTLCommandQueue
    private let materialLibrary: MTLLibrary
    private let pipeline: MTLRenderPipelineState
    private let samples: Int
    private let depth: MTLDepthStencilState
    private let indices, photo, neutral, referenceNormals, parts: MTLBuffer
    private let irises: [SIMD4<Float>]
    private let texture, visibility: MTLTexture
    private let detail: GNMSurfaceDetail
    private let hair: GNMHair?
    let groom: GNMGroom
    let hairStyle: GNMHairStyle
    let canRestyle: Bool
    var style = GNMStyle()
    let referenceImage: CGImage?
    var hasLongHair: Bool { hair != nil }
    private let projections: MTLBuffer
    private let views: [MTLTexture]
    var viewCount: Int { views.count + 1 }
    private let head: GNMHead
    private let first: [Float]
    private let projection: M
    private let center: V
    private let patches: [SIMD4<Float>]

    private static let material = """
    #include <metal_stdlib>
    using namespace metal;
    \(GNMPart.material)
    float transmittance(float3 p, constant float4x4 &light, device const uint *bins);
    struct Surface {
        float4 position [[position]];
        float3 bind [[user(loc0)]];
        float3 normal [[user(loc1)]];
        float4 photo [[user(loc2)]];
        float3 restNormal [[user(loc10)]];
        float3 view [[user(loc11)]];
    };
    vertex Surface atlasMain(uint corner [[vertex_id]], device const ushort *indices [[buffer(0)]],
                             device const float2 *uv [[buffer(1)]], device const float4 *photo [[buffer(2)]],
                             device const float3 *neutral [[buffer(3)]], device const float3 *normal [[buffer(4)]]) {
        ushort i = indices[corner];
        Surface out;
        out.position = float4(uv[corner] * float2(2,-2) + float2(-1,1), 0, 1);
        out.bind = neutral[i] * 1000;
        out.photo = photo[i];
        out.normal = out.restNormal = normal[i];
        out.view = float3(0,0,-1);
        return out;
    }
    // Preserve fine texture while suppressing large changes of pigmentation
    // or lighting. Atlas gutters must never introduce a ridge at a UV seam.
    kernel void skinDetail(texture2d<float, access::read> photo [[texture(0)]],
                           texture2d<float, access::write> normal [[texture(1)]],
                           texture2d<float, access::write> material [[texture(2)]],
                           uint2 xy [[thread_position_in_grid]]) {
        float4 c = photo.read(xy);
        float3 luma = float3(0.2126,0.7152,0.0722);
        float brightness = dot(c.rgb, luma);
        float2 gradient = 0;
        float roughness = 0.82;
        if (c.a > 0.5 && min(xy.x, xy.y) > 1 && max(xy.x, xy.y) < photo.get_width()-2) {
            float4 l = photo.read(xy-uint2(1,0)), r = photo.read(xy+uint2(1,0));
            float4 u = photo.read(xy-uint2(0,1)), d = photo.read(xy+uint2(0,1));
            if (l.a*r.a*u.a*d.a > 0.5) {
                float2 slope = float2(dot((r-l).rgb,luma), dot((d-u).rgb,luma));
                gradient = clamp(slope * 0.80, -0.14, 0.14) * (1.0 - smoothstep(0.14,0.32,length(slope)));
                float detail = abs(brightness - dot((l+r+u+d).rgb,luma)*0.25);
                roughness = clamp(0.83 - 0.27 * brightness + detail, 0.52, 0.88);
            }
        }
        normal.write(float4(0.5 + 0.5 * normalize(float3(-gradient,1)), 1), xy);
        material.write(float4(1, roughness, 0, 1), xy);
    }

    float3 projected(device const float4 *maps, uint view, uint3 ids, float3 bary) {
        uint3 offset = ids + view * 17821;
        return maps[offset.x].xyz * bary.x + maps[offset.y].xyz * bary.y + maps[offset.z].xyz * bary.z;
    }

    // Stable in millimetres on the neutral head, including GLB texture baking.
    float cropMask(float3 p) {
        float x = abs(p.x);
        float front = smoothstep(51.0,100.0,p.z);
        float back = 1-smoothstep(-38.0,22.0,p.z);
        float line = 318.0 - 90*back + 38*front + 10*smoothstep(18.0,51.0,x)*front;
        float temple = (p.z-64)*0.061;
        line -= 24*exp(-temple*temple)*smoothstep(50.0,68.0,x);
        line += 1.4*sin(0.19*p.x+0.25*p.z)+0.8*sin(0.7*p.x);
        return smoothstep(line-4.0,line+mix(26.0,11.0,front),p.y);
    }

    fragment float4 skinMain(Surface in [[stage_in]], uint tri [[primitive_id]], float3 bary [[barycentric_coord]],
                             texture2d<float> source [[texture(0)]],
                             array<texture2d<float>, 15> extra [[texture(2)]],
                             device const ushort *indices [[buffer(1)]], device const float4 *maps [[buffer(2)]],
                             constant uint &count [[buffer(3)]], constant float4 &pose [[buffer(4)]],
                             depth2d<float, access::read> front [[texture(1)]],
                             device const uchar2 *parts [[buffer(5)]], constant float4 *eyes [[buffer(6)]],
                             constant float4x4 &lightMatrix [[buffer(8)]], device const uint *bins [[buffer(9)]],
                             constant float4 &crop [[buffer(10)]], device const float3 *posed [[buffer(7)]], constant float4 *patches [[buffer(0)]]) {
        constexpr sampler linearSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 uv = in.photo.xy / max(in.photo.w, 0.001);
        float3 n = normalize(in.normal);
        float3 ref = normalize(in.restNormal);
        float3 L = normalize(float3(-0.48, -0.42, -0.77));
        float3 eye = normalize(-in.view);
        float3 H = normalize(eye + L);
        float3 color = source.sample(linearSampler, uv).rgb;
        float border = min(min(uv.x, uv.y), min(1-uv.x, 1-uv.y));
        uint2 dim = uint2(front.get_width(), front.get_height());
        float d = front.read(uint2(clamp(uv * float2(dim), 0.0, float2(dim-1))));
        float behind = in.photo.w - 0.01 / max(1.0 - d, 1e-6);
        float jaw = 1.0 - smoothstep(193.0, 220.0, in.bind.y);
        float visible = smoothstep(0.0, 0.008, border) * smoothstep(-0.12, 0.12, in.photo.z)
                      * (1.0 - smoothstep(0.002, 0.007 + 0.016 * jaw, behind));
        // A grazing camera ray stretches an ear across the temple. Fade
        // toward skin sampled in bind space, so it stays put during motion.
        float3 p = in.bind;
        bool baking = in.view.z < 0;
        uint3 ids = uint3(indices[3*tri], indices[3*tri+1], indices[3*tri+2]);
        uchar part = parts[ids.x].x;
        uint sideIndex = p.x > 0 ? 0 : 1;
        float closed = eyes[2][sideIndex];
        float2 local = 0;
        if (part != skin) {
            float3 q = posed[ids.x]*bary.x + posed[ids.y]*bary.y + posed[ids.z]*bary.z;
            local = 1000*float2(dot(eyes[3],float4(q,1)),dot(eyes[4],float4(q,1)));
        }
        if (part == leftEye || part == rightEye || part == leftCornea || part == rightCornea) {
            float3 eyeColor = eyeSurface(uv, eyes[sideIndex], closed, n, H, source, baking, local, eyes+5+18*sideIndex);
            if (closed > 0.8 && count == 16) {
                float2 lid = projected(maps,10,ids,bary).xy;
                eyeColor = mix(eyeColor,extra[10].sample(linearSampler,lid).rgb,smoothstep(0.8,1.0,closed));
            }
            return float4(eyeColor,1);
        }
        if (part == lowerTeeth || part == tongue || part == upperTeeth) {
            float3 refColor = color;
            if (count == 16) {
                uint idx = part == upperTeeth ? 6 : 7;
                refColor = extra[idx].sample(linearSampler,projected(maps,idx,ids,bary).xy).rgb;
            }
            float3 inside = oralSurface(part,p,n,H,L,refColor,abs(pose.w),count == 16 || pose.w < 0,baking,local,eyes+41,pose.x == \(GNMAngle.allCases.firstIndex(of: .round)! - 1) ? pose.y : 0);
            return float4(inside,1);
        }
        if (p.y < 160 && pose.z < 0.5 && !baking && border < 0) discard_fragment();
        if (p.y < 160 && baking) {
            float2 reflected = 1.0 - abs(uv - 1.0);
            color = source.sample(linearSampler, abs(reflected)).rgb;
            visible = mix(visible, smoothstep(0.1, 0.55, in.photo.z), 1.0 - smoothstep(135.0, 160.0, p.y));
        }
        float side = smoothstep(43.0, 64.0, abs(p.x)) * smoothstep(155.0, 205.0, p.y);
        float temple = side * smoothstep(20.0, 42.0, p.z);
        float grazing = smoothstep(0.05, 0.52, in.photo.z) * smoothstep(45.0, 83.0, p.z);
        visible *= mix(1.0, grazing, temple);
        // Unwrap around the skull. Use an integer number of mirrored
        // patches per turn so both sides meet at the back of the head.
        float azimuth = atan2(p.x, p.z - 18.0) / (2.0 * M_PI_F);
        float2 plane = float2(16.0 * azimuth, p.y / 32.0);
        float2 altPlane = float2(21.0 * azimuth + p.y / 65.0, p.y / 24.0 + p.x / 77.0);
        float2 offset = abs(fract(plane + 0.024 * sin(p.yx * 0.32)) * 4.0 - 2.0) - 1.0;
        float2 alt = abs(fract(altPlane) * 4.0 - 2.0) - 1.0;
        float4 left = patches[0], right = patches[1], brow = patches[2];
        float3 a = source.sample(linearSampler, left.xy + left.zw * offset).rgb;
        float3 b = source.sample(linearSampler, right.xy + right.zw * alt).rgb;
        float3 c = source.sample(linearSampler, brow.xy + brow.zw * offset.yx).rgb;
        float3 fill = mix(a, b, 0.28 + 0.44 * smoothstep(-38.0, 38.0, p.x));
        fill = mix(fill, c, 0.15 + 0.47 * smoothstep(278.0, 343.0, p.y));
        float shade = baking ? 0.87 : 0.58 + 0.39 * saturate(dot(n, L)) + 0.12 * saturate(dot(n, eye));
        shade *= 0.78 + 0.22 * smoothstep(190.0, 255.0, p.y);
        // Approximate inverse studio irradiance in linear light. Warm
        // diffuse wraps farther into the terminator than blue.
        float2 px = 1.0/float2(source.get_width(),source.get_height());
        float3 leftPx = source.sample(linearSampler,uv-float2(px.x,0)).rgb;
        float3 rightPx = source.sample(linearSampler,uv+float2(px.x,0)).rgb;
        float3 topPx = source.sample(linearSampler,uv-float2(0,px.y)).rgb;
        float3 lowPx = source.sample(linearSampler,uv+float2(0,px.y)).rgb;
        float3 mean = 0.25*(leftPx+rightPx+topPx+lowPx);
        float2 slope = float2(rightPx.g-leftPx.g,lowPx.g-topPx.g);
        float face = smoothstep(0.32,0.88,in.photo.z)*smoothstep(185.0,221.0,p.y);
        float micro = face*(1-smoothstep(0.04,0.15,length(slope)));
        float3 normal = normalize(n+float3(-slope,0)*micro*0.98);
        float3 wrap = float3(0.36,0.20,0.13);
        float3 original = 0.54 + 0.52*saturate((dot(ref,L)+wrap)/(1+wrap));
        float3 diffuse = 0.48 + 0.61*saturate((dot(normal,L)+wrap)/(1+wrap));
        float3 albedo = color*color/original;
        float3 lit = sqrt(max(float3(0),albedo*(baking ? float3(0.92) : diffuse)));
        lit += (mean-color)*float3(0.13,0.06,0.025)*micro;
        float shine = baking ? 0.0 : pow(saturate(dot(normal,H)), 48.0);
        float3 result = mix(fill * shade, lit, visible);
        if (count > 1) {
            float bearing = abs(atan2(p.x, p.z - 18.0));
            float3 oblique = projected(maps, sideIndex, ids, bary);
            float edge = min(min(oblique.x, oblique.y), min(1-oblique.x, 1-oblique.y));
            float weight = smoothstep(0.43, 0.92, bearing) * smoothstep(0.04, 0.42, oblique.z)
                         * smoothstep(0.0, 0.024, edge);
            // Oblique views sometimes project the far eyebrow onto the temple.
            float browZone = (1-smoothstep(8.0,24.0,abs(p.y-323.0)))*smoothstep(38.0,57.0,abs(p.x));
            weight *= 1-browZone;
            float neck = 1.0 - smoothstep(165.0, 208.0, p.y);
            weight = mix(weight, smoothstep(0.12, 0.35, bearing) * (1.0 - smoothstep(1.50, 1.88, bearing)), neck);
            float gain = baking ? 1.0 : 0.82 + 0.22 * saturate(dot(n,L));
            float2 obliqueUV = abs(1.0 - abs(oblique.xy - 1.0));
            float3 obliqueColor = extra[sideIndex].sample(linearSampler, obliqueUV).rgb;
            // A turned view can project gray backdrop onto the jaw.
            float jawBand = smoothstep(147.0,186.0,p.y) * (1.0 - smoothstep(227.0,250.0,p.y));
            float skinTone = max(0.025,fill.r-fill.b);
            float cheek = jawBand*smoothstep(25.0,48.0,abs(p.x));
            float conf = smoothstep(0.13,0.57,(color.r-color.b)/skinTone);
            weight = mix(weight,1.0,cheek*(1-conf));
            result = mix(result,fill*shade,cheek*(1-conf));
            float coverage = smoothstep(0.07,0.46,(obliqueColor.r-obliqueColor.b)/skinTone);
            obliqueColor = mix(obliqueColor,fill*0.76,jawBand*(1-coverage));
            result = mix(result, obliqueColor * gain, weight);
            if (count >= 7) {
                float3 profile = projected(maps, sideIndex + 2, ids, bary);
                float3 rear = projected(maps, 4, ids, bary);
                float2 crown = projected(maps, 5, ids, bary).xy;
                float2 profileUV = abs(1.0 - abs(profile.xy - 1.0));
                float3 sideColor = extra[sideIndex+2].sample(linearSampler, profileUV).rgb;
                float3 rearColor = extra[4].sample(linearSampler, rear.xy).rgb;
                float3 topColor = extra[5].sample(linearSampler, crown).rgb;
                float sideMix = smoothstep(0.76, 1.18, bearing);
                float backMix = smoothstep(1.87, 2.43, bearing);
                float ear = dot(float3(parts[ids.x].y,parts[ids.y].y,parts[ids.z].y),bary);
                // The rear camera sees the back of the pinna. Suppress
                // backdrop and hair at the ear boundary when the silhouettes differ.
                float warm = max(0.025, fill.r - fill.b);
                float earSkin = smoothstep(0.08, 0.42, (rearColor.r - rearColor.b) / warm);
                float3 posterior = mix(fill * float3(0.94, 0.81, 0.79), rearColor, earSkin * 0.72);
                rearColor = mix(rearColor, posterior, ear);
                float rim = smoothstep(0.1, 0.52, (sideColor.r - sideColor.b) / warm);
                sideColor = mix(sideColor, posterior, ear * (1.0 - rim));
                sideColor = mix(sideColor, fill*0.73, jawBand*(1.0-rim));
                backMix = mix(backMix, smoothstep(-0.08, 0.42, ref.z) * (1.0 - smoothstep(-0.3, 0.05, profile.z)), ear);
                sideMix = mix(sideMix, smoothstep(1.41, 1.63, bearing), neck);
                sideMix = max(sideMix,cheek*smoothstep(0.39,1.13,bearing)*rim);
                // Keep the frontal source up to the forehead. The crown shot
                // takes over before a grazing ray samples the backdrop.
                float topMix = smoothstep(345.0, 394.0, p.y);
                topMix = max(topMix, smoothstep(349.0,384.0,p.y)*(1-smoothstep(0.03,0.42,in.photo.z)));
                result = mix(result, sideColor * gain, sideMix);
                result = mix(result, rearColor * gain, backMix);
                result = mix(result, topColor * gain, topMix);
                // Keep the pinna's ridges in profile, with rear visibility across the helix.
                float earView = smoothstep(-0.33,0.34,-ref.z);
                float3 pinna = mix(posterior,sideColor,earView);
                pinna *= float3(1.035,0.983,0.976);
                float recess = baking ? 1.0 : 0.76 + 0.19*saturate(dot(n,L)) + 0.14*saturate(dot(n,eye));
                result = mix(result, pinna * recess, ear*0.84);
            }
        }
        if (count == 16 && p.z > 60 && abs(p.x) < 68) {
            float x = abs(p.x);
            float lid = (1-smoothstep(9.0,21.0,abs(p.y-301.0))) * (1-smoothstep(14.0,26.0,abs(x-31.0)));
            if (closed*lid > 0.001) {
                float2 pt = projected(maps,10,ids,bary).xy;
                result = mix(result,extra[10].sample(linearSampler,pt).rgb,closed*lid);
            }
            if (pose.y > 0.01 && p.y < 282 && p.y > 163) {
                uint index = uint(pose.x);
                float3 pt = projected(maps,index,ids,bary);
                float3 detail = extra[index].sample(linearSampler,pt.xy).rgb;
                float mask = (1-smoothstep(45.0,66.0,x))*smoothstep(170.0,203.0,p.y)
                    * (1-smoothstep(248.0,279.0,p.y))*smoothstep(0.08,0.48,pt.z);
                float inner = (1-smoothstep(25.0,36.0,x))*(1-smoothstep(3.0,10.0,abs(p.y-233.0)));
                result = mix(result,detail,mask*pose.y*(1-inner)*0.72);
            }
        }
        if (pose.z > 0.5 && !baking) {
            float rear = 1.0 - smoothstep(-25.0,24.0,p.z);
            float temple = smoothstep(47.0,80.0,abs(p.x)) * (1.0 - smoothstep(73.0,112.0,p.z));
            float shade = max(rear,temple) * smoothstep(125.0,294.0,p.y);
            shade = max(shade, smoothstep(346.0,389.0,p.y));
            float3 pos = posed[ids.x]*bary.x + posed[ids.y]*bary.y + posed[ids.z]*bary.z;
            result *= (1.0 - 0.76 * shade) * (0.68 + 0.32 * transmittance(pos,lightMatrix,bins));
            // A common neckline across the edited camera views keeps shirt
            // edges from jumping into the neck at a change of projection.
            float neckline = 85.0 + min(31.0,0.0046*p.x*p.x) + 15.0*(1.0-smoothstep(9.0,83.0,p.z));
            float collar = 1.0 - smoothstep(-0.65,0.65,p.y-neckline);
            float3 cloth = float3(0.092,0.097,0.112)*(0.65+0.41*saturate(dot(n,L)));
            result = mix(result, cloth, collar);
        }
        if (crop.w > 0 && p.y > 211) {
            float ear = dot(float3(parts[ids.x].y,parts[ids.y].y,parts[ids.z].y),bary);
            float coverage = cropMask(p)*(1-ear);
            float grain = fract(52.982*fract(dot(floor(p*3.0),float3(0.067,0.00584,0.093))));
            float density = mix(0.45,0.97,crop.w-1) + (grain-0.5)*0.17;
            density *= mix(0.53,1.0,smoothstep(295.0,357.0,p.y));
            float3 pigment = crop.rgb*(0.78+0.22*saturate(dot(n,L)))*(0.86+0.24*grain);
            result = mix(result,pigment,coverage*saturate(density));
            shine *= 1-coverage;
        }
        if (count < 16 && p.z > 116 && abs(p.x) < 31 && abs(p.y-232.0) < 13) {
            // Never carry a strip of white enamel onto the lips of a smiling input.
            float enamel = smoothstep(0.48,0.7,color.g) * (1.0-smoothstep(0.08,0.18,color.r-color.g));
            result = mix(result, fill * float3(0.89,0.65,0.70), enamel);
        }
        // The inside of the cheeks shares the skin mesh. Suppress the
        // projection of the exterior cheek and chin onto the oral cavity.
        float mouth = (1-smoothstep(26.0,34.0,abs(p.x))) * smoothstep(32.0,52.0,p.z)
                    * (1-smoothstep(13.0,22.0,abs(p.y-233.0)));
        float inner = smoothstep(1.0,6.0,126.0-0.022*p.x*p.x-p.z);
        result = mix(result,float3(0.166,0.054,0.055),inner*mouth);
        float lip = mouth * (1-inner) * smoothstep(117.0,129.0,p.z)
                  * (1-smoothstep(2.0,5.5,abs(p.y-233.0))) * (1-smoothstep(14.0,26.0,abs(p.x)));
        float open = smoothstep(0.5,4.0,abs(pose.w));
        float3 vermilion = fill*float3(0.86,0.61,0.65);
        result = mix(result,vermilion,open*lip*0.36);
        return float4(saturate(result + (0.026+0.057*lip) * shine), 1);
    }
    """ + "\n" + GNMHair.shader + "\n" + GNMSurfaceDetail.shader

    init(device: MTLDevice, head: GNMHead, portrait: GNMPortrait, first: [Float],
         references: [GNMReference] = [], hairStyle: GNMHairStyle = .original, canRestyle: Bool = false, referenceImage: CGImage? = nil, groom: GNMGroom = GNMGroom()) throws {
        self.hairStyle = hairStyle
        self.canRestyle = canRestyle
        let longHair = hairStyle == .long
        self.groom = groom
        self.device = device
        self.head = head
        self.portrait = portrait
        self.first = first
        let url = GNMHead.folder.appendingPathComponent("portrait/face.metallib")
        let vertex = try device.makeLibrary(URL: url)
        let fragment = try device.makeLibrary(source: Self.material, options: nil)
        materialLibrary = fragment
        self.referenceImage = referenceImage
        samples = device.supportsTextureSampleCount(4) && device.supportsFamily(.apple4) ? 4 : 1
        detail = try GNMSurfaceDetail(device: device, library: fragment, head: head, samples: samples, hair: hairStyle)
        self.hair = longHair ? try GNMHair(device: device, library: fragment, scalp: head.rest, samples: samples, groom: groom) : nil
        let p = MTLRenderPipelineDescriptor()
        p.label = "Stella • GNM portrait"
        p.vertexFunction = vertex.makeFunction(name: "vertexMain")
        p.fragmentFunction = fragment.makeFunction(name: "skinMain")
        p.colorAttachments[0].pixelFormat = .bgra8Unorm
        p.depthAttachmentPixelFormat = .depth32Float
        let layout = MTLVertexDescriptor()
        let formats: [MTLVertexFormat] = [.float3, .float3, .float4, .float4, .float4, .float4, .float4,
                                           .float4, .float, .float3, .float3, .float3, .float3, .float3]
        for (i, format) in formats.enumerated() {
            layout.attributes[i].format = format
            layout.attributes[i].bufferIndex = 8 + i
            layout.layouts[8 + i].stride = 16
            if ![0, 1, 2, 11, 12].contains(i) {
                layout.layouts[8 + i].stepFunction = .constant
                layout.layouts[8 + i].stepRate = 0
            }
        }
        p.vertexDescriptor = layout
        p.rasterSampleCount = samples
        if longHair { GNMHair.targets(p) }
        pipeline = try device.makeRenderPipelineState(descriptor: p)
        let desc = MTLDepthStencilDescriptor()
        desc.depthCompareFunction = .lessEqual
        desc.isDepthWriteEnabled = true
        guard let depth = device.makeDepthStencilState(descriptor: desc),
              let queue = device.makeCommandQueue() else { throw GNMError.message("Metal setup failed.") }
        self.depth = depth
        self.queue = queue
        let source = portrait.source
        texture = try MTKTextureLoader(device: device).newTexture(cgImage: source, options: [
            .SRGB: false, .origin: MTKTextureLoader.Origin.topLeft.rawValue
        ])
        guard [0, 2, 6, 15].contains(references.count) else { throw GNMError.invalidPortrait }
        let loader = MTKTextureLoader(device: device)
        views = try references.map {
            try loader.newTexture(cgImage: $0.image, options: [.SRGB: false, .origin: MTKTextureLoader.Origin.topLeft.rawValue])
        }
        let coordinates = try references.flatMap { try $0.coordinates(head: head, hair: hairStyle == .original && !canRestyle) }
        projections = try Self.buffer(device, coordinates.isEmpty ? [.zero] : coordinates)
        let width = Float(source.width), height = Float(source.height)
        let f = hypot(width, height) * 0.8660254
        projection = M(SIMD4(2*f/width, 0, 0, 0), SIMD4(0, -2*f/height, 0, 0),
                       SIMD4(0, 0, 1, 1), SIMD4(0, 0, -0.01, 0))
        let posed = Self.points(head, portrait, first, first)
        let normals = Self.normals(posed, head.triangles)
        var uv = [SIMD4<Float>]()
        uv.reserveCapacity(posed.count)
        for (i, point) in posed.enumerated() {
            let v = point + portrait.translation
            let facing = -simd_dot(normals[i], simd_normalize(v))
            uv.append(SIMD4(v.x * f / width + 0.5 * v.z, v.y * f / height + 0.5 * v.z, facing, v.z))
        }
        center = posed[12271] + portrait.translation + V(0, -0.035, 0.115)
        indices = try Self.buffer(device, head.triangles)
        parts = try Self.buffer(device, GNMPart.attributes)
        irises = [17303,17689].enumerated().map { side,i in
            let q = uv[i]
            var center = SIMD2(q.x,q.y) / max(q.w,0.001)
            if head.pupils.count == 2 && simd_distance(center,head.pupils[side]) < 0.02 { center = head.pupils[side] }
            return SIMD4(center.x,center.y,0.0058*f/width/q.w,0.0058*f/height/q.w)
        }
        photo = try Self.buffer(device, uv)
        referenceNormals = try Self.buffer(device, normals)
        neutral = try Self.buffer(device, head.rest)
        // Project an 8 mm patch on each cheek and the forehead of the v4 rig.
        patches = [6809, 681, 12339].map { i in
            let q = uv[i]
            return SIMD4(q.x, q.y, 0.008 * f / width, 0.008 * f / height) / max(q.w, 0.001)
        }
        let size = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: source.width,
                                                           height: source.height, mipmapped: false)
        size.storageMode = .private
        size.usage = [.renderTarget, .shaderRead]
        guard let map = device.makeTexture(descriptor: size) else { throw GNMError.image }
        visibility = map
        // Keep the nearest surface in the original camera. Otherwise a cheek
        // or an ear hidden in frame one is painted onto the side of the skull.
        p.rasterSampleCount = 1
        p.fragmentFunction = nil
        for i in 0...2 { p.colorAttachments[i].pixelFormat = .invalid }
        let zPipeline = try device.makeRenderPipelineState(descriptor: p)
        try encode(output: nil, depthTexture: map, row: first, turn: 0, tilt: 0, drawable: nil, state: zPipeline)
    }

    private static func buffer<T>(_ device: MTLDevice, _ values: [T]) throws -> MTLBuffer {
        try values.withUnsafeBytes { bytes in
            guard let data = device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
            else { throw GNMError.message("Cannot allocate Metal mesh.") }
            return data
        }
    }

    private static func points(_ head: GNMHead, _ fit: GNMPortrait, _ first: [Float], _ row: [Float]) -> [V] {
        var delta = zip(row, first).map(-)
        for i in 0..<383 { delta[11+i] += fit.expression[i] }
        var p = head.pose(delta, camera: fit.rotations)
        let skull = head.transforms(delta,camera:fit.rotations).1
        GNMPart.seatEyes(&p, skull: skull)
        let active = head.activation(zip(row,first).map(-))
        if Int(active.x) == GNMAngle.allCases.firstIndex(of: .round)! - 1, active.y > 0 {
            GNMPart.funnel(&p, skull: skull, weight: active.y)
        }
        return p
    }

    static func normals(_ points: [SIMD3<Float>], _ indices: [UInt16]) -> [SIMD3<Float>] {
        var normals = [V](repeating: .zero, count: points.count)
        for i in stride(from: 0, to: indices.count, by: 3) {
            let a = Int(indices[i]), b = Int(indices[i+1]), c = Int(indices[i+2])
            let n = simd_cross(points[b] - points[a], points[c] - points[a])
            normals[a] += n
            normals[b] += n
            normals[c] += n
        }
        for i in normals.indices where simd_length_squared(normals[i]) > 0 {
            normals[i] = simd_normalize(normals[i])
        }
        return normals
    }

    private(set) var gpuSeconds: Double = 0

    func draw(to output: MTLTexture, depthTexture: MTLTexture, row: [Float], turn: Float,
              tilt: Float = 0, drawable: CAMetalDrawable? = nil, time: Double = CACurrentMediaTime()) throws {
        try encode(output: output, depthTexture: depthTexture, row: row, turn: turn, tilt: tilt,
                   drawable: drawable, state: pipeline, time: time)
    }

    private func encode(output: MTLTexture?, depthTexture: MTLTexture, row: [Float],
                        turn: Float, tilt: Float, drawable: CAMetalDrawable?, state: MTLRenderPipelineState, time: Double = CACurrentMediaTime()) throws {
        let points = Self.points(head, portrait, first, row)
        let positions = try Self.buffer(device, points)
        let normals = try Self.buffer(device, Self.normals(points, head.triangles))
        let rotation = simd_quatf(angle: turn, axis: V(0,1,0)) * simd_quatf(angle: tilt, axis: V(1,0,0))
        var view = M(rotation)
        view.columns.3 = SIMD4(center + rotation.act(portrait.translation - center), 1)
        view.columns.3.z += 0.05 * abs(sin(turn)) + 0.019 * (1 - cos(turn))
        var uniforms = [Float](repeating: 0, count: 196)
        func put<T>(_ value: T, _ index: Int) {
            withUnsafeBytes(of: value) { src in
                uniforms.withUnsafeMutableBytes { dst in
                    (dst.baseAddress! + index * 4).copyMemory(from: src.baseAddress!, byteCount: src.count)
                }
            }
        }
        put(projection, 0)
        put(view, 32)
        put(simd_float3x3(rotation), 48)
        put(matrix_identity_float4x4, 92)
        put(matrix_identity_float4x4, 108)
        let pass = MTLRenderPassDescriptor()
        if let output {
            let color = pass.colorAttachments[0]!
            color.texture = output
            color.loadAction = .clear
            color.clearColor = MTLClearColorMake(0.09, 0.095, 0.11, 1)
            color.storeAction = .store
        }
        if let output, samples > 1 {
            // Tile-local supersampling retains subpixel lashes and strand tips.
            func multisample(_ format: MTLPixelFormat) throws -> MTLTexture {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: output.width,
                                                                 height: output.height, mipmapped: false)
                d.textureType = .type2DMultisample
                d.sampleCount = samples
                d.usage = .renderTarget
                d.storageMode = .memoryless
                guard let t = device.makeTexture(descriptor: d) else { throw GNMError.image }
                return t
            }
            let color = pass.colorAttachments[0]!
            color.texture = try multisample(output.pixelFormat)
            color.resolveTexture = output
            color.storeAction = .multisampleResolve
            pass.depthAttachment.texture = try multisample(.depth32Float)
        } else {
            pass.depthAttachment.texture = depthTexture
        }
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = output == nil ? .store : .dontCare
        guard let command = queue.makeCommandBuffer() else { throw GNMError.image }
        if output != nil, let hair {
            let (neck, skull) = head.transforms(zip(row, first).map(-), camera: portrait.rotations)
            try hair.advance(command, skull: skull, neck: neck, time: time, view: view)
            for index in 1...2 {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: index == 1 ? .rgba16Float : .r16Float,
                    width: depthTexture.width, height: depthTexture.height, mipmapped: false)
                if samples > 1 { d.textureType = .type2DMultisample; d.sampleCount = samples }
                d.storageMode = device.supportsFamily(.apple4) ? .memoryless : .private
                d.usage = .renderTarget
                guard let attachment = device.makeTexture(descriptor: d) else { throw GNMError.image }
                pass.colorAttachments[index].texture = attachment
                pass.colorAttachments[index].loadAction = .clear
                pass.colorAttachments[index].storeAction = .dontCare
                pass.colorAttachments[index].clearColor = MTLClearColorMake(0,0,0,0)
            }
        }
        guard let enc = command.makeRenderCommandEncoder(descriptor: pass)
        else { throw GNMError.message("Cannot encode the portrait pass.") }
        enc.label = "Stella face"
        enc.setRenderPipelineState(state)
        enc.setDepthStencilState(depth)
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.back)
        enc.setVertexBytes(uniforms, length: 196 * 4, index: 0)
        let zero = [Float](repeating: 0, count: 24)
        enc.setVertexBytes(zero, length: 96, index: 1)
        for i in 0..<14 {
            switch i {
            case 0: enc.setVertexBuffer(positions, offset: 0, index: 8)
            case 1: enc.setVertexBuffer(normals, offset: 0, index: 9)
            case 2: enc.setVertexBuffer(photo, offset: 0, index: 10)
            case 11: enc.setVertexBuffer(neutral, offset: 0, index: 19)
            case 12: enc.setVertexBuffer(referenceNormals, offset: 0, index: 20)
            default: enc.setVertexBytes(zero, length: 16, index: 8+i)
            }
        }
        if output != nil {
            bindSkin(enc, row: row, points: points, positions: positions)
        }
        enc.drawIndexedPrimitives(type: .triangle, indexCount: head.triangles.count, indexType: .uint16,
                                  indexBuffer: indices, indexBufferOffset: 0)
        if output != nil {
            let skull = head.transforms(zip(row, first).map(-), camera: portrait.rotations).1
            detail.draw(enc, positions: positions, normals: normals, photo: photo, texture: texture,
                        matrices: [view,projection,skull],style:style,groom:groom,rest:neutral)
            hair?.draw(enc, view: view, projection: projection, style: style)
        }
        enc.endEncoding()
        if let drawable { command.present(drawable) }
        command.commit()
        if drawable == nil {
            command.waitUntilCompleted()
            gpuSeconds = command.gpuEndTime - command.gpuStartTime
            if let error = command.error { throw error }
        }
    }

    private func bindSkin(_ enc: MTLRenderCommandEncoder, row: [Float], points: [V], positions: MTLBuffer) {
        let expression = viewCount == 16 ? head.activation(zip(row, first).map(-)) : .zero
        let skull = head.transforms(zip(row, first).map(-), camera: portrait.rotations).1
        let up = skull.columns.1
        let axis = V(up.x,up.y,up.z)
        let closed = GNMPart.closure(points, up: axis)
        let inv = skull.inverse
        var optics = irises + [SIMD4(closed.x,closed.y,0,0),inv.transpose.columns.0,inv.transpose.columns.1]
        for id in GNMPart.rims { optics.append((inv * SIMD4(points[id],1)) * 1000) }
        var light = hair?.light ?? matrix_identity_float4x4
        var crop = SIMD4(style.color.rgb(groom), hairStyle == .short ? Float(2) : hairStyle == .buzz ? 1 : 0)
        enc.setFragmentBytes(&crop, length: 16, index: 10)
        enc.setFragmentBytes(&light, length: 64, index: 8)
        enc.setFragmentBuffer(hair?.density ?? positions, offset: 0, index: 9)
        enc.setFragmentBuffer(positions, offset: 0, index: 7)
        enc.setFragmentBuffer(parts, offset: 0, index: 5)
        enc.setFragmentBytes(optics, length: optics.count*16, index: 6)
        let gap = max(0.01, 1000 * simd_dot(points[12282] - points[12280], axis))
        var pose = SIMD4<Float>(expression.x, expression.y, hasLongHair ? 1 : 0, head.hasOpenMouth ? -gap : gap)
        enc.setFragmentBytes(&pose, length: 16, index: 4)
        enc.setFragmentBytes(patches, length: patches.count * 16, index: 0)
        enc.setFragmentTexture(texture, index: 0)
        enc.setFragmentTexture(visibility, index: 1)
        enc.setFragmentBuffer(indices, offset: 0, index: 1)
        enc.setFragmentBuffer(projections, offset: 0, index: 2)
        var count = UInt32(viewCount)
        enc.setFragmentBytes(&count, length: 4, index: 3)
        for i in 0..<15 { enc.setFragmentTexture(i < views.count ? views[i] : texture, index: 2+i) }
    }

    // The v4 rig reuses the unit square for each disconnected part. Keep
    // the skin above seven separate tiles for the eyes and oral surfaces.
    static func atlasUV(_ uv: SIMD2<Float>, vertex: UInt16) -> SIMD2<Float> {
        let point = SIMD2(uv.x, 1 - uv.y)
        let part = GNMPart(Int(vertex))
        if part == .skin { return SIMD2(point.x, point.y * 0.875) }
        return (point + SIMD2(Float(part.rawValue-1), 7)) / 8
    }

    func glb(row: [Float]) throws -> Data {
        let data = try Data(contentsOf: GNMHead.folder.appendingPathComponent("portrait/uv.bin"))
        guard data.count == head.triangles.count * 8 else { throw GNMError.invalidRig }
        let uv = data.withUnsafeBytes { bytes in
            zip(bytes.bindMemory(to: SIMD2<Float>.self), head.triangles).map { Self.atlasUV($0, vertex: $1) }
        }
        guard uv.allSatisfy({ (0...1).contains($0.x) && (0...1).contains($0.y) }) else { throw GNMError.invalidRig }
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = materialLibrary.makeFunction(name: "atlasMain")
        p.fragmentFunction = materialLibrary.makeFunction(name: "skinMain")
        p.colorAttachments[0].pixelFormat = .bgra8Unorm
        let bake = try device.makeRenderPipelineState(descriptor: p)
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 4096, height: 4096, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = [.renderTarget, .shaderRead]
        guard let atlas = device.makeTexture(descriptor: desc) else { throw GNMError.image }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = atlas
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        guard let command = queue.makeCommandBuffer(), let enc = command.makeRenderCommandEncoder(descriptor: pass)
        else { throw GNMError.message("Cannot bake the portrait.") }
        enc.setRenderPipelineState(bake)
        let buffers = [indices, try Self.buffer(device, uv), photo, neutral, referenceNormals]
        for (i, buffer) in buffers.enumerated() { enc.setVertexBuffer(buffer, offset: 0, index: i) }
        let posed = Self.points(head, portrait, first, row)
        bindSkin(enc, row: row, points: posed, positions: try Self.buffer(device, posed))
        // Extend edge colors into the atlas gutters before the exact pass.
        // Bilinear filtering would otherwise pull black into UV seams.
        for (x, y) in [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0), (0.0, 0.0)] {
            enc.setViewport(MTLViewport(originX: x, originY: y, width: Double(atlas.width),
                                        height: Double(atlas.height), znear: 0, zfar: 1))
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: uv.count)
        }
        enc.endEncoding()
        desc.usage = .shaderWrite
        guard let normal = device.makeTexture(descriptor: desc), let material = device.makeTexture(descriptor: desc),
              let fn = materialLibrary.makeFunction(name: "skinDetail"),
              let compute = command.makeComputeCommandEncoder() else { throw GNMError.image }
        let detail = try device.makeComputePipelineState(function: fn)
        compute.setComputePipelineState(detail)
        compute.setTexture(atlas, index: 0)
        compute.setTexture(normal, index: 1)
        compute.setTexture(material, index: 2)
        compute.dispatchThreads(MTLSize(width: atlas.width, height: atlas.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: detail.threadExecutionWidth, height: 8, depth: 1))
        compute.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        func png(_ texture: MTLTexture) throws -> Data {
            try autoreleasepool {
                let image = try Self.readback(texture)
                guard let bytes = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
                else { throw GNMError.image }
                return bytes
            }
        }
        // Convert the fitted camera's right/down/forward axes to Y-up glTF.
        let points = posed.map { V($0.x, -$0.y, -$0.z) }
        var locks: (GNMHair, [V], Data?)?
        if let hair {
            let (_, skull) = head.transforms(zip(row, first).map(-), camera: portrait.rotations)
            locks = (hair, hair.ribbons(skull: skull), try GNMHair.texture(style.color.rgb(groom), highlights: style.highlights))
        }
        return try head.glb(points: points, skin: (uv, png(atlas), png(normal), png(material)), hair: locks)
    }

    func snapshot(row: [Float], turn: Float = 0, tilt: Float = 0, time: Double = CACurrentMediaTime()) throws -> CGImage {
        let w = portrait.source.width, h = portrait.source.height
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        d.storageMode = .shared
        d.usage = .renderTarget
        guard let output = device.makeTexture(descriptor: d) else { throw GNMError.image }
        d.pixelFormat = .depth32Float
        d.storageMode = .private
        guard let depth = device.makeTexture(descriptor: d) else { throw GNMError.image }
        try encode(output: output, depthTexture: depth, row: row, turn: turn, tilt: tilt, drawable: nil, state: pipeline, time: time)
        return try Self.readback(output)
    }

    private static func readback(_ output: MTLTexture) throws -> CGImage {
        let w = output.width, h = output.height
        var data = Data(count: w*h*4)
        data.withUnsafeMutableBytes {
            output.getBytes($0.baseAddress!, bytesPerRow: w*4, from: MTLRegionMake2D(0,0,w,h), mipmapLevel: 0)
        }
        let alpha = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w*4,
                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: [.byteOrder32Little, alpha], provider: provider,
                  decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        else { throw GNMError.image }
        return image
    }
}
