import Vision
import simd

// Disconnected v4 surfaces, in vertex order. Keep the original indices
// through posing so the eye pivots and sparse expression bases remain valid.
enum GNMPart: UInt8, CaseIterable {
    case skin, leftEye, rightEye, lowerTeeth, tongue, upperTeeth, leftCornea, rightCornea

    static let starts = [0,12466,12851,13236,14676,15609,17049,17435]

    init(_ id: Int) {
        self = Self(rawValue: UInt8(Self.starts.lastIndex { id >= $0 }!))!
    }

    static let attributes = (0..<GNMHead.count).map {
        SIMD2<UInt8>(GNMPart($0).rawValue, GNMHead.isEar($0) ? 1 : 0)
    }

    static func closure(_ points: [SIMD3<Float>], up: SIMD3<Float>) -> SIMD2<Float> {
        func closed(_ offset: Int) -> Float {
            let opening = simd_dot(points[1034+offset] - points[1022+offset],up)
            return 1 - simd_smoothstep(Float(0.0017), 0.0075, opening)
        }
        return SIMD2(closed(0),closed(6128))
    }

    // The fitted shell can poke through the upper lid during a wink.
    // Move both optical layers together, leaving the gaze pivot unchanged.
    static func seatEyes(_ points: inout [SIMD3<Float>], skull: simd_float4x4) {
        let up = skull.columns.1, axis = skull.columns.2
        let shut = closure(points, up: SIMD3(up.x,up.y,up.z))
        let forward = SIMD3(axis.x,axis.y,axis.z)
        for side in 0...1 {
            let retreat = forward * (0.00065 + 0.0019 * shut[side])
            for i in [1+side,6+side] {
                let end = i+1 == starts.count ? GNMHead.count : starts[i+1]
                for j in starts[i]..<end { points[j] -= retreat }
            }
            let close = simd_smoothstep(Float(0.72),0.98,shut[side])
            if close > 0 {
                for j in 1...7 {
                    let top = rims[18*side+j], bottom = rims[18*side+9+j]
                    let midpoint = points[bottom]*0.76 + points[top]*0.24
                    points[top] += (midpoint-points[top])*close
                    points[bottom] += (midpoint-points[bottom])*close
                }
            }
        }
    }

    // A frontal OO fit can recover lip protrusion but leave a wide slit.
    // Compress the inner lip corners and open the middle along the jaw axis.
    static func funnel(_ points: inout [SIMD3<Float>], skull: simd_float4x4, weight: Float) {
        let center = (points[12282]+points[12280])*0.5
        let inv = skull.transpose
        for i in 0..<starts[1] {
            let p = inv * SIMD4(points[i]-center,0)
            let r = simd_length(SIMD3(p.x, p.y*1.6, p.z*1.25))
            if r >= 0.028 { continue }
            let k = weight * (1-simd_smoothstep(Float(0.005),0.028,r))
            let middle = 1-simd_smoothstep(Float(0.002),0.013,abs(p.x))
            let dy = (1.35 * middle - 0.64) * p.y
            let v = skull * SIMD4(-0.41*p.x*k,dy*k,0.001*k,0)
            points[i] += SIMD3(v.x,v.y,v.z)
        }
    }

    // Upper and lower arcs start at the tear duct on each side. The last
    // two polylines track the wet edges of the lips from corner to corner.
    static let rims: [Int] = {
        let lid = [552,609,1038,1036,1034,1032,1030,1029,1041,
                   552,1016,1018,1020,1022,1024,1026,433,1041]
        return lid + lid.map { $0+6128 } + [11285,10765,12282,4637,5157,11285,10788,12280,4660,5157]
    }()

    static let material = """
    enum Part : uchar {
        skin, leftEye, rightEye, lowerTeeth, tongue, upperTeeth, leftCornea, rightCornea
    };

    float rimDistance(float2 p, constant float4 *rim, uint n) {
        float d = 1e5;
        for (uint i=1; i<n; ++i) {
            float2 a = p-rim[i-1].xy, b = rim[i].xy-rim[i-1].xy;
            float2 delta = a - b*saturate(dot(a,b)/max(1e-5f,dot(b,b)));
            d = min(d,dot(delta,delta));
        }
        return sqrt(d);
    }

    float3 eyeSurface(float2 uv, float4 iris, float closed, float3 n, float3 H,
                      texture2d<float> source, bool baking, float2 pos, constant float4 *rim) {
        constexpr sampler linearSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 q = (uv-iris.xy)/iris.zw;
        float r = length(q);
        // Sample the iris in the eye's reference pose. An occluded arc
        // must not drag a captured eyelash out onto the sclera during gaze.
        float2 sampleAt = q;
        if (q.y < -0.55) sampleAt.y = mix(q.y, -q.y, smoothstep(0.55,0.96,-q.y));
        float3 pigment = source.sample(linearSampler, iris.xy+sampleAt*iris.zw).rgb;
        float glint = smoothstep(0.68,0.95,min(pigment.g,pigment.b)) * (1-smoothstep(0.3,0.55,r));
        float ring = smoothstep(0.78,0.98,r);
        pigment *= 1 - 0.22*ring;
        float pupil = 1 - smoothstep(0.22,0.36,r);
        pigment = mix(pigment,min(pigment,float3(0.085,0.071,0.063)),pupil);
        float3 white = float3(0.739,0.699,0.672);
        white *= 1-0.18*smoothstep(1.2,2.1,r);
        white = mix(white,float3(0.65,0.38,0.35),0.64*smoothstep(1.5,2.05,abs(q.x)));
        float3 c = mix(pigment,white,smoothstep(0.88,1.02,r));
        float upper = rimDistance(pos,rim,9);
        float lower = rimDistance(pos,rim+9,9);
        float corner = min(distance(pos,rim[0].xy),distance(pos,rim[8].xy));
        c = mix(float3(0.64,0.395,0.36),c,smoothstep(0.4,3.3,corner));
        c *= 0.69+0.31*smoothstep(0.15,3.9,upper);
        c *= 0.81+0.19*smoothstep(0.08,1.0,lower);
        float meniscus = exp(-52.0*(lower-0.32)*(lower-0.32))*smoothstep(1.5,4.5,upper);
        float spec = baking ? 0 : pow(saturate(dot(n,H)),200.0) + 0.13*meniscus;
        float brightness = 1 - 0.135*smoothstep(0.02,0.80,-q.y);
        return saturate((c*brightness+0.75*glint+0.72*spec) * (1-0.4*closed));
    }

    float3 oralSurface(uchar part, float3 p, float3 n, float3 H, float3 L,
                       float3 reference, float gap, bool measured, bool baking, float2 pos, constant float4 *lips, float rounded) {
        float depth = smoothstep(81.0,124.0,p.z);
        float side = 1.0-smoothstep(8.0,34.0,abs(p.x));
        float exposure = smoothstep(0.15,3.5,gap);
        float3 cavity = float3(0.133,0.047,0.045);
        float upper = rimDistance(pos,lips,5);
        float lowerLip = rimDistance(pos,lips+5,5);
        float offset = abs(pos.x-lips[2].x);
        float contact = smoothstep(0.0,2.5,min(upper,lowerLip));
        float width = abs(lips[0].x-lips[4].x);
        exposure *= (0.82+0.18*contact) * (1-0.67*smoothstep(width*0.27,width*0.47,offset));
        exposure *= 1-0.95*rounded;
        float key = saturate(dot(n,L));
        float wet = baking ? 0 : pow(saturate(dot(n,H)),64.0);
        if (part == tongue) {
            float ridge = exp(-p.x*p.x/3.5);
            float papilla = fract(sin(dot(floor(p.xz*4.0),float2(11.13,25.71))) * 9431.3);
            float3 tissue = float3(0.62,0.263,0.264) * (0.96-0.08*ridge+0.08*papilla);
            float pink = smoothstep(0.065,0.23,reference.r-reference.g);
            if (measured) tissue = mix(tissue,reference,0.57*pink);
            float light = (0.54+0.46*key)*smoothstep(64.0,116.0,p.z);
            return mix(cavity,tissue+0.084*wet,light*contact*smoothstep(3.0,25.0,gap));
        }
        bool lower = part == lowerTeeth;
        float edge = lower ? p.y-217.0 : 244.0-p.y;
        float crown = smoothstep(0.6,4.4,edge);
        float3 gum = float3(0.46,0.174,0.161);
        // Extract enamel tint only. Reprojecting the whole smile duplicates
        // biting edges wherever the fitted teeth differ from the photograph.
        float3 enamel = float3(0.921,0.878,0.815);
        float ivory = smoothstep(0.52,0.77,reference.g) * (1-smoothstep(0.08,0.19,reference.r-reference.g));
        if (measured) enamel = mix(enamel,reference,0.26*ivory);
        enamel *= 0.93+0.07*smoothstep(3.0,10.0,edge);
        float3 material = mix(gum,enamel,crown);
        float light = (0.72+0.28*key)*(0.48+0.52*side)*depth;
        light *= 1-0.39*smoothstep(6.0,13.0,edge);
        light *= 0.93 + 0.07*smoothstep(0.5,9.5,gap);
        light *= lower ? 0.65+0.34*smoothstep(4.0,26.0,gap) : 1.0;
        return mix(cavity,material+0.041*wet,light*exposure);
    }
    """
}

extension GNMPart {
    // Fit the visible openings to the source portrait in pixels. Convert
    // residuals through the rigid skull transform before changing bind space.
    static func registration(_ fit: GNMPortrait, points: [SIMD3<Float>],
                             skull: simd_float4x4, pupils: inout [SIMD2<Float>]) -> [SIMD3<Float>]? {
        let detector = VNDetectFaceLandmarksRequest()
        try? VNImageRequestHandler(cgImage: fit.source).perform([detector])
        guard let faces = detector.results, faces.count == 1, let marks = faces[0].landmarks,
              let left = marks.leftEye, let right = marks.rightEye else { return nil }
        let w = Float(fit.source.width), h = Float(fit.source.height)
        let size = CGSize(width: fit.source.width, height: fit.source.height)
        let f = hypot(w,h) * 0.8660254
        func center(_ region: VNFaceLandmarkRegion2D) -> SIMD2<Float> {
            let pts = region.pointsInImage(imageSize: size)
            return pts.reduce(SIMD2<Float>.zero) { $0 + SIMD2(Float($1.x),h-Float($1.y)) } / Float(max(1,pts.count))
        }
        func shift(_ a: Int, _ b: Int, _ target: SIMD2<Float>) -> SIMD3<Float> {
            let p = (points[a]+points[b])*0.5 + fit.translation
            let projected = SIMD2(p.x,p.y)*(f/p.z) + SIMD2(w,h)*0.5
            let d = (target-projected)*(p.z/f)
            guard simd_length(d) < 0.007 else { return .zero }
            let v = skull.transpose * SIMD4(d.x,d.y,0,0)
            return SIMD3(v.x,v.y,v.z)
        }
        var eyes = [center(left),center(right)].sorted { $0.x > $1.x }
        if let a = marks.leftPupil, let b = marks.rightPupil {
            let centers = [center(a),center(b)].sorted { $0.x > $1.x }
            for i in 0...1 {
                pupils.append(centers[i]/SIMD2(w,h))
                eyes[i] += (centers[i]-eyes[i])*0.43
            }
        }
        return [shift(1034,1022,eyes[0]), shift(7162,7150,eyes[1]),
                marks.innerLips.map { shift(12282,12280,center($0)) } ?? .zero]
    }
}
