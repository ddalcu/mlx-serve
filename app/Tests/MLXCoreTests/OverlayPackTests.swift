import XCTest
@testable import MLXCore

final class OverlayPackTests: XCTestCase {
    private func makeTempDir(_ name: String) throws -> String {
        let dir = NSTemporaryDirectory() + "overlay-pack-test-\(UUID().uuidString)/\(name)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeSafetensors(at path: String, keys: [String]) throws {
        var headerObj: [String: Any] = ["__metadata__": ["format": "pt"]]
        for (i, k) in keys.enumerated() {
            headerObj[k] = ["dtype": "BF16", "shape": [2], "data_offsets": [i * 4, (i + 1) * 4]]
        }
        let headerData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var len = UInt64(headerData.count).littleEndian
        var blob = Data(bytes: &len, count: 8)
        blob.append(headerData)
        blob.append(Data(count: keys.count * 4))
        try blob.write(to: URL(fileURLWithPath: path))
    }

    private let sampleManifestJSON = """
    {
      "version": 1,
      "base_match": {
        "model_types": ["qwen3_5", "prism_hadamard_qwen35"],
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "dense_only": true,
        "exclude_markers": ["looped_qwen", "loop_adapter.safetensors"]
      },
      "default_bases": {
        "4bit": "ddalcu/Qwen3.8-27B-MLX-Serve-4bit",
        "6bit": "ddalcu/Qwen3.8-27B-MLX-Serve-6bit",
        "8bit": "ddalcu/Qwen3.8-27B-MLX-Serve-8bit"
      },
      "files": [
        { "remote": "v3.1/ckpt_200.safetensors", "local": "loop_adapter.safetensors", "index": true },
        { "remote": "model-mtp.safetensors", "local": "model-mtp.safetensors", "strip_base_prefixes": ["mtp.", ".mtp."] }
      ],
      "skip_base_entries": ["model-mtp.safetensors", "mtp", "drafter"],
      "config_patch": {
        "looped_qwen": {
          "core_start": 24,
          "core_end": 40,
          "num_passes": 3,
          "loop_cd_omega": 0.15
        }
      }
    }
    """

    func testManifestParseAndRamTierSelection() throws {
        let m = try OverlayPack.parseManifest(data: Data(sampleManifestJSON.utf8))
        XCTAssertEqual(m.version, 1)
        XCTAssertEqual(m.files.count, 2)
        XCTAssertEqual(m.defaultBaseRepo(ramGB: 24), "ddalcu/Qwen3.8-27B-MLX-Serve-4bit")
        XCTAssertEqual(m.defaultBaseRepo(ramGB: 36), "ddalcu/Qwen3.8-27B-MLX-Serve-6bit")
        XCTAssertEqual(m.defaultBaseRepo(ramGB: 64), "ddalcu/Qwen3.8-27B-MLX-Serve-8bit")
    }

    func testManifestRejectsUnsafePathsAndRepos() {
        let bad = [
            #"{"version":2,"base_match":{"model_types":["qwen3_5"]},"files":[{"remote":"a","local":"b"}]}"#,
            #"{"version":1,"base_match":{"model_types":["qwen3_5"]},"default_bases":{"4bit":"../evil/repo"},"files":[{"remote":"a","local":"b"}]}"#,
            #"{"version":1,"base_match":{"model_types":["qwen3_5"]},"files":[{"remote":"../secret","local":"b"}]}"#,
            #"{"version":1,"base_match":{"model_types":["qwen3_5"]},"files":[{"remote":"a","local":"config.json"}]}"#,
        ]
        for raw in bad {
            XCTAssertThrowsError(try OverlayPack.parseManifest(data: Data(raw.utf8)), raw)
        }
    }

    func testFindLocalBaseSkipsOverlaysIncompleteAndMoEAndPicksRamTier() throws {
        let m = try OverlayPack.parseManifest(data: Data(sampleManifestJSON.utf8))
        let root = try makeTempDir("roots")
        let fm = FileManager.default

        func makePack(_ rel: String, cfg: String, shard: Bool = true, partial: Bool = false, extraFile: String? = nil) throws -> String {
            let dir = (root as NSString).appendingPathComponent(rel)
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try cfg.write(toFile: (dir as NSString).appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            if shard {
                try writeSafetensors(at: (dir as NSString).appendingPathComponent("model.safetensors"), keys: ["model.embed_tokens.weight"])
            }
            if partial {
                try Data([0]).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors.partial")))
            }
            if let ex = extraFile {
                try Data([0]).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(ex)))
            }
            return dir
        }

        // Incompatible: MoE, already looped, partial download
        _ = try makePack("org/moe", cfg: #"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":64,"hidden_size":5120,"num_experts":8}}"#)
        _ = try makePack("org/already-looped", cfg: #"{"model_type":"qwen3_5","text_config":{"num_hidden_layers":64,"hidden_size":5120},"looped_qwen":{"num_passes":3}}"#)
        _ = try makePack("org/partial", cfg: #"{"model_type":"qwen3_5","quantization":{"bits":8,"mode":"affine"},"text_config":{"num_hidden_layers":64,"hidden_size":5120}}"#, partial: true)

        // Compatible: 4-bit and 8-bit
        let p4 = try makePack("ddalcu/Qwen3.8-27B-4bit", cfg: #"{"model_type":"qwen3_5","quantization":{"bits":4,"mode":"affine"},"text_config":{"num_hidden_layers":64,"hidden_size":5120}}"#)
        let p8 = try makePack("ddalcu/Qwen3.8-27B-8bit", cfg: #"{"model_type":"qwen3_5","quantization":{"bits":8,"mode":"affine"},"text_config":{"num_hidden_layers":64,"hidden_size":5120}}"#)

        let want4 = URL(fileURLWithPath: p4).resolvingSymlinksInPath().path
        let want8 = URL(fileURLWithPath: p8).resolvingSymlinksInPath().path
        XCTAssertEqual(OverlayPack.findLocalBase(matching: m.baseMatch, inRoots: [root], ramGB: 24), want4)
        XCTAssertEqual(OverlayPack.findLocalBase(matching: m.baseMatch, inRoots: [root], ramGB: 64), want8)
    }

    func testMaterializeCreatesZeroCopySymlinksMergesIndexAndPatchesConfig() throws {
        let m = try OverlayPack.parseManifest(data: Data(sampleManifestJSON.utf8))
        let baseDir = try makeTempDir("base")
        let destDir = try makeTempDir("dest")
        let fm = FileManager.default

        try #"{"model_type":"qwen3_5","quantization":{"bits":4,"mode":"affine"},"text_config":{"num_hidden_layers":64,"hidden_size":5120}}"#
            .write(toFile: (baseDir as NSString).appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "tokenizer".write(toFile: (baseDir as NSString).appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try writeSafetensors(at: (baseDir as NSString).appendingPathComponent("model-00001.safetensors"),
                             keys: ["model.embed_tokens.weight", "mtp.fc.weight"])
        try #"{"metadata":{},"weight_map":{"model.embed_tokens.weight":"model-00001.safetensors","mtp.fc.weight":"model-00001.safetensors"}}"#
            .write(toFile: (baseDir as NSString).appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try fm.createDirectory(atPath: (baseDir as NSString).appendingPathComponent("drafter"), withIntermediateDirectories: true)

        // Overlay files already downloaded into destDir
        try writeSafetensors(at: (destDir as NSString).appendingPathComponent("loop_adapter.safetensors"),
                             keys: ["workspace_entry.norm_s.weight", "core_steps.0.mixer.norm.weight"])
        try writeSafetensors(at: (destDir as NSString).appendingPathComponent("model-mtp.safetensors"),
                             keys: ["mtp.fc.weight"])

        try OverlayPack.materialize(manifest: m, baseDir: baseDir, destDir: destDir)

        // Base weight shard and tokenizer are symlinked, drafter is skipped
        let shardAttrs = try fm.attributesOfItem(atPath: (destDir as NSString).appendingPathComponent("model-00001.safetensors"))
        XCTAssertEqual(shardAttrs[.type] as? FileAttributeType, .typeSymbolicLink)
        XCTAssertTrue(fm.fileExists(atPath: (destDir as NSString).appendingPathComponent("tokenizer.json")))
        XCTAssertFalse(fm.fileExists(atPath: (destDir as NSString).appendingPathComponent("drafter")))

        // Merged index strips base mtp.fc.weight and adds adapter keys
        let idxData = try Data(contentsOf: URL(fileURLWithPath: (destDir as NSString).appendingPathComponent("model.safetensors.index.json")))
        let idx = try XCTUnwrap(JSONSerialization.jsonObject(with: idxData) as? [String: Any])
        let wmap = try XCTUnwrap(idx["weight_map"] as? [String: String])
        XCTAssertEqual(wmap["model.embed_tokens.weight"], "model-00001.safetensors")
        XCTAssertNil(wmap["mtp.fc.weight"])
        XCTAssertEqual(wmap["workspace_entry.norm_s.weight"], "loop_adapter.safetensors")

        // Merged config has looped_qwen block and LoopCD route recognizes it
        let cfgData = try Data(contentsOf: URL(fileURLWithPath: (destDir as NSString).appendingPathComponent("config.json")))
        let cfg = try XCTUnwrap(JSONSerialization.jsonObject(with: cfgData) as? [String: Any])
        let lq = try XCTUnwrap(cfg["looped_qwen"] as? [String: Any])
        XCTAssertEqual(lq["num_passes"] as? Int, 3)
        XCTAssertEqual(ModelSettingsApply.loopCdRoute(modelType: "qwen3_5", path: destDir), .hiddenOnly)
    }
}
