//! The audio encoder numbers of a Qwen3-ASR pack, apart from `model.zig` so a plugin that only listens can take them.

/// `thinker_config.audio_config` of a Qwen3-ASR pack (mlx-audio's `AudioEncoderConfig`).
pub const QwenAudioConfig = struct {
    d_model: u32 = 1024,
    layers: u32 = 24,
    heads: u32 = 16,
    ffn: u32 = 4096,
    mel_bins: u32 = 128,
    downsample: u32 = 480,
    /// Half a conv chunk in mel frames.
    n_window: u32 = 50,
    /// Attention window in mel frames.
    n_window_infer: u32 = 800,
    output_dim: u32 = 2048,
};
