//! A request's directional ablation (`abi.Ablation`), resolved by the host from a profile the server loaded at launch.

pub const Request = struct {
    /// The profile's unit direction `[hidden]`, or with `rows` its write rows `[rows, hidden]` as given (a row's norm
    /// scales its layer); f32, owned by the server's profile set, which outlives every request.
    direction: []const f32,
    /// In (0, 1]: a strength of 0 never reaches the engine (the request runs as a standard one).
    strength: f32,
    /// The profile's content hash with the strength folded in (`abi.Ablation.key`).
    key: u64,
    /// Layered profile: row 0 the embedding, row `l + 1` layer `l`; 0 = one direction for every write.
    rows: u32 = 0,
    /// With `rows`: the unit read directions `[rows, hidden]`.
    read: []const f32 = &.{},
    /// The writes it ablates (`abi.ablation_site_*` bits); 0 = every write.
    sites: u8 = 0,

    /// The model width the profile was made for.
    pub fn hidden(self: Request) usize {
        return if (self.rows == 0) self.direction.len else self.direction.len / self.rows;
    }
};
