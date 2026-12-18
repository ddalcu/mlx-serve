import SwiftUI

/// Model Settings' expert streaming: how many experts per routed layer stay in RAM, drawn as where the pack's bytes go.
struct ExpertStreamingSection: View {
    @Binding var setting: StreamExperts?
    let plan: ExpertStreamPlan

    private var rows: Int? { setting.map { $0.rows(of: plan.bank.experts) } }

    var body: some View {
        Section {
            Toggle(isOn: Binding(get: { setting != nil }, set: { setting = $0 ? .rows(plan.startRows) : nil })) {
                Text("Stream experts from SSD").font(.app(.body))
            }
            if let rows {
                HStack {
                    Slider(value: Binding(get: { Double(rows) }, set: { setting = .rows(Int($0.rounded())) }),
                           in: 1...Double(plan.bank.experts), step: 1) {
                        Text("Experts per layer in RAM").font(.app(.body))
                    }
                    Text(L10n.format("%lld of %lld", rows, plan.bank.experts))
                        .font(.app(.callout).monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            ExpertStreamBars(plan: plan, rows: rows)
            HStack(alignment: .firstTextBaseline) {
                Text(plan.adviceLine).font(.app(.caption)).foregroundStyle(.secondary)
                Spacer()
                if plan.advice != .tooLarge {
                    Button { setting = plan.advice.setting } label: { Text("Use Recommended").font(.app(.body)) }
                        .disabled(setting == plan.advice.setting)
                }
            }
        } header: {
            Text("Expert streaming").font(.app(.body))
        } footer: {
            Text("Experts not in RAM are read from the SSD when a token needs them: more in RAM means fewer reads and faster replies. Off loads the whole model.")
                .font(.app(.caption)).foregroundStyle(.secondary)
        }
    }
}

/// What sits in RAM against the GPU limit, and how much of the experts stays on the SSD.
struct ExpertStreamBars: View {
    let plan: ExpertStreamPlan
    let rows: Int?

    var body: some View {
        let trunk = plan.trunkBytes
        let experts = plan.expertRamBytes(rows: rows)
        let resident = trunk + experts
        let limit = plan.memory.usableBytes
        let left = limit > resident ? limit - resident : 0
        let scale = Double(max(plan.memory.totalBytes, resident, 1))
        let fit = plan.fit(rows: rows)
        let tint = Self.tint(fit)
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Memory").font(.app(.caption).weight(.semibold))
                Spacer()
                Text(L10n.format("%@ of the %@ GPU limit · %@", ExpertStreamPlan.gb(resident), plan.memory.usableLabel, L10n.text(fit.label)))
                    .font(.app(.caption).monospacedDigit()).foregroundStyle(tint)
            }
            GeometryReader { g in
                let w = g.size.width
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 4).fill(Color.secondary.opacity(0.15))
                    HStack(spacing: 0) {
                        Rectangle().fill(Color.blue).frame(width: w * Double(trunk) / scale)
                        Rectangle().fill(Color.purple).frame(width: w * Double(experts) / scale)
                        Rectangle().fill(tint.opacity(0.35)).frame(width: w * Double(left) / scale)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                    Rectangle().fill(Color.primary).frame(width: 2)
                        .offset(x: min(w - 2, w * Double(limit) / scale))
                }
            }
            .frame(height: 18)
            HStack(spacing: 12) {
                Self.swatch(.blue, L10n.format("Model %@", ExpertStreamPlan.gb(trunk)))
                Self.swatch(.purple, L10n.format("Experts in RAM %@", ExpertStreamPlan.gb(experts)))
                Self.swatch(tint.opacity(0.35), L10n.format("Left for context %@", ExpertStreamPlan.gb(left)))
                Spacer()
                HStack(spacing: 4) {
                    Rectangle().fill(Color.primary).frame(width: 2, height: 10)
                    Text(L10n.format("GPU limit %@", plan.memory.usableLabel))
                }
            }
            .font(.app(.caption2)).foregroundStyle(.secondary)

            HStack {
                Text("SSD").font(.app(.caption).weight(.semibold))
                Spacer()
                Text(L10n.format("%@ of experts read on demand", ExpertStreamPlan.gb(plan.ssdBytes(rows: rows))))
                    .font(.app(.caption).monospacedDigit()).foregroundStyle(.secondary)
            }
            GeometryReader { g in
                HStack(spacing: 0) {
                    Rectangle().fill(Color.purple).frame(width: g.size.width * Double(rows ?? plan.bank.experts) / Double(plan.bank.experts))
                    Rectangle().fill(Color.orange.opacity(0.6))
                }
                .clipShape(RoundedRectangle(cornerRadius: 4))
            }
            .frame(height: 10)
        }
        .padding(.vertical, 4)
    }

    private static func swatch(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 4) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 10)
            Text(text)
        }
    }

    private static func tint(_ fit: MemoryFit) -> Color {
        switch fit {
        case .comfortable: .green
        case .tight: .orange
        case .exceeds: .red
        }
    }
}
