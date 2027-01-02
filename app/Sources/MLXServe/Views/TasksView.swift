import SwiftUI

/// The Tasks surface: a list of scheduled/on-demand agent tasks, and the
/// selected task's run history + transcript. The unattended "claw" surface —
/// create a goal, give it autonomy and (optionally) a schedule, and let it run
/// in the background.

/// The middle column: the task list.
struct TaskListPane: View {
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var scheduler: TaskScheduler

    @State private var showNewTask = false

    var body: some View {
        taskListBody
        // The column's own title and control, in the window's toolbar.
        .toolbar {
            // Title and control in ONE leading item, so the + sits beside the
            // word rather than across the column at the trailing edge — and
            // with the platform's own capsule suppressed, or it wraps both into
            // a "Tasks +" lozenge (`PaneTitleBar`).
            if #available(macOS 26.0, *) {
                ToolbarItem(placement: .navigation) {
                    paneTitle("Tasks", help: "New task") { showNewTask = true }
                }
                .sharedBackgroundVisibility(.hidden)
            } else {
                ToolbarItem(placement: .navigation) {
                    paneTitle("Tasks", help: "New task") { showNewTask = true }
                }
            }
        }
        .sheet(isPresented: $showNewTask) {
            NewTaskSheet { newTask in
                scheduler.addTask(newTask)
                appState.selectedTaskId = newTask.id
            }
        }
        // A tapped task notification lands here (the pane is always present
        // while Tasks is up; the detail column may be showing nothing yet).
        .onChange(of: appState.pendingTaskDeepLink) { _, taskId in
            if let taskId { appState.selectedTaskId = taskId; appState.pendingTaskDeepLink = nil }
        }
        .onAppear {
            if let taskId = appState.pendingTaskDeepLink {
                appState.selectedTaskId = taskId; appState.pendingTaskDeepLink = nil
            }
        }
    }

    private var taskListBody: some View {
        List(selection: $appState.selectedTaskId) {
                if scheduler.tasks.isEmpty {
                    Text(L10n.text("No tasks yet.\nTap + to create one."))
                        .font(.app(.callout))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 24)
                        .listRowSeparator(.hidden)
                }
                ForEach(scheduler.tasks) { task in
                    TaskRow(task: task, isRunning: scheduler.activeRun?.taskId == task.id)
                        .tag(task.id)
                }
            }
            .scrollContentBackground(.hidden)
    }
}

/// The detail column: the selected task's runs and transcript.
struct TaskDetailPane: View {
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var scheduler: TaskScheduler

    var body: some View {
        if let id = appState.selectedTaskId, let task = scheduler.tasks.first(where: { $0.id == id }) {
            TaskDetailView(task: task)
        } else {
            ContentUnavailableView("Select a task",
                                   systemImage: "clock.badge.checkmark",
                                   description: Text("Pick a task to see its runs, or create a new one.")
                                                          .font(.app(.callout)))
        }
    }
}

private struct TaskRow: View {
    let task: ScheduledTask
    let isRunning: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                if isRunning {
                    ProgressView().controlSize(.small)
                }
                Text(task.title)
                    .font(.app(.body).weight(.medium))
                    .lineLimit(1)
                Spacer()
                if !task.enabled {
                    Image(systemName: "pause.circle").foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 6) {
                Image(systemName: "clock").font(.app(.caption2))
                Text(ScheduleParser.describe(task.trigger))
                    .font(.app(.caption))
                AutonomyBadge(autonomy: task.autonomy)
            }
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .padding(.vertical, 2)
    }
}

private struct AutonomyBadge: View {
    let autonomy: TaskAutonomy
    var body: some View {
        Text(L10n.text(autonomy.shortLabel))
            .font(.app(.caption2).weight(.semibold))
            .padding(.horizontal, 5).padding(.vertical, 1)
            .background(autonomy.tint.opacity(0.18), in: Capsule())
            .foregroundStyle(autonomy.tint)
    }
}

// MARK: - Detail (header + run history)

private struct TaskDetailView: View {
    @EnvironmentObject var scheduler: TaskScheduler
    @EnvironmentObject var server: ServerManager
    let task: ScheduledTask

    @State private var showEdit = false
    @State private var pendingDelete: TaskDeletion?

    private var runs: [TaskRun] { scheduler.runs(for: task.id) }
    private var isRunning: Bool { scheduler.activeRun?.taskId == task.id }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // Header
                VStack(alignment: .leading, spacing: 8) {
                    Text(task.title).font(.app(.title2).weight(.semibold))
                    Text(task.goal)
                        .font(.app(.callout))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    HStack(spacing: 10) {
                        Label(ScheduleParser.describe(task.trigger), systemImage: "clock")
                        AutonomyBadge(autonomy: task.autonomy)
                        if task.useMCP {
                            Label("MCP", systemImage: "puzzlepiece.extension")
                        }
                    }
                    .font(.app(.caption))
                    .foregroundStyle(.secondary)
                }

                // Actions
                HStack(spacing: 10) {
                    Button {
                        scheduler.runNow(task)
                    } label: {
                        Label(L10n.text(isRunning ? "Running…" : "Run now"), systemImage: "play.fill").font(.app(.body))
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(isRunning)

                    Toggle("Enabled", isOn: Binding(
                        get: { task.enabled },
                        set: { scheduler.setEnabled(task.id, $0) }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.small)

                    Spacer()

                    Button { showEdit = true } label: {
                        Label("Edit", systemImage: "pencil").font(.app(.body))
                    }
                    .help("Edit task")

                    Button(role: .destructive) {
                        pendingDelete = .task(task)
                    } label: { Image(systemName: "trash") }
                    .help("Delete task")
                }

                if server.status != .running {
                    Label("The server isn't running — the task will start it on its first run.",
                          systemImage: "info.circle")
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                }

                Divider()

                // Run history
                HStack {
                    Text(L10n.text("Runs")).font(.app(.headline))
                    Spacer()
                    if runs.contains(where: { $0.status.isTerminal && scheduler.activeRun?.id != $0.id }) {
                        Button { pendingDelete = .finishedRuns(task.id) } label: { Text(L10n.text("Delete finished runs…"))
                            .font(.app(.body)) }
                            .buttonStyle(.link)
                            .font(.app(.caption))
                            .help(L10n.text("Delete all completed, failed and cancelled runs"))
                    }
                }
                if runs.isEmpty {
                    Text(L10n.text("No runs yet. Tap Run now to try it."))
                        .font(.app(.callout)).foregroundStyle(.secondary)
                } else {
                    ForEach(runs) { run in
                        RunRow(task: task, run: run) { pendingDelete = .run(task.id, run.id) }
                    }
                }
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .id(task.id)
        .sheet(isPresented: $showEdit) {
            NewTaskSheet(existing: task) { updated in
                scheduler.updateTask(updated)
            }
        }
        .alert(item: $pendingDelete) { deletion in
            Alert(title: Text(deletion.title), message: Text(deletion.message),
                  primaryButton: .destructive(Text("Delete")) { delete(deletion) },
                  secondaryButton: .cancel())
        }
    }

    private func delete(_ deletion: TaskDeletion) {
        switch deletion {
        case .task(let task): scheduler.deleteTask(task.id)
        case .finishedRuns(let taskId): scheduler.clearFinishedRuns(taskId: taskId)
        case .run(let taskId, let runId): scheduler.deleteRun(taskId: taskId, runId: runId)
        }
    }
}

/// What a confirmation is about to delete.
private enum TaskDeletion: Identifiable {
    case task(ScheduledTask)
    case finishedRuns(UUID)
    case run(UUID, UUID)

    var id: UUID {
        switch self {
        case .task(let task): task.id
        case .finishedRuns(let taskId): taskId
        case .run(_, let runId): runId
        }
    }

    var title: String {
        switch self {
        case .task(let task): L10n.format("Delete “%@”?", task.title)
        case .finishedRuns: L10n.text("Delete finished runs?")
        case .run: L10n.text("Delete this run?")
        }
    }

    var message: String {
        switch self {
        case .task: L10n.text("This also deletes the task's runs and the files kept with them. This can't be undone.")
        case .finishedRuns: L10n.text("This also deletes the files kept with these runs. This can't be undone.")
        case .run: L10n.text("This also deletes the files kept with this run. This can't be undone.")
        }
    }
}

// MARK: - One run (expandable to its transcript)

private struct RunRow: View {
    @EnvironmentObject var scheduler: TaskScheduler
    let task: ScheduledTask
    let run: TaskRun
    let onDelete: () -> Void

    @State private var expanded = false
    @State private var transcript: [ChatMessage] = []

    /// The live, currently-executing run can't be deleted out from under the engine.
    private var isLive: Bool { scheduler.activeRun?.id == run.id }

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 8) {
                if run.status == .needsApproval, let pending = run.pendingApproval {
                    ApprovalCard(task: task, run: run, pending: pending)
                }
                ForEach(transcript) { msg in
                    MessageBubble(message: msg)
                }
                HStack {
                    Button {
                        NSWorkspace.shared.open(URL(fileURLWithPath: TaskPaths.runDir(task.id, run.id)))
                    } label: {
                        Label("Reveal artifacts in Finder", systemImage: "folder")
                    }
                    .buttonStyle(.link)
                    Spacer()
                    if !run.status.isTerminal {
                        Button(role: .destructive) {
                            scheduler.cancelRun(taskId: task.id, runId: run.id)
                        } label: { Label("Stop", systemImage: "stop.circle") }
                        .buttonStyle(.link)
                    }
                    Button(role: .destructive, action: onDelete) {
                        Label("Delete", systemImage: "trash")
                    }
                    .buttonStyle(.link)
                    .disabled(isLive)
                    .help(isLive ? "Stop the run before deleting it" : "Delete this run and its artifacts")
                }
                .font(.app(.caption))
            }
            .padding(.top, 6)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: run.status.iconName)
                    .foregroundStyle(run.status.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: run.summary ?? L10n.text(run.status.label))
                        .font(.app(.callout))
                        .lineLimit(2)
                    Text("\(run.startedAt.formatted(date: .abbreviated, time: .shortened)) · \(run.triggerReason)")
                        .font(.app(.caption2))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if run.status == .running { ProgressView().controlSize(.small) }
            }
        }
        .contextMenu {
            if !run.status.isTerminal {
                Button(role: .destructive) {
                    scheduler.cancelRun(taskId: task.id, runId: run.id)
                } label: { Label("Stop run", systemImage: "stop.circle").font(.app(.body)) }
            }
            Button(role: .destructive, action: onDelete) {
                Label("Delete run", systemImage: "trash").font(.app(.body))
            }
            .disabled(isLive)
        }
        .onChange(of: expanded) { _, now in
            if now, transcript.isEmpty {
                transcript = scheduler.transcript(taskId: task.id, runId: run.id)
            }
        }
        .onAppear { if run.status == .needsApproval { expanded = true } }
    }
}

/// Inline Approve/Deny card shown for a paused run.
private struct ApprovalCard: View {
    @EnvironmentObject var scheduler: TaskScheduler
    let task: ScheduledTask
    let run: TaskRun
    let pending: PendingApproval

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(L10n.format("Wants to run “%@”", pending.toolName), systemImage: "hand.raised.fill")
                .font(.app(.subheadline).weight(.semibold))
            Text(pending.reason).font(.app(.caption)).foregroundStyle(.secondary)
            if !pending.arguments.isEmpty {
                Text(L10n.text(pending.arguments.map { "\($0.key): \($0.value)" }.sorted().joined(separator: "\n")))
                    .font(.app(.caption).monospaced())
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
            }
            HStack {
                Button { scheduler.resume(runId: run.id, approved: false) } label: { Text("Deny")
                    .font(.app(.body)) }
                Button { scheduler.resume(runId: run.id, approved: true) } label: { Text("Approve")
                    .font(.app(.body)) }
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(10)
        .background(Color.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
    }
}

// MARK: - Presentation helpers

extension TaskAutonomy {
    var shortLabel: String {
        switch self {
        case .readOnly: "read-only"
        case .workspace: "workspace"
        case .fullAuto: "full auto"
        case .yolo: "YOLO"
        }
    }
    var tint: Color {
        switch self {
        case .readOnly: .green
        case .workspace: .blue
        case .fullAuto: .orange
        case .yolo: .red
        }
    }
    var blurb: String {
        switch self {
        case .readOnly: "Can browse, search and read. Pauses before changing anything."
        case .workspace: "Can also create and edit files inside the task's own folder."
        case .fullAuto: "Can run shell commands too. File writes still stay in the folder."
        case .yolo: "Never asks — every tool auto-approved, shell can run anything. Files go to your default agent workspace. Use with care."
        }
    }
}

extension RunStatus {
    var label: String {
        switch self {
        case .scheduled: "Scheduled"
        case .running: "Running…"
        case .completed: "Completed"
        case .failed: "Failed"
        case .needsApproval: "Waiting for approval"
        case .cancelled: "Cancelled"
        }
    }
    var iconName: String {
        switch self {
        case .scheduled: "clock"
        case .running: "play.circle"
        case .completed: "checkmark.circle.fill"
        case .failed: "xmark.octagon.fill"
        case .needsApproval: "hand.raised.circle.fill"
        case .cancelled: "minus.circle"
        }
    }
    var tint: Color {
        switch self {
        case .completed: .green
        case .failed: .red
        case .needsApproval: .orange
        case .running: .blue
        default: .secondary
        }
    }
}
