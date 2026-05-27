import ExyteChat
import Foundation

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var messages: [Message] = []
    @Published var selectedModel: GemmaModel = .e2bQ4
    @Published var statusText = "Ready"
    @Published var isGenerating = false
    @Published var installedModels: Set<GemmaModel> = []
    @Published var modelFileSizes: [GemmaModel: Int64] = [:]
    @Published var modelImportError: String?
    @Published var modelImportStatus: String?
    @Published private(set) var chatViewID = UUID()

    private let user = User(id: "user", name: "You", avatarURL: nil, isCurrentUser: true)
    private let assistant = User(id: "assistant", name: "Gemma", avatarURL: nil, isCurrentUser: false)
    private let modelManager: ModelManager
    private let engine: any LlamaEngine
    private let streamUpdateInterval: TimeInterval = 0.08
    private let recentMemoryTurnLimit = 10
    private let summaryMaxTokens = 512
    private let systemPrompt = "You are LocalChat, a helpful local assistant running entirely on this iPhone. Answer in the user's language. Use the conversation history and summary when relevant. Never output or explain internal chat control tokens such as <|turn>, <turn|>, <start_of_turn>, <end_of_turn>, <bos>, or <eos>."
    private var generationID = UUID()
    private var conversationSummary: String?
    private var conversationTurns: [LlamaChatTurn] = []

    init(
        modelManager: ModelManager = ModelManager(),
        engine: any LlamaEngine = LlamaCppEngine()
    ) {
        self.modelManager = modelManager
        self.engine = engine
        self.messages = [makeWelcomeMessage()]
        refreshInstalledModels()
    }

    func send(draft: DraftMessage) {
        let prompt = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isGenerating else {
            return
        }

        isGenerating = true
        generationID = UUID()
        let currentGenerationID = generationID
        statusText = "Generating with \(selectedModel.title)"

        Task {
            let assistantID = UUID().uuidString
            self.messages.append(Message(id: UUID().uuidString, user: self.user, status: .sent, text: prompt))
            self.messages.append(Message(id: assistantID, user: self.assistant, status: .sending, text: ""))
            await generate(prompt: prompt, assistantMessageID: assistantID, generationID: currentGenerationID)
        }
    }

    func stopGeneration() {
        generationID = UUID()
        engine.cancel()
        updateAssistantStatus(.sent)
        isGenerating = false
        statusText = "Stopped"
    }

    func clearConversation() {
        generationID = UUID()
        engine.cancel()
        messages = [makeWelcomeMessage()]
        conversationSummary = nil
        conversationTurns = []
        chatViewID = UUID()
        isGenerating = false
        statusText = "Ready"
    }

    func refreshInstalledModels() {
        var installed = Set<GemmaModel>()
        var sizes: [GemmaModel: Int64] = [:]

        for model in GemmaModel.allCases where modelManager.isInstalled(model) {
            installed.insert(model)
            sizes[model] = modelManager.fileSize(for: model)
        }

        installedModels = installed
        modelFileSizes = sizes
    }

    func importModel(from sourceURL: URL, as model: GemmaModel) {
        modelImportError = nil
        modelImportStatus = "Importing \(sourceURL.lastPathComponent)..."
        statusText = "Importing \(model.title)"
        print("[ModelImport] Starting import: \(sourceURL.path)")

        Task {
            do {
                let manager = modelManager
                try await Task.detached(priority: .userInitiated) {
                    try manager.importModel(from: sourceURL, as: model)
                }.value

                print("[ModelImport] Finished import for \(model.title)")
                modelImportError = nil
                modelImportStatus = "Imported \(model.title)"
                refreshInstalledModels()
                statusText = "Imported \(model.title)"
            } catch {
                print("[ModelImport] Import failed: \(error.localizedDescription)")
                modelImportError = error.localizedDescription
                modelImportStatus = nil
                statusText = "Import failed"
            }
        }
    }

    func isInstalled(_ model: GemmaModel) -> Bool {
        installedModels.contains(model)
    }

    func sizeDescription(for model: GemmaModel) -> String {
        guard let size = modelFileSizes[model] else {
            return "Not installed"
        }
        return ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
    }

    func modelsDirectoryDescription() -> String {
        (try? modelManager.modelsDirectory.path) ?? "Application Support/Models"
    }

    private func generate(prompt: String, assistantMessageID: String, generationID: UUID) async {
        do {
            let modelURL = try modelManager.localURL(for: selectedModel)
            if !modelManager.isInstalled(selectedModel) {
                guard self.generationID == generationID else {
                    return
                }
                replaceAssistantText(
                    id: assistantMessageID,
                    text: "Missing model file at:\n\(modelURL.path)\n\nOpen the model manager and import the matching GGUF file from Files."
                )
                updateAssistantStatus(.sent)
                isGenerating = false
                statusText = "Model file missing"
                return
            }

            try await compressHistoryIfNeeded(currentPrompt: prompt, modelURL: modelURL, generationID: generationID)
            statusText = "Generating with \(selectedModel.title)"

            let request = LlamaGenerationRequest(
                messages: generationMessages(currentPrompt: prompt),
                modelURL: modelURL,
                contextLength: selectedModel.suggestedContextLength,
                maxTokens: selectedModel.suggestedMaxTokens,
                temperature: 0.7,
                topP: 0.95
            )

            var output = ""
            var lastPublishedOutput = ""
            var lastUpdate = Date.distantPast
            for try await token in engine.generate(request: request) {
                guard self.generationID == generationID else {
                    return
                }
                output += token

                let shouldPublish = Date().timeIntervalSince(lastUpdate) >= streamUpdateInterval
                guard shouldPublish else {
                    continue
                }

                lastPublishedOutput = sanitizedGeneratedText(output)
                lastUpdate = Date()
                replaceAssistantText(id: assistantMessageID, text: lastPublishedOutput)
            }

            guard self.generationID == generationID else {
                return
            }
            let finalOutput = sanitizedGeneratedText(output)
            if finalOutput != lastPublishedOutput {
                replaceAssistantText(id: assistantMessageID, text: finalOutput)
            }
            rememberExchange(userPrompt: prompt, assistantResponse: finalOutput)
            updateAssistantStatus(.sent)
            statusText = "Ready"
        } catch {
            guard self.generationID == generationID else {
                return
            }
            replaceAssistantText(id: assistantMessageID, text: error.localizedDescription)
            updateAssistantStatus(.error(DraftMessage(id: nil, text: prompt, medias: [], giphyMedia: nil, recording: nil, replyMessage: nil, createdAt: Date())))
            statusText = "Generation failed"
        }

        isGenerating = false
    }

    private func replaceAssistantText(id: String, text: String) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else {
            return
        }
        messages[index] = Message(
            id: messages[index].id,
            user: messages[index].user,
            status: messages[index].status,
            createdAt: messages[index].createdAt,
            text: text
        )
    }

    private func updateAssistantStatus(_ status: Message.Status) {
        guard let index = messages.lastIndex(where: { !$0.user.isCurrentUser }) else {
            return
        }
        messages[index].status = status
    }

    private func sanitizedGeneratedText(_ text: String) -> String {
        var cleaned = text
        let controlTokenPatterns = [
            #"<\|turn>"#,
            #"<turn\|>"#,
            #"</?turn>"#,
            #"<(?:start_of_turn|end_of_turn|bos|eos|pad|unk)>"#,
            #"(?m)^\s*>\s*"#
        ]

        for pattern in controlTokenPatterns {
            cleaned = cleaned.replacingOccurrences(of: pattern, with: "", options: .regularExpression)
        }

        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func generationMessages(currentPrompt: String) -> [LlamaChatTurn] {
        var turns: [LlamaChatTurn] = [
            LlamaChatTurn(role: .system, content: systemPrompt)
        ]

        if let conversationSummary, !conversationSummary.isEmpty {
            turns.append(
                LlamaChatTurn(
                    role: .system,
                    content: "Conversation summary so far:\n\(conversationSummary)"
                )
            )
        }

        turns.append(contentsOf: conversationTurns)
        turns.append(LlamaChatTurn(role: .user, content: currentPrompt))
        return turns
    }

    private func compressHistoryIfNeeded(
        currentPrompt: String,
        modelURL: URL,
        generationID: UUID
    ) async throws {
        let budget = compressionBudget
        let totalTokens = estimatedTokens(for: generationMessages(currentPrompt: currentPrompt))
        let olderTurnCount = max(0, conversationTurns.count - recentMemoryTurnLimit)
        guard totalTokens > budget else {
            return
        }
        guard olderTurnCount > 0 else {
            trimRecentHistoryIfNeeded(currentPrompt: currentPrompt)
            return
        }

        guard self.generationID == generationID else {
            throw CancellationError()
        }

        statusText = "Compressing context..."
        let olderTurns = Array(conversationTurns.prefix(olderTurnCount))
        let summaryPrompt = makeSummaryPrompt(olderTurns: olderTurns)
        let request = LlamaGenerationRequest(
            messages: [
                LlamaChatTurn(role: .system, content: "You compress chat history for a local assistant. Preserve names, user preferences, decisions, constraints, open tasks, and facts. Be concise. Do not invent details."),
                LlamaChatTurn(role: .user, content: summaryPrompt)
            ],
            modelURL: modelURL,
            contextLength: selectedModel.suggestedContextLength,
            maxTokens: summaryMaxTokens,
            temperature: 0.2,
            topP: 0.9
        )

        let summary = try await collectResponse(for: request, generationID: generationID)
        guard self.generationID == generationID else {
            throw CancellationError()
        }

        if !summary.isEmpty {
            conversationSummary = summary
            conversationTurns = Array(conversationTurns.suffix(recentMemoryTurnLimit))
        }

        trimRecentHistoryIfNeeded(currentPrompt: currentPrompt)
    }

    private func makeSummaryPrompt(olderTurns: [LlamaChatTurn]) -> String {
        var sections: [String] = []
        if let conversationSummary, !conversationSummary.isEmpty {
            sections.append("Existing summary:\n\(conversationSummary)")
        }

        let transcript = olderTurns
            .map { turn in
                "\(turn.role.rawValue): \(turn.content)"
            }
            .joined(separator: "\n\n")
        sections.append("New transcript to merge:\n\(transcript)")
        sections.append("Return an updated summary in the same language style as the conversation when possible.")
        return sections.joined(separator: "\n\n")
    }

    private func collectResponse(
        for request: LlamaGenerationRequest,
        generationID: UUID
    ) async throws -> String {
        var output = ""
        for try await token in engine.generate(request: request) {
            guard self.generationID == generationID else {
                throw CancellationError()
            }
            output += token
        }
        return sanitizedGeneratedText(output)
    }

    private func rememberExchange(userPrompt: String, assistantResponse: String) {
        guard !assistantResponse.isEmpty else {
            return
        }

        conversationTurns.append(LlamaChatTurn(role: .user, content: userPrompt))
        conversationTurns.append(LlamaChatTurn(role: .assistant, content: assistantResponse))
    }

    private func trimRecentHistoryIfNeeded(currentPrompt: String) {
        while estimatedTokens(for: generationMessages(currentPrompt: currentPrompt)) > compressionBudget,
              conversationTurns.count > 2 {
            conversationTurns.removeFirst(2)
        }
    }

    private var compressionBudget: Int {
        max(512, selectedModel.suggestedContextLength - selectedModel.suggestedMaxTokens - summaryMaxTokens)
    }

    private func estimatedTokens(for turns: [LlamaChatTurn]) -> Int {
        turns.reduce(0) { total, turn in
            total + max(1, (turn.role.rawValue.count + turn.content.count) / 3) + 8
        }
    }

    private func makeWelcomeMessage() -> Message {
        Message(
            id: UUID().uuidString,
            user: assistant,
            status: .read,
            text: "Gemma 4 local chat shell is ready. Pick E2B for speed or E4B for quality, then send a prompt."
        )
    }
}
