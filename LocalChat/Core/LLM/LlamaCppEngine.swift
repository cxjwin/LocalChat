import Foundation
import llama

enum LlamaCppError: LocalizedError {
    case couldNotLoadModel(String)
    case couldNotCreateContext
    case promptTooLong
    case decodeFailed

    var errorDescription: String? {
        switch self {
        case .couldNotLoadModel(let path):
            return "Could not load GGUF model at \(path)."
        case .couldNotCreateContext:
            return "Could not create llama.cpp context."
        case .promptTooLong:
            return "Prompt is too long for the selected context length."
        case .decodeFailed:
            return "llama.cpp failed while decoding tokens."
        }
    }
}

final class LlamaCppEngine: LlamaEngine, @unchecked Sendable {
    private let state = LlamaCppEngineState()

    func generate(request: LlamaGenerationRequest) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    try await self.state.generate(request: request, continuation: continuation)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { @Sendable _ in
                task.cancel()
                self.cancel()
            }
        }
    }

    func cancel() {
        Task {
            await state.cancel()
        }
    }
}

private actor LlamaCppEngineState {
    private var context: LlamaRuntimeContext?
    private var loadedPath: String?
    private var loadedContextLength: Int = 0
    private var isCancelled = false

    func cancel() {
        isCancelled = true
    }

    func generate(
        request: LlamaGenerationRequest,
        continuation: AsyncThrowingStream<String, Error>.Continuation
    ) async throws {
        isCancelled = false

        let runtime = try await context(for: request)
        try await runtime.prepare(messages: request.messages, maxTokens: request.maxTokens)

        var outputFilter = StopSequenceFilter(stopSequences: stopSequences)
        while !isCancelled, !Task.isCancelled {
            let token = try await runtime.nextToken()
            if await runtime.isComplete {
                if !token.isEmpty, let chunk = outputFilter.append(token), !chunk.isEmpty {
                    continuation.yield(chunk)
                }
                if let chunk = outputFilter.finish(), !chunk.isEmpty {
                    continuation.yield(chunk)
                }
                break
            }
            if !token.isEmpty, let chunk = outputFilter.append(token), !chunk.isEmpty {
                continuation.yield(chunk)
            }
            if outputFilter.didHitStopSequence {
                await runtime.markComplete()
                break
            }
        }
    }

    private func context(for request: LlamaGenerationRequest) async throws -> LlamaRuntimeContext {
        let path = request.modelURL.path
        if let context, loadedPath == path, loadedContextLength == request.contextLength {
            return context
        }

        let next = try LlamaRuntimeContext.create(
            path: path,
            contextLength: request.contextLength,
            temperature: request.temperature,
            topP: request.topP
        )
        context = next
        loadedPath = path
        loadedContextLength = request.contextLength
        return next
    }

    private var stopSequences: [String] {
        [
            "<|turn>",
            "<turn|>",
            "<end_of_turn>",
            "<start_of_turn>",
            "<eos>",
            "<bos>"
        ]
    }
}

private struct StopSequenceFilter {
    private let stopSequences: [String]
    private var buffer = ""
    private(set) var didHitStopSequence = false

    init(stopSequences: [String]) {
        self.stopSequences = stopSequences
    }

    mutating func append(_ text: String) -> String? {
        guard !didHitStopSequence else {
            return nil
        }

        buffer += text
        if let stopRange = firstStopRange(in: buffer) {
            let output = String(buffer[..<stopRange.lowerBound])
            buffer.removeAll()
            didHitStopSequence = true
            return output
        }

        let safeEnd = safeOutputEndIndex(in: buffer)
        guard safeEnd > buffer.startIndex else {
            return ""
        }

        let output = String(buffer[..<safeEnd])
        buffer.removeSubrange(..<safeEnd)
        return output
    }

    mutating func finish() -> String? {
        guard !didHitStopSequence, !buffer.isEmpty else {
            return nil
        }

        let output = buffer
        buffer.removeAll()
        return output
    }

    private func firstStopRange(in text: String) -> Range<String.Index>? {
        stopSequences
            .compactMap { text.range(of: $0) }
            .min { $0.lowerBound < $1.lowerBound }
    }

    private func safeOutputEndIndex(in text: String) -> String.Index {
        var protectedSuffixLength = 0
        for stopSequence in stopSequences {
            let maximumSuffixLength = min(text.count, max(0, stopSequence.count - 1))
            guard maximumSuffixLength > 0 else {
                continue
            }

            for suffixLength in 1...maximumSuffixLength {
                if stopSequence.hasPrefix(String(text.suffix(suffixLength))) {
                    protectedSuffixLength = max(protectedSuffixLength, suffixLength)
                }
            }
        }

        return text.index(text.endIndex, offsetBy: -protectedSuffixLength)
    }
}

private func llamaBatchClear(_ batch: inout llama_batch) {
    batch.n_tokens = 0
}

private func llamaBatchAdd(
    _ batch: inout llama_batch,
    _ token: llama_token,
    _ position: llama_pos,
    _ sequenceIDs: [llama_seq_id],
    _ logits: Bool
) {
    let index = Int(batch.n_tokens)
    batch.token[index] = token
    batch.pos[index] = position
    batch.n_seq_id[index] = Int32(sequenceIDs.count)
    for sequenceIndex in 0..<sequenceIDs.count {
        batch.seq_id[index]![sequenceIndex] = sequenceIDs[sequenceIndex]
    }
    batch.logits[index] = logits ? 1 : 0
    batch.n_tokens += 1
}

private actor LlamaRuntimeContext {
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private let sampling: UnsafeMutablePointer<llama_sampler>
    private var batch: llama_batch
    private var tokens: [llama_token] = []
    private var pendingUTF8: [CChar] = []
    private var currentPosition: Int32 = 0
    private var maxPosition: Int32

    private(set) var isComplete = false

    init(
        model: OpaquePointer,
        context: OpaquePointer,
        sampling: UnsafeMutablePointer<llama_sampler>,
        contextLength: Int
    ) {
        self.model = model
        self.context = context
        self.vocab = llama_model_get_vocab(model)
        self.sampling = sampling
        self.batch = llama_batch_init(Int32(contextLength), 0, 1)
        self.maxPosition = Int32(contextLength)
    }

    deinit {
        llama_sampler_free(sampling)
        llama_batch_free(batch)
        llama_model_free(model)
        llama_free(context)
        llama_backend_free()
    }

    static func create(
        path: String,
        contextLength: Int,
        temperature: Double,
        topP: Double
    ) throws -> LlamaRuntimeContext {
        llama_backend_init()

        var modelParams = llama_model_default_params()
#if targetEnvironment(simulator)
        modelParams.n_gpu_layers = 0
#else
        modelParams.n_gpu_layers = 99
#endif

        guard let model = llama_model_load_from_file(path, modelParams) else {
            throw LlamaCppError.couldNotLoadModel(path)
        }

        let threadCount = max(1, min(8, ProcessInfo.processInfo.processorCount - 2))
        var contextParams = llama_context_default_params()
        contextParams.n_ctx = UInt32(contextLength)
        contextParams.n_threads = Int32(threadCount)
        contextParams.n_threads_batch = Int32(threadCount)

        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw LlamaCppError.couldNotCreateContext
        }

        let samplerParams = llama_sampler_chain_default_params()
        guard let sampling = llama_sampler_chain_init(samplerParams) else {
            llama_free(context)
            llama_model_free(model)
            throw LlamaCppError.couldNotCreateContext
        }
        llama_sampler_chain_add(sampling, llama_sampler_init_top_p(Float(topP), 1))
        llama_sampler_chain_add(sampling, llama_sampler_init_temp(Float(temperature)))
        llama_sampler_chain_add(sampling, llama_sampler_init_dist(UInt32.random(in: 1...UInt32.max)))

        return LlamaRuntimeContext(
            model: model,
            context: context,
            sampling: sampling,
            contextLength: contextLength
        )
    }

    func prepare(messages: [LlamaChatTurn], maxTokens: Int) throws {
        isComplete = false
        pendingUTF8 = []

        let chatPrompt = formatChatPrompt(messages: messages)
        tokens = tokenize(text: chatPrompt, addBOS: false, parseSpecial: true)
        guard !tokens.isEmpty else {
            throw LlamaCppError.decodeFailed
        }

        let contextLength = Int(llama_n_ctx(context))
        let availableTokens = contextLength - tokens.count
        guard availableTokens > 0 else {
            throw LlamaCppError.promptTooLong
        }

        maxPosition = Int32(tokens.count + min(maxTokens, availableTokens))
        llama_memory_clear(llama_get_memory(context), true)
        llamaBatchClear(&batch)

        for index in tokens.indices {
            llamaBatchAdd(&batch, tokens[index], Int32(index), [0], false)
        }
        batch.logits[Int(batch.n_tokens) - 1] = 1

        guard llama_decode(context, batch) == 0 else {
            throw LlamaCppError.decodeFailed
        }

        currentPosition = batch.n_tokens
    }

    func nextToken() throws -> String {
        let nextToken = llama_sampler_sample(sampling, context, batch.n_tokens - 1)

        if llama_vocab_is_eog(vocab, nextToken) || currentPosition >= maxPosition {
            isComplete = true
            let remaining = String(cString: pendingUTF8 + [0])
            pendingUTF8.removeAll()
            return remaining
        }

        let piece = tokenToPiece(token: nextToken)
        pendingUTF8.append(contentsOf: piece)

        let output: String
        if let valid = String(validatingUTF8: pendingUTF8 + [0]) {
            pendingUTF8.removeAll()
            output = valid
        } else {
            output = ""
        }

        llamaBatchClear(&batch)
        llamaBatchAdd(&batch, nextToken, currentPosition, [0], true)
        currentPosition += 1

        guard llama_decode(context, batch) == 0 else {
            throw LlamaCppError.decodeFailed
        }

        return output
    }

    func markComplete() {
        isComplete = true
        pendingUTF8.removeAll()
    }

    private func formatChatPrompt(messages: [LlamaChatTurn]) -> String {
        guard let template = llama_model_chat_template(model, nil) else {
            return fallbackChatPrompt(messages: messages)
        }

        var allocatedStrings: [UnsafeMutablePointer<CChar>] = []
        defer {
            allocatedStrings.forEach { free($0) }
        }

        var chatMessages: [llama_chat_message] = []
        for message in messages {
            guard let role = strdup(message.role.rawValue),
                  let content = strdup(message.content) else {
                continue
            }
            allocatedStrings.append(role)
            allocatedStrings.append(content)
            chatMessages.append(llama_chat_message(role: UnsafePointer(role), content: UnsafePointer(content)))
        }

        guard !chatMessages.isEmpty else {
            return fallbackChatPrompt(messages: messages)
        }

        let messageByteCount = messages.reduce(0) { total, message in
            total + message.role.rawValue.utf8.count + message.content.utf8.count
        }
        let initialLength = max(256, messageByteCount + 256)
        var buffer = [CChar](repeating: 0, count: initialLength)
        let requiredLength = llama_chat_apply_template(
            template,
            &chatMessages,
            chatMessages.count,
            true,
            &buffer,
            Int32(buffer.count)
        )

        guard requiredLength > 0 else {
            return fallbackChatPrompt(messages: messages)
        }

        if requiredLength < buffer.count {
            return String(cString: buffer)
        }

        buffer = [CChar](repeating: 0, count: Int(requiredLength) + 1)
        let writtenLength = llama_chat_apply_template(
            template,
            &chatMessages,
            chatMessages.count,
            true,
            &buffer,
            Int32(buffer.count)
        )

        guard writtenLength > 0 else {
            return fallbackChatPrompt(messages: messages)
        }

        return String(cString: buffer)
    }

    private func fallbackChatPrompt(messages: [LlamaChatTurn]) -> String {
        var prompt = "<bos>"
        for message in messages {
            prompt += "<|turn>\(message.role.rawValue)\n\(message.content)<turn|>\n"
        }
        prompt += "<|turn>model\n"
        return prompt
    }

    private func tokenize(text: String, addBOS: Bool, parseSpecial: Bool) -> [llama_token] {
        let utf8Count = text.utf8.count
        let tokenCapacity = utf8Count + (addBOS ? 1 : 0) + 1
        let output = UnsafeMutablePointer<llama_token>.allocate(capacity: tokenCapacity)
        defer {
            output.deallocate()
        }

        let tokenCount = llama_tokenize(
            vocab,
            text,
            Int32(utf8Count),
            output,
            Int32(tokenCapacity),
            addBOS,
            parseSpecial
        )

        guard tokenCount > 0 else {
            return []
        }

        return (0..<Int(tokenCount)).map { output[$0] }
    }

    private func tokenToPiece(token: llama_token) -> [CChar] {
        let initialSize = 16
        let output = UnsafeMutablePointer<CChar>.allocate(capacity: initialSize)
        output.initialize(repeating: 0, count: initialSize)
        defer {
            output.deallocate()
        }

        let tokenCount = llama_token_to_piece(vocab, token, output, Int32(initialSize), 0, true)
        if tokenCount >= 0 {
            return Array(UnsafeBufferPointer(start: output, count: Int(tokenCount)))
        }

        let expandedSize = Int(-tokenCount)
        let expanded = UnsafeMutablePointer<CChar>.allocate(capacity: expandedSize)
        expanded.initialize(repeating: 0, count: expandedSize)
        defer {
            expanded.deallocate()
        }

        let expandedTokenCount = llama_token_to_piece(vocab, token, expanded, Int32(expandedSize), 0, true)
        return Array(UnsafeBufferPointer(start: expanded, count: Int(expandedTokenCount)))
    }
}
