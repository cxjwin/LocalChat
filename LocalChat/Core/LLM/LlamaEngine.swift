import Foundation

enum LlamaChatRole: String, Sendable {
    case system
    case user
    case assistant
}

struct LlamaChatTurn: Sendable {
    let role: LlamaChatRole
    let content: String
}

struct LlamaGenerationRequest: Sendable {
    let messages: [LlamaChatTurn]
    let modelURL: URL
    let contextLength: Int
    let maxTokens: Int
    let temperature: Double
    let topP: Double
}

protocol LlamaEngine: Sendable {
    func generate(request: LlamaGenerationRequest) -> AsyncThrowingStream<String, Error>
    func cancel()
}
