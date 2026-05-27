import Foundation

final class PreviewLlamaEngine: LlamaEngine, @unchecked Sendable {
    private let lock = NSLock()
    private var isCancelled = false

    func generate(request: LlamaGenerationRequest) -> AsyncThrowingStream<String, Error> {
        setCancelled(false)
        let lastUserMessage = request.messages.last(where: { $0.role == .user })?.content ?? "No prompt"
        let response = """
        Local runtime is wired and ready.

        Last prompt:
        \(lastUserMessage)

        Model path:
        \(request.modelURL.lastPathComponent)

        llama.cpp is linked in production builds. This preview engine is only for tests and design-time fallbacks.
        """

        return AsyncThrowingStream { continuation in
            Task {
                for token in response.split(separator: " ", omittingEmptySubsequences: false) {
                    if self.cancelled {
                        continuation.finish()
                        return
                    }
                    continuation.yield(String(token) + " ")
                    try? await Task.sleep(nanoseconds: 45_000_000)
                }
                continuation.finish()
            }
        }
    }

    func cancel() {
        setCancelled(true)
    }

    private var cancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isCancelled
    }

    private func setCancelled(_ value: Bool) {
        lock.lock()
        defer { lock.unlock() }
        isCancelled = value
    }
}
