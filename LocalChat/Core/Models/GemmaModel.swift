import Foundation

enum GemmaModel: String, CaseIterable, Identifiable {
    case e2bQ4 = "gemma-4-e2b-it-q4"
    case e4bQ4 = "gemma-4-e4b-it-q4"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .e2bQ4:
            return "E2B Fast"
        case .e4bQ4:
            return "E4B Quality"
        }
    }

    var fileName: String {
        switch self {
        case .e2bQ4:
            return "Gemma-4-E2B-it-Q4_K_M.gguf"
        case .e4bQ4:
            return "Gemma-4-E4B-it-Q4_K_M.gguf"
        }
    }

    var suggestedContextLength: Int {
        switch self {
        case .e2bQ4:
            return 4096
        case .e4bQ4:
            return 4096
        }
    }

    var suggestedMaxTokens: Int {
        switch self {
        case .e2bQ4:
            return 768
        case .e4bQ4:
            return 768
        }
    }

    var importHint: String {
        switch self {
        case .e2bQ4:
            return "Choose the Gemma 4 E2B IT Q4_K_M GGUF file."
        case .e4bQ4:
            return "Choose the Gemma 4 E4B IT Q4_K_M GGUF file."
        }
    }
}
