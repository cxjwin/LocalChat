import Foundation

struct ModelManager {
    private let fileManager: FileManager

    init(fileManager: FileManager = .default) {
        self.fileManager = fileManager
    }

    var modelsDirectory: URL {
        get throws {
            let baseURL = try fileManager.url(
                for: .applicationSupportDirectory,
                in: .userDomainMask,
                appropriateFor: nil,
                create: true
            )
            let modelsURL = baseURL.appendingPathComponent("Models", isDirectory: true)
            if !fileManager.fileExists(atPath: modelsURL.path) {
                try fileManager.createDirectory(at: modelsURL, withIntermediateDirectories: true)
            }
            return modelsURL
        }
    }

    func localURL(for model: GemmaModel) throws -> URL {
        try modelsDirectory.appendingPathComponent(model.fileName)
    }

    func isInstalled(_ model: GemmaModel) -> Bool {
        guard let url = try? localURL(for: model) else {
            return false
        }
        return fileManager.fileExists(atPath: url.path)
    }

    func fileSize(for model: GemmaModel) -> Int64? {
        guard let url = try? localURL(for: model),
              let attributes = try? fileManager.attributesOfItem(atPath: url.path),
              let size = attributes[.size] as? NSNumber else {
            return nil
        }
        return size.int64Value
    }

    func importModel(from sourceURL: URL, as model: GemmaModel) throws {
        print("[ModelImport] Request security-scoped access: \(sourceURL.path)")
        let hasAccess = sourceURL.startAccessingSecurityScopedResource()
        defer {
            if hasAccess {
                sourceURL.stopAccessingSecurityScopedResource()
            }
        }

        guard sourceURL.pathExtension.lowercased() == "gguf" else {
            throw ModelManagerError.unsupportedFileType
        }

        let destinationURL = try localURL(for: model)
        print("[ModelImport] Copy to: \(destinationURL.path)")
        if fileManager.fileExists(atPath: destinationURL.path) {
            print("[ModelImport] Removing existing model at destination.")
            try fileManager.removeItem(at: destinationURL)
        }
        try fileManager.copyItem(at: sourceURL, to: destinationURL)
        print("[ModelImport] Copy complete.")
    }
}

enum ModelManagerError: LocalizedError {
    case unsupportedFileType

    var errorDescription: String? {
        switch self {
        case .unsupportedFileType:
            return "Please choose a .gguf model file."
        }
    }
}
