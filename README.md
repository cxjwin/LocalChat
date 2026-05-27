# LocalChat

SwiftUI iOS chat shell for running Gemma 4 E2B/E4B GGUF models through a llama.cpp-backed runtime.

## Current Stack

- UI: Exyte Chat (`ExyteChat`) via Swift Package Manager
- App: SwiftUI, iOS 17+
- Model format: GGUF
- Runtime: `llama.cpp` via `Vendor/llama.xcframework`
- Runtime interface: `LlamaEngine` / `LlamaCppEngine`

`PreviewLlamaEngine` remains available for previews/tests, but the app default is now the llama.cpp-backed `LlamaCppEngine`.

## Model Files

Models are not bundled into the app. Import the matching `.gguf` from Files using the model button in the chat toolbar, or place models under the app container's Application Support directory:

```text
Application Support/Models/Gemma-4-E2B-it-Q4_K_M.gguf
Application Support/Models/Gemma-4-E4B-it-Q4_K_M.gguf
```

Recommended first target:

```text
Gemma 4 E2B IT Q4_K_M
context: 4096
temperature: 0.7
top_p: 0.95
```

## Build

Generate the Xcode project:

```bash
xcodegen generate
```

Build for simulator:

```bash
xcodebuild -project LocalChat.xcodeproj -scheme LocalChat -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
```

Build for a generic iOS device:

```bash
xcodebuild -project LocalChat.xcodeproj -scheme LocalChat -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

## Notes

- The vendored `llama.xcframework` contains only iOS device and iOS Simulator slices.
- On device, llama.cpp is configured with Metal GPU layers enabled.
- On simulator, GPU layers are disabled to avoid Metal backend issues.
