import SwiftUI
import UniformTypeIdentifiers

struct ModelManagementView: View {
    @ObservedObject var viewModel: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    @State private var importingModel: GemmaModel?
    @State private var isFileImporterPresented = false

    var body: some View {
        NavigationStack {
            List {
                Section("Models") {
                    ForEach(GemmaModel.allCases) { model in
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 12) {
                                Image(systemName: viewModel.isInstalled(model) ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(viewModel.isInstalled(model) ? .green : .secondary)

                                VStack(alignment: .leading, spacing: 3) {
                                    Text(model.title)
                                        .font(.headline)
                                    Text(model.fileName)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .textSelection(.enabled)
                                }

                                Spacer()
                            }

                            HStack {
                                Text(viewModel.sizeDescription(for: model))
                                    .font(.footnote)
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Button {
                                    importingModel = model
                                    isFileImporterPresented = true
                                } label: {
                                    Label("Import", systemImage: "folder.badge.plus")
                                }
                                .buttonStyle(.bordered)
                            }
                        }
                        .padding(.vertical, 6)
                    }
                }

                Section("Location") {
                    Text(viewModel.modelsDirectoryDescription())
                        .font(.footnote)
                        .textSelection(.enabled)
                }

                if let error = viewModel.modelImportError {
                    Section("Last Error") {
                        Text(error)
                            .foregroundStyle(.red)
                    }
                }

                if let status = viewModel.modelImportStatus {
                    Section("Import Status") {
                        Text(status)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("Local Models")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
            .onAppear {
                viewModel.refreshInstalledModels()
            }
            .fileImporter(
                isPresented: $isFileImporterPresented,
                allowedContentTypes: [.data, .item],
                allowsMultipleSelection: false
            ) { result in
                guard let model = importingModel else {
                    viewModel.modelImportError = "Import target was lost before the file picker returned."
                    viewModel.modelImportStatus = nil
                    print("[ModelImport] Missing target model when file picker returned.")
                    return
                }
                importingModel = nil

                switch result {
                case .success(let urls):
                    guard let url = urls.first else {
                        viewModel.modelImportError = "No file was selected."
                        viewModel.modelImportStatus = nil
                        print("[ModelImport] File picker returned success with no URLs.")
                        return
                    }
                    print("[ModelImport] Selected \(url.path) for \(model.title)")
                    viewModel.importModel(from: url, as: model)
                case .failure(let error):
                    viewModel.modelImportError = error.localizedDescription
                    viewModel.modelImportStatus = nil
                    print("[ModelImport] Picker failed: \(error.localizedDescription)")
                }
            }
        }
    }
}
