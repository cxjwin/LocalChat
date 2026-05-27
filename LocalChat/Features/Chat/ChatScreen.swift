import ExyteChat
import SwiftUI

struct ChatScreen: View {
    @StateObject private var viewModel = ChatViewModel()
    @State private var isShowingModels = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                header
                ChatView(messages: viewModel.messages, chatType: .conversation) { draft in
                    viewModel.send(draft: draft)
                }
                .showDateHeaders(false)
                .showMessageMenuOnLongPress(false)
                .setAvailableInputs([.text])
                .keyboardDismissMode(.interactive)
                .id(viewModel.chatViewID)
            }
            .background(Color(.systemBackground))
            .navigationTitle("LocalChat")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        isShowingModels = true
                    } label: {
                        Image(systemName: "internaldrive")
                    }
                    .accessibilityLabel("Manage local models")
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    if viewModel.isGenerating {
                        Button {
                            viewModel.stopGeneration()
                        } label: {
                            Image(systemName: "stop.circle")
                        }
                        .accessibilityLabel("Stop generation")
                    }

                    Button {
                        viewModel.clearConversation()
                    } label: {
                        Image(systemName: "trash")
                    }
                    .accessibilityLabel("Clear conversation")
                }
            }
            .sheet(isPresented: $isShowingModels) {
                ModelManagementView(viewModel: viewModel)
            }
        }
    }

    private var header: some View {
        VStack(spacing: 10) {
            Picker("Model", selection: $viewModel.selectedModel) {
                ForEach(GemmaModel.allCases) { model in
                    Text(model.title).tag(model)
                }
            }
            .pickerStyle(.segmented)

            HStack(spacing: 8) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 8, height: 8)
                Text(viewModel.statusText)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(.secondarySystemBackground))
    }

    private var statusColor: Color {
        if viewModel.isGenerating {
            return .orange
        }
        return viewModel.isInstalled(viewModel.selectedModel) ? .green : .red
    }
}
