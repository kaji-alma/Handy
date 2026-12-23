import Dispatch
import Foundation
import FoundationModels

// MARK: - Swift implementation for Apple LLM integration
// This file is compiled via Cargo build script for Apple Silicon targets

private typealias ResponsePointer = UnsafeMutablePointer<AppleLLMResponse>

private func duplicateCString(_ text: String) -> UnsafeMutablePointer<CChar>? {
    return text.withCString { basePointer in
        guard let duplicated = strdup(basePointer) else {
            return nil
        }
        return duplicated
    }
}

// A session prepared ahead of time for the next dictation. Creating a
// session and loading the model on every call adds seconds of latency, so
// after each response we build and prewarm the next session in the
// background; the following dictation then starts from a warm cache.
// The session is only reused when the instructions match exactly, and it
// is discarded after one use so transcripts never accumulate.
private final class PreparedSessionBox: @unchecked Sendable {
    private let lock = NSLock()
    private var prompt: String?
    private var session: AnyObject?

    func take(prompt: String) -> AnyObject? {
        lock.lock()
        defer { lock.unlock() }
        guard self.prompt == prompt else { return nil }
        let taken = session
        session = nil
        self.prompt = nil
        return taken
    }

    func store(prompt: String, session: AnyObject) {
        lock.lock()
        defer { lock.unlock() }
        self.prompt = prompt
        self.session = session
    }
}

private let preparedSessionBox = PreparedSessionBox()

private func truncatedText(_ text: String, limit: Int) -> String {
    guard limit > 0 else { return text }
    let words = text.split(
        maxSplits: .max,
        omittingEmptySubsequences: true,
        whereSeparator: { $0.isWhitespace || $0.isNewline }
    )
    if words.count <= limit {
        return text
    }
    return words.prefix(limit).joined(separator: " ")
}

@_cdecl("is_apple_intelligence_available")
public func isAppleIntelligenceAvailable() -> Int32 {
    guard #available(macOS 26.0, *) else {
        return 0
    }

    let model = SystemLanguageModel.default
    switch model.availability {
    case .available:
        return 1
    case .unavailable:
        return 0
    }
}

@_cdecl("process_text_with_system_prompt_apple")
public func processTextWithSystemPrompt(
    _ systemPrompt: UnsafePointer<CChar>,
    _ userContent: UnsafePointer<CChar>,
    maxTokens: Int32
) -> UnsafeMutablePointer<AppleLLMResponse> {
    let swiftSystemPrompt = String(cString: systemPrompt)
    let swiftUserContent = String(cString: userContent)
    let responsePtr = ResponsePointer.allocate(capacity: 1)
    responsePtr.initialize(to: AppleLLMResponse(response: nil, success: 0, error_message: nil))

    guard #available(macOS 26.0, *) else {
        responsePtr.pointee.error_message = duplicateCString(
            "Apple Intelligence requires macOS 26 or newer."
        )
        return responsePtr
    }

    let model = SystemLanguageModel.default
    guard model.availability == .available else {
        responsePtr.pointee.error_message = duplicateCString(
            "Apple Intelligence is not currently available on this device."
        )
        return responsePtr
    }

    let tokenLimit = max(0, Int(maxTokens))
    let semaphore = DispatchSemaphore(value: 0)

    // Thread-safe container to pass results from async task back to calling thread
    final class ResultBox: @unchecked Sendable {
        var response: String?
        var error: String?
    }
    let box = ResultBox()

    Task.detached(priority: .userInitiated) {
        defer { semaphore.signal() }
        do {
            let session: LanguageModelSession
            if let prepared = preparedSessionBox.take(prompt: swiftSystemPrompt)
                as? LanguageModelSession
            {
                session = prepared
            } else {
                session = LanguageModelSession(
                    model: model,
                    instructions: swiftSystemPrompt
                )
            }
            // Plain-text response only. Structured output via @Generable needs
            // the FoundationModelsMacros plugin, which ships with full Xcode
            // but not with the Command Line Tools; avoiding the macro lets
            // this bridge build in a CLT-only environment.
            // Greedy decoding at temperature 0: correction should be
            // deterministic, and it is also the fastest sampling mode.
            let options = GenerationOptions(
                sampling: .greedy,
                temperature: 0,
                maximumResponseTokens: min(1024, max(64, swiftUserContent.count * 2))
            )
            let generation = try await session.respond(
                to: swiftUserContent,
                options: options
            )
            // Prepare the next session now so the following dictation does
            // not pay model-load and prompt-cache time again.
            let nextSession = LanguageModelSession(
                model: model,
                instructions: swiftSystemPrompt
            )
            nextSession.prewarm()
            preparedSessionBox.store(prompt: swiftSystemPrompt, session: nextSession)
            var output = generation.content

            if tokenLimit > 0 {
                output = truncatedText(output, limit: tokenLimit)
            }
            box.response = output
        } catch {
            box.error = error.localizedDescription
        }
    }

    semaphore.wait()

    // Write to responsePtr on the calling thread after task completes
    if let response = box.response {
        responsePtr.pointee.response = duplicateCString(response)
        responsePtr.pointee.success = 1
    } else {
        responsePtr.pointee.error_message = duplicateCString(box.error ?? "Unknown error")
    }

    return responsePtr
}

@_cdecl("free_apple_llm_response")
public func freeAppleLLMResponse(_ response: UnsafeMutablePointer<AppleLLMResponse>?) {
    guard let response = response else { return }

    if let responseStr = response.pointee.response {
        free(UnsafeMutablePointer(mutating: responseStr))
    }

    if let errorStr = response.pointee.error_message {
        free(UnsafeMutablePointer(mutating: errorStr))
    }

    response.deallocate()
}