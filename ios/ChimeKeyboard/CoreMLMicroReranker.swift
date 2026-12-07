import CoreML
import Darwin
import Foundation
import os

/// Pure Foundation + CoreML Stage-2 Top-K (`K <= 6`) neural candidate reranker for
/// `ChimeKeyboard.appex` (`DES-370 §1.3`).
///
/// Architectural & Jetsam invariants:
/// - **Zero SwiftUI, zero MLX/Metal**: uses `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`
///   exclusively so Metal shaders are never compiled inside the keyboard extension.
/// - **iOS 18+ `MLState` shared-prefix KV reuse**: prefills left context once into `[4, 2, 64, 64]`
///   fp16 KV state (`64 KiB` per tensor) and reuses slots `[0 ..< L]` across all `<= 6` candidates.
/// - **Hard Jetsam self-defense**: checks `os_proc_available_memory()` before loading AND before
///   every rescore; refuses to load or immediately unloads whenever headroom `< 24 MB`.
/// - **Graceful degradation**: no-ops cleanly on iOS 17 or when `ChimeIOS4L.mlmodelc` is not installed.
public final class CoreMLMicroReranker: @unchecked Sendable {
    public static let shared = CoreMLMicroReranker()

    /// Darwin notification posted by `MicroModelStore` when the micro model is installed or deleted.
    public static let modelChangedNotificationName = "group.app.tyrchen.chime.microModelChanged"

    /// Hard DES-370 §1.3 / RES-150 Wave 11 execution limits:
    /// fixed `[6, 48]` stateless ANE SNLM-dot chunks (`0.8 ms` each), scoring up to Top-12
    /// Stage-1 candidates (`~1.58 ms` total, unlocking `+4.76%` Stage-1 recall ceiling).
    public static let aneBatchSize: Int = 6
    public static let maxCandidates: Int = 12
    public static let maxSequenceLength: Int = 48
    public static let maxLeftContextTokens: Int = 16
    public static let maxScoredTokensPerCandidate: Int = maxSequenceLength - maxLeftContextTokens - 1
    public static let stage1ScoreWeight: Float = 2.5
    /// Additive ANE log-prob scale used during mid-sentence beam guidance (`RES-150 Wave 11c`).
    public static let guidedBeamScale: Float = 0.28
    public static let minimumAvailableMemoryBytes: UInt64 = 24 * 1024 * 1024
    public static let compiledModelFilename = "ChimeIOS4L.mlmodelc"
    public static let vocabFilename = "vocab.json"

    private struct AtomicState: Sendable {
        var latestGeneration: UInt64 = 0
        var cancelEpoch: UInt64 = 0
        var memoryCooldownUntil: Date = .distantPast
        var filesPresent: Bool = false
        var isModelWarm: Bool = false
        var asyncInFlightCount: Int = 0
    }

    private let customModelDirectory: URL?
    private let workerQueue = DispatchQueue(
        label: "app.tyrchen.chime.ios.micro-reranker",
        qos: .userInitiated
    )
    private let stateLock = OSAllocatedUnfairLock(initialState: AtomicState())
    private var modelChangedObserver: ChimeDarwinNotifier?

    // Exclusively owned and accessed on `workerQueue`.
    private var model: MLModel?
    private var vocab: MicroVocab?

    public init(modelDirectory: URL? = nil) {
        self.customModelDirectory = modelDirectory
        refreshFilePresenceFlag()
        if modelDirectory == nil {
            modelChangedObserver = ChimeDarwinNotifier(name: Self.modelChangedNotificationName) { [weak self] in
                self?.reloadModelStatus()
            }
        }
    }

    /// Default App Group model storage path: `group.app.tyrchen.chime/models/micro_snlm/`.
    public static func defaultModelDirectory() -> URL? {
        ChimeAppGroup.containerURL?
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("micro_snlm", isDirectory: true)
    }

    /// Returns `true` only on iOS 18+ when the compiled model + vocab exist on disk,
    /// memory pressure cooldown is not active, and `os_proc_available_memory() >= 24 MB`.
    public var isAvailable: Bool {
        guard #available(iOS 18.0, *) else {
            return false
        }
        guard Self.hasSufficientMemory() else {
            return false
        }
        let snapshot = stateLock.withLock { $0 }
        guard snapshot.filesPresent, Date() >= snapshot.memoryCooldownUntil else {
            return false
        }
        return true
    }

    /// Returns `true` when the compiled ANE model and vocabulary are already resident on
    /// `workerQueue`, guaranteeing `scoreBatchSync` executes in ~1–3 ms with zero cold load.
    public var isModelWarm: Bool {
        guard isAvailable else {
            return false
        }
        return stateLock.withLock { $0.isModelWarm }
    }

    /// Immediately cancels all in-flight rescore tasks and drops loaded model/vocab/KV references.
    public func handleMemoryWarning() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
            state.memoryCooldownUntil = Date().addingTimeInterval(30.0)
            state.isModelWarm = false
        }
        workerQueue.async { [weak self] in
            self?.unloadLockedOnWorkerQueue()
        }
    }

    /// Cancels any queued or in-flight rescore without unloading the resident ANE model handle.
    public func cancelPending() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
        }
    }

    /// Re-checks disk artifacts (e.g. after `MicroModelStore` installs or deletes the pack)
    /// and unloads any previously loaded model so the next rescore picks up the latest files.
    public func reloadModelStatus() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
            state.memoryCooldownUntil = .distantPast
            state.isModelWarm = false
        }
        refreshFilePresenceFlag()
        workerQueue.async { [weak self] in
            self?.unloadLockedOnWorkerQueue()
        }
    }

    /// Stage-2 neural reranking for Top-K (`K <= 6`) Stage-1 candidates sharing `leftContext`.
    ///
    /// - Parameters:
    ///   - leftContext: Committed text immediately preceding the current preedit cursor.
    ///   - candidates: Stage-1 candidate strings ordered by lattice score (best first).
    ///   - generation: Monotonic keystroke generation; any newer `generation` cancels this request.
    ///   - completion: Called on `@MainActor` with reordered original indices (`0..<candidates.count`)
    ///     when neural scoring changes the order, or `nil` when cancelled, degraded, or unchanged.
    public func rescore(
        leftContext: String,
        candidates: [String],
        stage1Scores: [Float] = [],
        generation: UInt64,
        completion: @escaping @MainActor ([Int]?) -> Void
    ) {
        let capturedEpoch: UInt64 = stateLock.withLock { state in
            if generation >= state.latestGeneration {
                state.latestGeneration = generation
            }
            return state.cancelEpoch
        }

        guard #available(iOS 18.0, *) else {
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        guard candidates.count >= 2 else {
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        guard isAvailable else {
            if !Self.hasSufficientMemory() {
                workerQueue.async { [weak self] in
                    self?.unloadLockedOnWorkerQueue()
                }
            }
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        stateLock.withLock { $0.asyncInFlightCount += 1 }
        workerQueue.async { [weak self] in
            guard let self else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            defer {
                self.stateLock.withLock { $0.asyncInFlightCount = max(0, $0.asyncInFlightCount - 1) }
            }
            let result = self.performRescoreOnWorkerQueue(
                leftContext: leftContext,
                candidates: candidates,
                stage1Scores: stage1Scores,
                generation: generation,
                expectedEpoch: capturedEpoch
            )
            let stillCurrent = self.isRequestCurrent(generation: generation, expectedEpoch: capturedEpoch)
            DispatchQueue.main.async {
                completion(stillCurrent ? result : nil)
            }
        }
    }

    /// Asynchronously ensures the CoreML ANE model + vocab are warm-loaded on `workerQueue`
    /// without blocking `@MainActor`, invoking `completion(true)` only when warm and current.
    public func prepareWarm(
        generation: UInt64,
        completion: @escaping @MainActor (Bool) -> Void
    ) {
        let capturedEpoch: UInt64 = stateLock.withLock { state in
            if generation >= state.latestGeneration {
                state.latestGeneration = generation
            }
            return state.cancelEpoch
        }
        guard #available(iOS 18.0, *), isAvailable else {
            DispatchQueue.main.async { completion(false) }
            return
        }
        stateLock.withLock { $0.asyncInFlightCount += 1 }
        workerQueue.async { [weak self] in
            guard let self else {
                DispatchQueue.main.async { completion(false) }
                return
            }
            defer {
                self.stateLock.withLock { $0.asyncInFlightCount = max(0, $0.asyncInFlightCount - 1) }
            }
            let ready = self.isRequestCurrent(generation: generation, expectedEpoch: capturedEpoch)
                && self.ensureModelLoadedOnWorkerQueue()
            let stillCurrent = self.isRequestCurrent(generation: generation, expectedEpoch: capturedEpoch)
            DispatchQueue.main.async {
                completion(ready && stillCurrent)
            }
        }
    }

    /// Synchronously scores an arbitrary batch of candidate strings (`<= 12` typical) on the
    /// already-warm ANE model in fixed `[6, 48]` chunks (`~0.8 ms` per chunk), returning scaled
    /// additive log-likelihood bonuses for Rust mid-sentence beam guidance (`Wave 11c`).
    ///
    /// Never performs a cold model load and immediately returns `nil` if an async worker task is
    /// already in flight so `@MainActor` never stalls waiting on `workerQueue`.
    public func scoreBatchSync(
        leftContext: String,
        candidates: [String],
        scale: Float = CoreMLMicroReranker.guidedBeamScale
    ) -> [Float]? {
        guard #available(iOS 18.0, *), !candidates.isEmpty, Self.hasSufficientMemory() else {
            return nil
        }
        let canRunWithoutWaiting = stateLock.withLock { $0.isModelWarm && $0.asyncInFlightCount == 0 }
        guard canRunWithoutWaiting else {
            return nil
        }
        return workerQueue.sync { [weak self] () -> [Float]? in
            guard let self,
                  Self.hasSufficientMemory(),
                  let loadedModel = self.model,
                  let loadedVocab = self.vocab
            else {
                if !Self.hasSufficientMemory() {
                    self?.unloadLockedOnWorkerQueue()
                }
                return nil
            }
            return self.scoreRawLogProbsOnWorkerQueue(
                model: loadedModel,
                vocab: loadedVocab,
                leftContext: leftContext,
                candidates: candidates,
                scale: scale
            )
        }
    }

    @available(iOS 18.0, *)
    private func scoreRawLogProbsOnWorkerQueue(
        model loadedModel: MLModel,
        vocab loadedVocab: MicroVocab,
        leftContext: String,
        candidates: [String],
        scale: Float
    ) -> [Float]? {
        var prefixTokens: [Int32] = [loadedVocab.bosTokenID]
        let ctxIDs = loadedVocab.encode(leftContext)
        if !ctxIDs.isEmpty {
            prefixTokens.append(contentsOf: ctxIDs.suffix(Self.maxLeftContextTokens))
        }
        let prefixLen = prefixTokens.count
        guard let inputIDs = try? MLMultiArray(
            shape: [NSNumber(value: Self.aneBatchSize), NSNumber(value: Self.maxSequenceLength)],
            dataType: .int32
        ) else {
            return nil
        }
        let idPtr = inputIDs.dataPointer.assumingMemoryBound(to: Int32.self)
        let inRowStride = inputIDs.strides.count >= 2 ? inputIDs.strides[0].intValue : Self.maxSequenceLength
        let inColStride = inputIDs.strides.count >= 2 ? inputIDs.strides[1].intValue : 1
        let maxCandLen = Self.maxSequenceLength - prefixLen
        let outCols = Self.maxSequenceLength - 1

        var results = [Float](repeating: 0.0, count: candidates.count)
        var chunkStart = 0
        while chunkStart < candidates.count {
            guard Self.hasSufficientMemory() else {
                unloadLockedOnWorkerQueue()
                return nil
            }
            let chunkEnd = min(chunkStart + Self.aneBatchSize, candidates.count)
            for r in 0..<Self.aneBatchSize {
                let rowBase = r * inRowStride
                for c in 0..<Self.maxSequenceLength {
                    idPtr[rowBase + c * inColStride] = loadedVocab.bosTokenID
                }
            }
            var spans: [(start: Int, end: Int)] = []
            spans.reserveCapacity(chunkEnd - chunkStart)
            for idx in chunkStart..<chunkEnd {
                let row = idx - chunkStart
                let rowBase = row * inRowStride
                for i in 0..<prefixLen {
                    idPtr[rowBase + i * inColStride] = prefixTokens[i]
                }
                let cIDs = loadedVocab.encode(candidates[idx])
                let useLen = min(cIDs.count, maxCandLen)
                for j in 0..<useLen {
                    idPtr[rowBase + (prefixLen + j) * inColStride] = cIDs[j]
                }
                spans.append((start: prefixLen - 1, end: prefixLen + useLen - 1))
            }
            guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLFeatureValue(multiArray: inputIDs),
            ]),
                let output = try? loadedModel.prediction(from: provider),
                let tokenLogProbs = output.featureValue(for: "token_logprobs")?.multiArrayValue
            else {
                return nil
            }
            for idx in chunkStart..<chunkEnd {
                let row = idx - chunkStart
                let span = spans[row]
                if span.end > span.start {
                    let sum = Self.sumRowSpan(
                        array: tokenLogProbs,
                        row: row,
                        cols: outCols,
                        startCol: span.start,
                        endCol: span.end
                    )
                    results[idx] = sum * scale
                } else {
                    results[idx] = -1e4 * scale
                }
            }
            chunkStart = chunkEnd
        }
        return results
    }

    // MARK: - Worker Queue Execution

    @available(iOS 18.0, *)
    private func performRescoreOnWorkerQueue(
        leftContext: String,
        candidates: [String],
        stage1Scores: [Float],
        generation: UInt64,
        expectedEpoch: UInt64
    ) -> [Int]? {
        guard isRequestCurrent(generation: generation, expectedEpoch: expectedEpoch) else {
            return nil
        }

        // Hard Jetsam gate before every rescore: unload immediately if headroom < 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return nil
        }

        guard ensureModelLoadedOnWorkerQueue(),
              let loadedModel = model,
              let loadedVocab = vocab
        else {
            return nil
        }

        let topKCount = min(candidates.count, Self.maxCandidates)
        let topCandidates = Array(candidates.prefix(topKCount))

        // Tokenize left context (always prepend `<bos>` + up to 16 trailing context tokens).
        var prefixTokens: [Int32] = [loadedVocab.bosTokenID]
        let ctxIDs = loadedVocab.encode(leftContext)
        if !ctxIDs.isEmpty {
            prefixTokens.append(contentsOf: ctxIDs.suffix(Self.maxLeftContextTokens))
        }
        let prefixLen = prefixTokens.count

        // Reuse ONE `[6, 48]` Int32 buffer across `1..2` ANE chunks (`<= 12` candidates, `<= 1.6 ms`).
        guard let inputIDs = try? MLMultiArray(
            shape: [NSNumber(value: Self.aneBatchSize), NSNumber(value: Self.maxSequenceLength)],
            dataType: .int32
        ) else {
            return nil
        }
        let idPtr = inputIDs.dataPointer.assumingMemoryBound(to: Int32.self)
        let inRowStride = inputIDs.strides.count >= 2 ? inputIDs.strides[0].intValue : Self.maxSequenceLength
        let inColStride = inputIDs.strides.count >= 2 ? inputIDs.strides[1].intValue : 1
        let maxCandLen = Self.maxSequenceLength - prefixLen
        let outCols = Self.maxSequenceLength - 1

        var scored: [(index: Int, score: Float)] = []
        scored.reserveCapacity(topKCount)

        var chunkStart = 0
        while chunkStart < topKCount {
            guard isRequestCurrent(generation: generation, expectedEpoch: expectedEpoch),
                  Self.hasSufficientMemory()
            else {
                if !Self.hasSufficientMemory() {
                    unloadLockedOnWorkerQueue()
                }
                return nil
            }

            let chunkEnd = min(chunkStart + Self.aneBatchSize, topKCount)
            for r in 0..<Self.aneBatchSize {
                let rowBase = r * inRowStride
                for c in 0..<Self.maxSequenceLength {
                    idPtr[rowBase + c * inColStride] = loadedVocab.bosTokenID
                }
            }

            var candSpans: [(start: Int, end: Int)] = []
            candSpans.reserveCapacity(chunkEnd - chunkStart)

            for idx in chunkStart..<chunkEnd {
                let row = idx - chunkStart
                let rowBase = row * inRowStride
                for i in 0..<prefixLen {
                    idPtr[rowBase + i * inColStride] = prefixTokens[i]
                }
                let cIDs = loadedVocab.encode(topCandidates[idx])
                let useLen = min(cIDs.count, maxCandLen)
                for j in 0..<useLen {
                    idPtr[rowBase + (prefixLen + j) * inColStride] = cIDs[j]
                }
                // Output index `t` scores token at `input_ids[t + 1]`.
                candSpans.append((start: prefixLen - 1, end: prefixLen + useLen - 1))
            }

            // Single `~0.8 ms` ANE dispatch returning `[6, 47] fp16` (`564 bytes`) SNLM log-probs!
            guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLFeatureValue(multiArray: inputIDs),
            ]),
                let output = try? loadedModel.prediction(from: provider),
                let tokenLogProbs = output.featureValue(for: "token_logprobs")?.multiArrayValue
            else {
                return nil
            }

            for idx in chunkStart..<chunkEnd {
                let row = idx - chunkStart
                let span = candSpans[row]
                guard span.end > span.start else {
                    scored.append((idx, -1e9))
                    continue
                }
                let aneSum = Self.sumRowSpan(
                    array: tokenLogProbs,
                    row: row,
                    cols: outCols,
                    startCol: span.start,
                    endCol: span.end
                )
                // Combine ANE SNLM log-prob with Stage-1 lattice/channel score when provided.
                let stage1Prior: Float = idx < stage1Scores.count
                    ? (Self.stage1ScoreWeight * stage1Scores[idx])
                    : (-0.05 * Float(idx))
                scored.append((idx, aneSum + stage1Prior))
            }

            chunkStart = chunkEnd
        }

        let sortedTop = scored.sorted { lhs, rhs in
            if abs(lhs.score - rhs.score) > 1e-4 {
                return lhs.score > rhs.score
            }
            return lhs.index < rhs.index
        }

        var reorderedIndices = sortedTop.map(\.index)
        if candidates.count > topKCount {
            reorderedIndices.append(contentsOf: topKCount..<candidates.count)
        }

        let isIdentity = reorderedIndices.enumerated().allSatisfy { offset, element in
            offset == element
        }
        return isIdentity ? nil : reorderedIndices
    }

    @available(iOS 18.0, *)
    private func ensureModelLoadedOnWorkerQueue() -> Bool {
        if model != nil && vocab != nil {
            return true
        }
        // Hard Jetsam gate before loading: refuse to map model if headroom < 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return false
        }
        guard let dir = resolvedModelDirectory() else {
            return false
        }
        let compiledURL = dir.appendingPathComponent(Self.compiledModelFilename, isDirectory: true)
        let vocabURL = dir.appendingPathComponent(Self.vocabFilename, isDirectory: false)
        let fm = FileManager.default
        guard fm.fileExists(atPath: compiledURL.path),
              fm.fileExists(atPath: vocabURL.path)
        else {
            stateLock.withLock { $0.filesPresent = false }
            return false
        }

        guard let loadedVocab = MicroVocab.load(from: vocabURL) else {
            return false
        }

        let config = MLModelConfiguration()
        // Strictly CPU + ANE only — never `.all` GPU/Metal fallback inside `ChimeKeyboard.appex`.
        config.computeUnits = .cpuAndNeuralEngine

        guard let loadedModel = try? MLModel(contentsOf: compiledURL, configuration: config) else {
            return false
        }

        // Re-verify memory headroom after load; immediately unload if loading pushed us under 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return false
        }

        self.model = loadedModel
        self.vocab = loadedVocab
        stateLock.withLock { $0.isModelWarm = true }
        return true
    }

    private func unloadLockedOnWorkerQueue() {
        model = nil
        vocab = nil
        stateLock.withLock { $0.isModelWarm = false }
    }

    // MARK: - Fast Logit Sum Helper

    private static func sumRowSpan(
        array: MLMultiArray,
        row: Int,
        cols: Int,
        startCol: Int,
        endCol: Int
    ) -> Float {
        let shapeRows = array.shape.count >= 2 ? array.shape[0].intValue : 0
        let shapeCols = array.shape.count >= 2 ? array.shape[1].intValue : cols
        guard row >= 0, row < shapeRows, startCol >= 0, endCol > startCol, endCol <= shapeCols else {
            return -1e9
        }
        // CRITICAL: Apple Neural Engine (ANE) aligns row strides (e.g. shape `[6, 47]` fp16 has
        // `strides = [64, 1]`, NOT `[47, 1]`!). Always index via `array.strides`, never `row * cols`.
        let rowStride = array.strides.count >= 2 ? array.strides[0].intValue : shapeCols
        let colStride = array.strides.count >= 2 ? array.strides[1].intValue : 1
        let base = row * rowStride
        var sum: Float = 0.0
        switch array.dataType {
        case .float16:
            #if arch(arm64)
            let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in startCol..<endCol {
                sum += Float(ptr[base + c * colStride])
            }
            #else
            for c in startCol..<endCol {
                sum += array[base + c * colStride].floatValue
            }
            #endif
        case .float32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for c in startCol..<endCol {
                sum += ptr[base + c * colStride]
            }
        default:
            for c in startCol..<endCol {
                sum += array[base + c * colStride].floatValue
            }
        }
        return sum
    }

    // MARK: - Helpers & Memory Guard

    private func resolvedModelDirectory() -> URL? {
        customModelDirectory ?? Self.defaultModelDirectory()
    }

    private func refreshFilePresenceFlag() {
        guard let dir = resolvedModelDirectory() else {
            stateLock.withLock { $0.filesPresent = false }
            return
        }
        let fm = FileManager.default
        let hasModel = fm.fileExists(atPath: dir.appendingPathComponent(Self.compiledModelFilename).path)
        let hasVocab = fm.fileExists(atPath: dir.appendingPathComponent(Self.vocabFilename).path)
        stateLock.withLock { $0.filesPresent = hasModel && hasVocab }
    }

    private func isRequestCurrent(generation: UInt64, expectedEpoch: UInt64) -> Bool {
        stateLock.withLock { state in
            state.cancelEpoch == expectedEpoch && state.latestGeneration == generation
        }
    }

    /// Queries real kernel Jetsam headroom via `os_proc_available_memory()` (`<os/proc.h>`).
    public static func availableMemoryBytes() -> UInt64 {
        #if os(iOS) || os(tvOS) || os(watchOS) || os(visionOS)
        return UInt64(os_proc_available_memory())
        #else
        return 0
        #endif
    }

    private static func hasSufficientMemory() -> Bool {
        availableMemoryBytes() >= minimumAvailableMemoryBytes
    }
}

// MARK: - Lightweight Greedy Vocabulary Tokenizer

/// Zero-dependency pure-Foundation longest-match tokenizer reading `vocab.json`
/// (`chime_ios_micro_vocab_v1` structured schema or flat `{"token": id}` map).
private struct MicroVocab: Sendable {
    let vocabSize: Int
    let bosTokenID: Int32
    let eosTokenID: Int32
    let unkTokenID: Int32
    let tokenToID: [String: Int32]
    let maxPieceLength: Int

    private struct StructuredVocabFile: Decodable {
        let vocabSize: Int?
        let bosTokenID: Int32?
        let eosTokenID: Int32?
        let unkTokenID: Int32?
        let tokens: [String: Int32]

        enum CodingKeys: String, CodingKey {
            case vocabSize = "vocab_size"
            case bosTokenID = "bos_token_id"
            case eosTokenID = "eos_token_id"
            case unkTokenID = "unk_token_id"
            case tokens
        }
    }

    static func load(from url: URL) -> MicroVocab? {
        guard let data = try? Data(contentsOf: url) else {
            return nil
        }
        let decoder = JSONDecoder()
        if let array = try? decoder.decode([String].self, from: data) {
            var map: [String: Int32] = [:]
            map.reserveCapacity(array.count)
            var maxLen = 1
            for (idx, piece) in array.enumerated() {
                map[piece] = Int32(idx)
                if !piece.hasPrefix("<") || !piece.hasSuffix(">") {
                    maxLen = max(maxLen, piece.count)
                }
            }
            return MicroVocab(
                vocabSize: max(16384, array.count),
                bosTokenID: map["<|endoftext|>"] ?? map["<bos>"] ?? 0,
                eosTokenID: map["<eos>"] ?? map["<|endoftext|>"] ?? 0,
                unkTokenID: map["<unk>"] ?? 1,
                tokenToID: map,
                maxPieceLength: min(16, maxLen)
            )
        }
        if let structured = try? decoder.decode(StructuredVocabFile.self, from: data) {
            let maxLen = min(16, structured.tokens.keys.reduce(1) { max($0, $1.count) })
            return MicroVocab(
                vocabSize: structured.vocabSize ?? max(16384, structured.tokens.count),
                bosTokenID: structured.bosTokenID ?? structured.tokens["<|endoftext|>"] ?? structured.tokens["<bos>"] ?? 0,
                eosTokenID: structured.eosTokenID ?? structured.tokens["<eos>"] ?? structured.tokens["<|endoftext|>"] ?? 0,
                unkTokenID: structured.unkTokenID ?? structured.tokens["<unk>"] ?? 1,
                tokenToID: structured.tokens,
                maxPieceLength: maxLen
            )
        }
        if let flat = try? decoder.decode([String: Int32].self, from: data) {
            let maxLen = min(16, flat.keys.reduce(1) { max($0, $1.count) })
            return MicroVocab(
                vocabSize: max(16384, flat.count),
                bosTokenID: flat["<|endoftext|>"] ?? flat["<bos>"] ?? 0,
                eosTokenID: flat["<eos>"] ?? flat["<|endoftext|>"] ?? 0,
                unkTokenID: flat["<unk>"] ?? 1,
                tokenToID: flat,
                maxPieceLength: maxLen
            )
        }
        return nil
    }

    func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text)
        var ids: [Int32] = []
        ids.reserveCapacity(chars.count)

        var idx = 0
        while idx < chars.count {
            let maxTry = min(maxPieceLength, chars.count - idx)
            var matchedID: Int32?
            var matchedLen = 1

            for len in stride(from: maxTry, through: 1, by: -1) {
                let piece = String(chars[idx..<(idx + len)])
                if let id = tokenToID[piece] {
                    matchedID = id
                    matchedLen = len
                    break
                }
            }

            ids.append(matchedID ?? unkTokenID)
            idx += matchedLen
        }
        return ids
    }
}
