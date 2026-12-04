import Foundation
#if canImport(ChimeVoice)
import ChimeVoice
#endif

/// Thin Swift facade over Chime's canonical Rust offline voice transcript hygiene pipeline
/// (`chime_voice_polish_text`: `postprocess` + `deliver_hygiene` + CJK/Latin spacing).
///
/// Shares 100% identical deterministic cleanup with macOS with zero duplicated regex rules.
public enum VoiceTextPolisher {
    public static func polish(_ rawText: String, style: String, panguSpacing: Bool = true) -> String {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if style == "raw" {
            return trimmed
        }

        #if canImport(ChimeVoice)
        let out: String? = trimmed.withCString { rawPtr in
            style.withCString { stylePtr in
                guard let resPtr = chime_voice_polish_text(rawPtr, stylePtr, panguSpacing) else {
                    return nil
                }
                defer { chime_string_free(resPtr) }
                return String(cString: resPtr)
            }
        }
        if let out {
            return out.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        #endif
        return trimmed
    }
}
