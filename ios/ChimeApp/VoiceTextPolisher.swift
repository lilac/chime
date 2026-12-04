import Foundation

/// Lightweight, deterministic, 100% offline post-processor for spoken bilingual transcripts.
///
/// Cleans hesitation fillers (`嗯、`, `呃、`, `那个、`, `就是说`), collapses duplicate punctuation,
/// and applies Pangu spacing between Chinese and English/numeric tokens without ever touching the network.
public enum VoiceTextPolisher {
    public static func polish(_ rawText: String, style: String, panguSpacing: Bool = true) -> String {
        var text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return "" }

        if style == "raw" {
            return text
        }

        // 1. Strip safe sentence-leading or pause-delimited hesitation fillers.
        let leadingFillers = [
            #"^(?:嗯+|呃+|啊+|哎+|诶+|哦+)[，,、\s]+"#,
            #"^(?:那个|就是说|怎么说呢|然后呢|就是那个)[，,、\s]+"#,
        ]
        for pattern in leadingFillers {
            text = replacingRegex(pattern, in: text, with: "")
        }

        // 2. Strip mid-sentence isolated fillers flanked by pauses/commas (preserving one comma).
        let midFillers = [
            #"([，,。！？?!；;])\s*(?:嗯+|呃+|啊+|就是说|怎么说呢|就是那个)\s*[，,、]"#,
        ]
        for pattern in midFillers {
            text = replacingRegex(pattern, in: text, with: "$1")
        }

        // 2b. Strip asymmetric mid-phrase hesitation artifacts (`，呃<正文>` / `，嗯<正文>`), keeping
        // a clause comma before explicit coordinating conjunctions.
        text = replacingRegex(
            #"[，,](?:呃|嗯)(?=(?:就是|然后|但是|不过|所以|因为|如果|而且|或者|并且|同时|另外|其实|总之))"#,
            in: text,
            with: "，"
        )
        text = replacingRegex(
            #"[，,](?:呃|嗯)(?=[^\s，。！？、；：…,.!?])"#,
            in: text,
            with: ""
        )

        // 2c. Strip isolated `呃` / `嗯` glued right after ASCII letters/digits (`two呃还有` ->
        // `two还有`, `H1呃A100` -> `H1 A100`), matching Rust `deliver_hygiene.rs`.
        text = replacingRegex(#"([A-Za-z0-9])[呃嗯]([A-Za-z0-9])"#, in: text, with: "$1 $2")
        text = replacingRegex(#"([A-Za-z0-9])呃"#, in: text, with: "$1")
        text = replacingRegex(#"([A-Za-z0-9])嗯(?=[^。！？.!?])"#, in: text, with: "$1")

        if style == "written_polish" {
            // Extra cleanup for written style: strip filler "然后" at sentence starts after period.
            text = replacingRegex(#"([。！？])\s*然后[，,、]"#, in: text, with: "$1")
            text = replacingRegex(#"^然后[，,、\s]+"#, in: text, with: "")
        }

        // 3. Normalize consecutive / redundant Chinese punctuation.
        text = replacingRegex(#"[，,]{2,}"#, in: text, with: "，")
        text = replacingRegex(#"[。]{2,}"#, in: text, with: "。")
        text = replacingRegex(#"[，,]([。！？?!])"#, in: text, with: "$1")
        text = replacingRegex(#"([！？?!])[，,]"#, in: text, with: "$1")
        text = replacingRegex(#"^[，,、；;：:\s]+"#, in: text, with: "")

        // 4. Optional Pangu spacing between CJK and Latin/digits (e.g. `看下Xcode` -> `看下 Xcode`).
        if panguSpacing {
            text = applyPanguSpacing(text)
        }

        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func replacingRegex(_ pattern: String, in text: String, with template: String) -> String {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return text
        }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: template)
    }

    private static func applyPanguSpacing(_ text: String) -> String {
        // CJK followed by ASCII alphanumeric
        var out = replacingRegex(#"([\p{Han}])([A-Za-z0-9])"#, in: text, with: "$1 $2")
        // ASCII alphanumeric followed by CJK
        out = replacingRegex(#"([A-Za-z0-9])([\p{Han}])"#, in: out, with: "$1 $2")
        return out
    }
}
