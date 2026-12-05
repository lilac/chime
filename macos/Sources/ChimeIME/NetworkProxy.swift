import CFNetwork
import Foundation

/// Thread-safe proxy parser & `URLSessionConfiguration` applicator shared across update checks,
/// `.imepack` cartridge downloads, voice model downloads, and rewrite model downloads (GitHub #42).
///
/// Empty string inherits macOS system proxy settings automatically. Supported formats:
/// - `http://127.0.0.1:7890` / `https://127.0.0.1:7890`
/// - `socks5://127.0.0.1:1080` / `socks5h://127.0.0.1:1080`
/// - `127.0.0.1:7890` (defaults to HTTP/HTTPS proxy)
public enum ChimeNetworkProxy {
    private final class Box: @unchecked Sendable {
        let lock = NSLock()
        var proxyURL: String = ""
    }

    private static let state = Box()

    public static func setProxyURL(_ raw: String) {
        state.lock.lock()
        state.proxyURL = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        state.lock.unlock()
    }

    public static func currentProxyURL() -> String {
        state.lock.lock()
        defer { state.lock.unlock() }
        return state.proxyURL
    }

    /// Parses a user-supplied proxy address into a `CFNetwork` `connectionProxyDictionary`.
    /// Returns `nil` for empty input (meaning: use macOS system proxy) or invalid URLs.
    public static func proxyDictionary(from raw: String) -> [AnyHashable: Any]? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let normalized = trimmed.contains("://") ? trimmed : "http://\(trimmed)"
        guard let comps = URLComponents(string: normalized),
              let scheme = comps.scheme?.lowercased(),
              let host = comps.host,
              !host.isEmpty,
              let port = comps.port,
              (1...65535).contains(port)
        else {
            return nil
        }

        switch scheme {
        case "http", "https":
            return [
                kCFNetworkProxiesHTTPEnable as String: true,
                kCFNetworkProxiesHTTPProxy as String: host,
                kCFNetworkProxiesHTTPPort as String: port,
                kCFNetworkProxiesHTTPSEnable as String: true,
                kCFNetworkProxiesHTTPSProxy as String: host,
                kCFNetworkProxiesHTTPSPort as String: port
            ]
        case "socks", "socks5", "socks5h":
            return [
                kCFNetworkProxiesSOCKSEnable as String: true,
                kCFNetworkProxiesSOCKSProxy as String: host,
                kCFNetworkProxiesSOCKSPort as String: port
            ]
        default:
            return nil
        }
    }

    /// Applies the active configured proxy (if any) to `configuration`.
    public static func apply(to configuration: URLSessionConfiguration, overrideRaw: String? = nil) {
        let raw = overrideRaw ?? currentProxyURL()
        if let dict = proxyDictionary(from: raw) {
            configuration.connectionProxyDictionary = dict
        }
    }
}
