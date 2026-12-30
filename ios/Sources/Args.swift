import Foundation
func clearCoreAICache() {
    let fm = FileManager.default
    for d in [FileManager.SearchPathDirectory.cachesDirectory, .applicationSupportDirectory] {
        if let u = fm.urls(for: d, in: .userDomainMask).first?.appendingPathComponent("coreai-cache") { try? fm.removeItem(at: u) }
    }
}
func argInt(_ k: String) -> Int? { let a = CommandLine.arguments; if let i = a.firstIndex(of: k), i + 1 < a.count { return Int(a[i + 1]) }; return nil }
func argStr(_ k: String) -> String? { let a = CommandLine.arguments; if let i = a.firstIndex(of: k), i + 1 < a.count { return a[i + 1] }; return nil }
