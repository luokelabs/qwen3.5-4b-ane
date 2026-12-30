import SwiftUI

@main
struct Q4BApp: App {
    @StateObject var log = ProbeLog()
    var body: some Scene {
        WindowGroup {
            VStack(alignment: .leading, spacing: 8) {
                Text("Qwen3.5-4B ANE vs GPU").font(.headline)
                HStack {
                    Button("ANE") { start("bench", false) }
                    Button("GPU") { start("bench", true) }
                }.buttonStyle(.borderedProminent).font(.caption)
                ScrollView { Text(log.lines.joined(separator: "\n")).font(.system(size: 9, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading) }
            }
            .padding()
            .onAppear {
                KeepAlive.trackState()
                UIApplication.shared.isIdleTimerDisabled = true
                if CommandLine.arguments.contains("--keepalive") { KeepAlive.start() }
                if let t = argStr("--test"), let c = argStr("--compute") { start(t, c == "gpu") }
            }
        }
    }
    func start(_ test: String, _ gpu: Bool) {
        let l = log
        Task.detached(priority: .userInitiated) {
            setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)
            Battery.shared.start()
            var pre: [String: Any] = ["battery_start": Battery.shared.info()]
            if let idle = argInt("--idle"), idle > 0 {
                let i0 = Res.now(); try? await Task.sleep(nanoseconds: UInt64(idle) * 1_000_000_000); pre["idle"] = Res.now().since(i0)
            }
            var r = await runBench(log: l, gpu: gpu)
            r.merge(pre) { a, _ in a }
            let name = "\(test)_\(gpu ? "gpu" : "ane")\(argStr("--tag").map { "_" + $0 } ?? "").json"
            let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent(name)
            if let d = try? JSONSerialization.data(withJSONObject: r, options: [.prettyPrinted, .sortedKeys]) { try? d.write(to: url) }
            l.add(["stage": "done", "file": name, "error": r["error"] ?? ""])
        }
    }
}
