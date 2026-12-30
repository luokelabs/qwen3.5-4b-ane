// Qwen3.5-4B on the phone: ANE (Core AI tree entries, build "C" = first 16 layers int8) vs GPU (MLX 4-bit g64).
// Same tests as the Mac (qwen3.5-4b-ane/eval): teacher-forced top-1 along the bf16 greedy path of 12 chat prompts,
// greedy generation (128 tokens), and prefill / decode speed on WikiText prompts of 512 and 1900 tokens.
import Foundation
import MLX

struct ChatItem: Decodable { let prompt: String; let ids: [Int]; let ref: [Int] }
struct Data4B: Decodable { let chat: [ChatItem]; let eos: [Int]; let bench: [String: [[Int]]] }

protocol LM: AnyObject {
    func reset()
    func prefill(_ ids: [Int]) async throws -> Int            // argmax after the last id
    func chain(_ ids: [Int]) async throws -> [Int]            // commit ids (<= 8), argmax after each
}

final class AneLM: LM {
    let m: TreeModel
    init(_ m: TreeModel) { self.m = m }
    func reset() { m.reset() }
    func prefill(_ ids: [Int]) async throws -> Int { try await m.feed(ids) }
    func chain(_ ids: [Int]) async throws -> [Int] {
        let T = m.Ts.first { $0 >= ids.count }!
        let lg = try await m.run(ids.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: ids.count)
        let pm = m.e[T]!.head["pm"]
        return (0..<ids.count).map { m.argmax(lg, row: $0, pm: pm) }
    }
}

final class GpuLM: LM {
    let m: Qwen35
    init(_ m: Qwen35) { self.m = m; Memory.cacheLimit = 256 * 1024 * 1024 }
    func reset() { m.reset() }
    func prefill(_ ids: [Int]) async throws -> Int {      // prefill_step 512, as the Mac baseline
        var a = 0, last = 0
        while a < ids.count { let b = Array(ids[a..<min(ids.count, a + 512)]); last = m.forward(b).last!; a += b.count }
        return last
    }
    func chain(_ ids: [Int]) async throws -> [Int] { m.forward(ids) }
}

func runBench(log: ProbeLog, gpu: Bool) async -> [String: Any] {
    let tag = gpu ? "gpu" : "ane"
    var result: [String: Any] = ["compute": tag, "device": deviceModel(), "os": ProcessInfo.processInfo.operatingSystemVersionString]
    var mem: [[String: Any]] = [memSnap("start")]
    let args = CommandLine.arguments
    do {
        guard let root = Bundle.main.url(forResource: "Models", withExtension: nil) else { throw ProbeError("no Models") }
        let data = try JSONDecoder().decode(Data4B.self, from: Data(contentsOf: root.appendingPathComponent("q4b.json")))
        let eos = Set(data.eos)
        let t0 = nowMs()
        let lm: LM
        if gpu {
            lm = GpuLM(try Qwen35(url: root.appendingPathComponent("mlx_q4.safetensors")))
        } else {
            let emb = try NpyF16(root.appendingPathComponent("embed_tokens_fp16.npy"), cols: 2560)
            let dir = root.appendingPathComponent(argStr("--build") ?? "ane_c")
            var tm: TreeModel
            do { tm = try await TreeModel(dir: dir, emb: emb, entries: nil) }
            catch { clearCoreAICache(); log.add(["stage": "load_retry", "error": "\(error)"]); tm = try await TreeModel(dir: dir, emb: emb, entries: nil) }
            result["layout"] = tm.describe()
            lm = AneLM(tm)
            if args.contains("--check") {
                mem.append(memSnap("loaded"))
                let c = data.chat[0]; result["check"] = try await treeCheck(tm, c.ids + Array(c.ref.prefix(32)), log: log)
            }
        }
        result["load_ms"] = r1(nowMs() - t0); mem.append(memSnap("loaded"))
        log.add(["stage": "loaded", "ms": result["load_ms"]!, "mem": mem.last!])

        let power = args.contains("--power")
        var mtpM: MTPAne? = nil, mtpMode = "plain"
        if let modes = argStr("--mtp"), let ane = lm as? AneLM {   // MTP drafts (Models/mtp_h64k)
            let t1 = nowMs()
            let M = try await MTPAne(dir: root.appendingPathComponent("mtp_h64k"), emb: ane.m.emb); mtpM = M
            mtpMode = modes.split(separator: ",").map(String.init).last!
            result["mtp_load_ms"] = r1(nowMs() - t1); mem.append(memSnap("mtp_loaded")); log.add(["stage": "mtp_loaded", "mem": mem.last!])
            if !power {
                let ms = modes.split(separator: ",").map(String.init)
                if !args.contains("--long-only") { result["mtp"] = try await mtpBench(ane.m, M, data.chat, modes: ms, eos: eos, log: log) }
                if args.contains("--long") || args.contains("--long-only") {
                    let long = try JSONDecoder().decode([ChatItem].self, from: Data(contentsOf: root.appendingPathComponent("long.json")))
                    result["mtp_long"] = try await mtpBench(ane.m, M, long, modes: ms, eos: eos, log: log)
                }
                mem.append(memSnap("after_mtp"))
            }
        }
        if args.contains("--prefix"), let ane = lm as? AneLM {   // prefix cache: 1800-token prefix + 64 new tokens, time to first token
            let m = ane.m; var rows: [[String: Any]] = []
            for p in data.bench["1900"]! {
                let pre = Array(p.prefix(1800)), suf = Array(p[1800..<1864])
                m.reset(); let a = nowMs(); let fa = try await m.feed(pre + suf); let full = nowMs() - a
                m.reset(); _ = try await m.feed(pre); let snap = m.snapshot()
                var cached: [Double] = [], fb = 0
                for _ in 0..<3 { m.restore(snap); let b = nowMs(); fb = try await m.feed(suf); cached.append(nowMs() - b) }
                rows.append(["full_ms": r1(full), "cached_ms": r1(cached.min()!), "same_first_token": fa == fb])
            }
            result["prefix"] = rows; log.add(["stage": "prefix", "rows": rows])
        }
        let skip = power || args.contains("--mtp") || args.contains("--prefix")
        if power {   // fixed windows for the Power Profiler: idle, chat generation in a loop, idle
            let win = Double(argInt("--win") ?? 90), idle = Double(argInt("--idlewin") ?? 45); var wins: [[String: Any]] = []
            let iso = ISO8601DateFormatter(); iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            func window(_ name: String, _ secs: Double, _ body: () async throws -> (Int, Int)) async throws {
                let w0 = Date(), r0 = Res.now(); var n = 0, toks = 0
                while Date().timeIntervalSince(w0) < secs { let (x, y) = try await body(); n += x; toks += y }
                wins.append(["name": name, "start": iso.string(from: w0), "end": iso.string(from: Date()), "count": n, "tokens": toks,
                             "secs": r1(Date().timeIntervalSince(w0)), "res": Res.now().since(r0), "thermal": ProcessInfo.processInfo.thermalState.rawValue])
                log.add(["stage": "window", "name": name, "count": n, "tokens": toks])
            }
            try await window("idle0", idle) { try await Task.sleep(nanoseconds: 500_000_000); return (0, 0) }
            var ci = 0
            try await window("chat", win) {
                let c = data.chat[ci % data.chat.count]; ci += 1
                if let M = mtpM, let ane = lm as? AneLM {   // MTP drafts in the power window (--mtp <mode>)
                    let r = try await mtpGenerate(ane.m, mtpMode == "plain" ? nil : M, c.ids, mode: mtpMode, eos: eos)
                    return (1, r.out.count)
                }
                lm.reset(); var t = try await lm.prefill(c.ids), n = 0
                while n < 128 { n += 1; if eos.contains(t) { break }; t = try await lm.chain([t])[0] }
                return (1, n)
            }
            try await window("idle1", idle) { try await Task.sleep(nanoseconds: 500_000_000); return (0, 0) }
            result["windows"] = wins
        }

        // teacher-forced top-1 on the bf16 greedy path
        if !skip && !args.contains("--no-tf") {
            var agree = 0, tot = 0, rows: [[String: Any]] = []
            for c in data.chat {
                lm.reset()
                var preds = [try await lm.prefill(c.ids)]
                var a = 0
                while a < c.ref.count - 1 { let blk = Array(c.ref[a..<min(a + 8, c.ref.count - 1)]); preds += try await lm.chain(blk); a += blk.count }
                let ag = zip(preds, c.ref).filter { $0 == $1 }.count
                agree += ag; tot += c.ref.count
                rows.append(["prompt": String(c.prompt.prefix(20)), "n": c.ref.count, "agree": ag])
            }
            result["tf"] = ["top1_agree": Double(agree) / Double(tot), "tokens": tot, "per_prompt": rows]
            mem.append(memSnap("after_tf")); log.add(["stage": "tf", "top1": Double(agree) / Double(tot), "tokens": tot])
        }

        // greedy generation, 128 new tokens
        if !skip && !args.contains("--no-gen") {
            var gens: [[String: Any]] = [], same = 0
            for c in data.chat {
                lm.reset()
                var t = try await lm.prefill(c.ids), out: [Int] = []
                let ta = nowMs()
                while out.count < 128 { out.append(t); if eos.contains(t) { break }; t = try await lm.chain([t])[0] }
                let dt = nowMs() - ta
                if out == c.ref { same += 1 }
                let pre = zip(out, c.ref).prefix { $0 == $1 }.count
                gens.append(["prompt": String(c.prompt.prefix(20)), "tokens": out, "same_prefix": pre, "identical_to_bf16": out == c.ref,
                             "decode_tok_s": out.count > 1 ? r1(Double(out.count - 1) / dt * 1000) : 0])
            }
            result["gen"] = ["items": gens, "identical_to_bf16": same]
            mem.append(memSnap("after_gen")); log.add(["stage": "gen", "identical": same])
        }

        // speed: prefill + 128 decode steps, 3 prompts per length (after a warm-up)
        if !skip {
        _ = try await lm.prefill(Array(data.bench["512"]![0].prefix(64)))
        var speed: [String: Any] = [:]
        for L in ["512", "1900"] {
            var pf: [Double] = [], dec: [Double] = [], stepAne: [Double] = [], stepHost: [Double] = []
            let r0 = Res.now()
            for p in data.bench[L]! {
                lm.reset()
                let a = nowMs(); var t = try await lm.prefill(p); let b = nowMs()
                if let ane = lm as? AneLM { ane.m.callMs = []; ane.m.hostMs = [] }
                for _ in 0..<128 { t = try await lm.chain([t])[0] }
                let c = nowMs()
                pf.append(Double(p.count) / (b - a) * 1000); dec.append(128 / (c - b) * 1000)
                if let ane = lm as? AneLM { stepAne.append(pct(ane.m.callMs, 0.5)); stepHost.append(pct(ane.m.hostMs, 0.5)) }
            }
            speed[L] = ["prefill_tok_s": r1(pct(pf, 0.5)), "decode_tok_s": r1(pct(dec, 0.5)), "prefill_all": pf.map { r1($0) },
                        "decode_all": dec.map { r1($0) }, "step_ane_ms": stepAne.map { r1($0) }, "step_fold_kv_ms": stepHost.map { r1($0) }, "resources": Res.now().since(r0)]
            mem.append(memSnap("after_bench_\(L)"))
            log.add(["stage": "bench", "L": L, "prefill": r1(pct(pf, 0.5)), "decode": r1(pct(dec, 0.5)), "ane_ms": stepAne.map { r1($0) }, "host_ms": stepHost.map { r1($0) }])
        }
        result["speed"] = speed
        }
    } catch { result["error"] = "\(error)"; log.add(["stage": "error", "error": "\(error)"]) }
    result["memory"] = mem; result["battery"] = Battery.shared.info()
    return result
}
