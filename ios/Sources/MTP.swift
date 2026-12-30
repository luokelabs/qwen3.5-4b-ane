// MTP drafts on the ANE: Qwen3.5-4B's MTP layer as its own Core AI program (qwen3.5-4b-ane/export/mtp_build.py, with
// MTP_VOCAB: a built-in head over the 65536 most frequent tokens), same as qwen3.5-4b-ane/mtp/mtp_ane.py + draft.py.
import CoreAI
import Foundation

final class MTPAne {
    struct Man: Decodable { let Ts: [Int]; let KV: Int; let file: String; let head_parts: Int?; let vocab: [Int]? }
    struct E { let bind: Binding; let e: Buf, hn: Buf, cos: Buf, sin: Buf, anc: Buf, yn: Buf, kn: Buf, vn: Buf, l: [Buf] }
    var keep: [Any] = []
    let Ts: [Int], parts: Int, vocab: [Int], k: Buf, v: Buf, mask: Buf, emb: EmbedTable, fw: [Float]
    var es: [Int: E] = [:], last: E? = nil
    var n = 0, lastRow = 0, calls = 0
    let inv: [Double] = (0..<32).map { 1.0 / pow(1e7, Double(2 * $0) / 64.0) }

    init(dir: URL, emb: EmbedTable) async throws {
        let man = try JSONDecoder().decode(Man.self, from: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
        Ts = man.Ts; parts = man.head_parts ?? 0; vocab = man.vocab ?? []; self.emb = emb
        guard parts > 0, vocab.count == parts * 32768 else { throw ProbeError("MTP build without its draft head") }
        let fwN = try NpyF16(dir.appendingPathComponent("final_norm.npy"), cols: 2560)
        fw = (0..<2560).map { Float(fwN.row(0)[$0]) }
        let model = try await loadModel(dir.appendingPathComponent(man.file), gpu: false)
        keep.append(model)
        let f0 = try Fn(model, "t\(Ts[0])")
        k = try f0.buf("k"); v = try f0.buf("v"); mask = try f0.buf("mask"); keep.append(f0)
        for T in Ts {
            let fn = try Fn(model, "t\(T)")
            let e = try fn.buf("e"), hn = try fn.buf("hn"), cos = try fn.buf("cos"), sin = try fn.buf("sin"), anc = try fn.buf("anc")
            let yn = try fn.buf("yn"), kn = try fn.buf("k_new"), vn = try fn.buf("v_new"), l = try (0..<parts).map { try fn.buf("l\($0)") }
            var outs: [String: Buf] = ["yn": yn, "k_new": kn, "v_new": vn]
            for (i, b) in l.enumerated() { outs["l\(i)"] = b }
            let b = try Binding(fn, ["e": e, "hn": hn, "cos": cos, "sin": sin, "anc": anc, "mask": mask, "k": k, "v": v], outs)
            es[T] = E(bind: b, e: e, hn: hn, cos: cos, sin: sin, anc: anc, yn: yn, kn: kn, vn: vn, l: l); keep.append(fn)
        }
    }

    func reset() { n = 0 }

    private func run(_ toks: [Int], _ hn: [[Float]], _ pos: [Int], _ parents: [Int], scale: [Float]? = nil) async throws -> E {
        let cnt = toks.count, T = Ts.first { $0 >= cnt }!, x = es[T]!
        x.e.zero(); x.hn.zero()
        let s1 = x.e.strides[1], s3 = x.e.strides[3], h1 = x.hn.strides[1], h3 = x.hn.strides[3]
        for (t, id) in toks.enumerated() {
            emb.copyRow(id, to: x.e.p + t * s3, stride: s1)
            let row = hn[t]
            if let scale { for d in 0..<row.count { x.hn.p[d * h1 + t * h3] = Float16(row[d] * scale[d]) } }
            else { for d in 0..<row.count { x.hn.p[d * h1 + t * h3] = Float16(row[d]) } }
        }
        let c0 = x.cos.strides[0], c1 = x.cos.strides[1]
        for t in 0..<T { let pv = t < cnt ? Double(pos[t]) : 0
            for j in 0..<32 { let a = pv * inv[j], c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
                x.cos.p[t * c0 + j * c1] = c; x.cos.p[t * c0 + (j + 32) * c1] = c; x.sin.p[t * c0 + j * c1] = s; x.sin.p[t * c0 + (j + 32) * c1] = s } }
        let a0 = x.anc.strides[0], a1 = x.anc.strides[1]
        x.anc.zero()
        for (i, p) in parents.enumerated() {
            if p >= 0 { for c in 0..<T { x.anc.p[i * a0 + c * a1] = x.anc.p[p * a0 + c * a1] } }
            x.anc.p[i * a0 + i * a1] = 1
        }
        for i in cnt..<T { x.anc.p[i * a0 + i * a1] = 1 }
        mask.fill(Float16(-10000)); for i in 0..<n { mask.p[i * mask.strides[1]] = 0 }
        try await x.bind.run()
        calls += 1; last = x
        return x
    }

    private func rows(_ b: Buf, _ idx: [Int]) -> [[Float]] {
        let s1 = b.strides[1], s3 = b.strides[3], H = b.shape[1]
        return idx.map { r in (0..<H).map { Float(b.p[$0 * s1 + r * s3]) } }
    }

    /// h: main hidden rows (before the final norm); toks: the token after each. Appended to the MTP history. Returns yn rows.
    func commit(_ h: [[Float]], _ toks: [Int]) async throws -> [[Float]] {
        let mx = Ts.max()!; var out: [[Float]] = [], a = 0
        while a < toks.count {
            let c = min(mx, toks.count - a)
            let x = try await run(Array(toks[a..<a + c]), Array(h[a..<a + c]), (0..<c).map { n + $0 }, (0..<c).map { $0 - 1 }, scale: fw)
            for (dst, src) in [(k, x.kn), (v, x.vn)] {
                for hh in 0..<dst.shape[0] { for t in 0..<c { for d in 0..<dst.shape[2] {
                    dst.p[hh * dst.strides[0] + (n + t) * dst.strides[1] + d * dst.strides[2]] = src.p[hh * src.strides[0] + t * src.strides[1] + d * src.strides[2]] } } }
            }
            n += c; lastRow = c - 1
            out += rows(x.yn, Array(0..<c)); a += c
        }
        return out
    }

    /// Draft rows (not kept): parent = row index or -1; hn = what each row continues from; depth 1 = right after history.
    func tree(_ toks: [Int], _ parents: [Int], _ hn: [[Float]], _ depth: [Int]) async throws -> [[Float]] {
        let x = try await run(toks, hn, depth.map { n + $0 - 1 }, parents)
        return rows(x.yn, Array(0..<toks.count))
    }

    /// top-k token ids per row of the last call, from the built-in draft head
    func top(_ rws: [Int], _ kk: Int) -> [[Int]] {
        let x = last!
        return rws.map { r in
            var best = [(Float, Int)](repeating: (-.infinity, 0), count: kk)
            for (pi, b) in x.l.enumerated() {
                let s1 = b.strides[1], o = r * b.strides[3], V = b.shape[1]
                for c in 0..<V { let val = Float(b.p[o + c * s1])
                    if val > best[kk - 1].0 {
                        var j = kk - 1; while j > 0 && best[j - 1].0 < val { best[j] = best[j - 1]; j -= 1 }
                        best[j] = (val, pi * 32768 + c) } }
            }
            return best.map { vocab[$0.1] }
        }
    }
}

/// draft tree [(token, parent or -1)] from the MTP state after the last commit (same shapes as draft.py grow_ane_head)
func mtpGrow(_ M: MTPAne, _ yLast: [Float], _ widths: [Int]) async throws -> [(Int, Int)] {
    var nodes: [(Int, Int)] = [], depth: [Int] = [], hn: [[Float]] = [], ys: [[Float]] = []
    var tops = M.top([M.lastRow], widths[0]), lvl = [-1]
    for (d, w) in widths.enumerated() {
        var new: [Int] = []
        for (j, par) in lvl.enumerated() {
            for t in tops[j].prefix(j == 0 ? w : 1) { nodes.append((t, par)); depth.append(d + 1); hn.append(par < 0 ? yLast : ys[par]); new.append(nodes.count - 1) }
        }
        if d == widths.count - 1 { break }
        ys = try await M.tree(nodes.map { $0.0 }, nodes.map { $0.1 }, hn, depth)
        tops = M.top(new, widths[d + 1]); lvl = new
    }
    return nodes
}

/// greedy generation with MTP drafts (mode "plain": no drafts, same commit path). Returns tokens and timings.
func mtpGenerate(_ m: TreeModel, _ M: MTPAne?, _ ids: [Int], mode: String, eos: Set<Int>, nGen: Int = 128) async throws -> (out: [Int], dec: Double, calls: Int, main: Double, mtp: Double) {
    let widths: [Int] = mode == "plain" ? [] : mode.hasPrefix("chain") ? Array(repeating: 1, count: Int(mode.dropFirst(5))!)
        : mode.dropFirst(4).split(separator: "-").map { Int($0)! }
    let useM = !widths.isEmpty
    m.reset(); m.keepHidden = useM; m.hid = []
    let first = try await m.feed(ids); m.keepHidden = false
    var out = [first], yLast: [Float] = [], mtpMs = 0.0, mainMs = 0.0, calls = 0
    if useM, let M { M.reset(); yLast = try await M.commit(m.hid, Array(ids.dropFirst()) + [first]).last! }
    let t0 = nowMs()
    while out.count < nGen && !eos.contains(out.last!) {
        var draft: [(Int, Int)] = []
        if useM, let M { let ta = nowMs(); draft = try await mtpGrow(M, yLast, widths); mtpMs += nowMs() - ta }
        let nodes = [TNode(tok: out.last!, parent: -1)] + draft.map { TNode(tok: $0.0, parent: $0.1 < 0 ? 0 : 1 + $0.1) }
        let ta = nowMs()
        let lg = try await m.run(nodes, commit: 0)
        mainMs += nowMs() - ta; calls += 1
        let pm = m.e[m.lastT]!.head["pm"]
        var p = m.argmax(lg, row: 0, pm: pm), path = [0], right: [Int] = [], cur = -1
        while let nx = draft.indices.first(where: { draft[$0].1 == cur && draft[$0].0 == p }) {
            path.append(1 + nx); right.append(p); cur = nx; p = m.argmax(lg, row: 1 + nx, pm: pm)
        }
        right.append(p)
        let hr = useM ? m.hidden(path) : []
        m.acceptPath(path)
        if useM, let M { let tb = nowMs(); yLast = try await M.commit(hr, right).last!; mtpMs += nowMs() - tb }
        out += right
    }
    let dec = nowMs() - t0
    var o = Array(out.prefix(nGen)); if let e = o.firstIndex(where: { eos.contains($0) }) { o = Array(o[...e]) }
    return (o, dec, calls, mainMs, mtpMs)
}

/// every chat prompt: plain, then each MTP mode (interleaved so all modes see the same temperature)
func mtpBench(_ m: TreeModel, _ M: MTPAne, _ chat: [ChatItem], modes: [String], eos: Set<Int>, log: ProbeLog) async throws -> [String: Any] {
    let all = ["plain"] + modes
    _ = try await mtpGenerate(m, M, Array(chat[0].ids.prefix(40)), mode: all.last!, eos: eos, nGen: 16)   // warm-up
    var tot: [String: (tok: Int, dec: Double, calls: Int, main: Double, mtp: Double, same: Int, ref: Int)] = [:]
    var items: [[String: Any]] = []
    for (ci, c) in chat.enumerated() {
        var plain: [Int] = []
        for md in all {
            let r = try await mtpGenerate(m, M, c.ids, mode: md, eos: eos)
            if md == "plain" { plain = r.out }
            var t = tot[md] ?? (0, 0, 0, 0, 0, 0, 0)
            t.tok += r.out.count - 1; t.dec += r.dec; t.calls += r.calls; t.main += r.main; t.mtp += r.mtp
            t.same += r.out == plain ? 1 : 0; t.ref += r.out == c.ref ? 1 : 0; tot[md] = t
            let div = r.out == plain ? -1 : (zip(r.out, plain).prefix { $0 == $1 }.count)
            items.append(["prompt": ci, "mode": md, "tokens": r.out.count, "dec_ms": r1(r.dec), "calls": r.calls, "diverge_at": div])
        }
        log.add(["stage": "mtp_prompt", "i": ci])
    }
    var res: [String: Any] = ["items": items]
    for md in all { let t = tot[md]!
        let s: [String: Any] = ["tok_s": r1(Double(t.tok) / t.dec * 1000), "tok_per_call": r1(Double(t.tok) / Double(t.calls) * 100) / 100,
                                "same_as_plain": t.same, "identical_to_bf16": t.ref, "main_ms_per_call": r1(t.main / Double(t.calls)),
                                "mtp_ms_per_call": r1(t.mtp / Double(t.calls))]
        res[md] = s; log.add(["stage": "mtp", "mode": md].merging(s) { a, _ in a })
    }
    return res
}
