// Qwen3.5 tree-entry ANE runtime (Core AI), copied from ios-asr-tidy/Sources/Tidy.swift (TreeModel + treeCheck).
import CoreAI
import Foundation

// MARK: strided fp16 helpers -------------------------------------------------------------------------------------

extension Buf {
    @inline(__always) func at(_ i: [Int]) -> Int { var o = 0; for k in 0..<i.count { o += i[k] * strides[k] }; return o }
    func zero() { memset(surface.baseAddress, 0, surface.allocationSize) }
    /// every element of the tensor in row-major order -> callback(linear index, element offset)
    func forEach(_ f: (Int, Int) -> Void) {
        let n = shape.reduce(1, *); var idx = [Int](repeating: 0, count: shape.count)
        for li in 0..<n {
            var off = 0; for k in 0..<shape.count { off += idx[k] * strides[k] }
            f(li, off)
            var k = shape.count - 1
            while k >= 0 { idx[k] += 1; if idx[k] < shape[k] { break }; idx[k] = 0; k -= 1 }
        }
    }
    func fill(_ v: Float16) { forEach { _, o in p[o] = v } }
    /// copy all of `src` (same shape) into self
    func copy(from src: Buf) {
        if src.shape == shape && src.strides == strides { memcpy(p, src.p, min(surface.allocationSize, src.surface.allocationSize)); return }
        var offs: [Int] = []; offs.reserveCapacity(shape.reduce(1, *)); src.forEach { _, o in offs.append(o) }
        forEach { li, o in p[o] = src.p[offs[li]] }
    }
    func snapshot() -> Data { Data(bytes: surface.baseAddress, count: surface.allocationSize) }
    func restore(_ d: Data) { d.withUnsafeBytes { memcpy(surface.baseAddress, $0.baseAddress!, min(d.count, surface.allocationSize)) } }
}

/// Token embedding table, memory-mapped; copyRow writes one token's vector into a strided Float16 buffer.
protocol EmbedTable { func copyRow(_ i: Int, to p: UnsafeMutablePointer<Float16>, stride: Int) }

/// 8-bit table: embed_tokens_int8.npy (V, D) int8 and embed_tokens_int8_scale.npy (V,) fp16; vector = int8 row * its scale.
final class EmbedI8: EmbedTable {
    let q: NpyF16, s: NpyF16, D: Int
    init(_ dir: URL, cols: Int) throws {
        q = try NpyF16(dir.appendingPathComponent("embed_tokens_int8.npy"), cols: cols)
        s = try NpyF16(dir.appendingPathComponent("embed_tokens_int8_scale.npy"), cols: 1); D = cols
    }
    func copyRow(_ i: Int, to p: UnsafeMutablePointer<Float16>, stride: Int) {
        let r = (q.base + q.data + i * D).assumingMemoryBound(to: Int8.self), k = Float(s.row(i)[0])
        for d in 0..<D { p[d * stride] = Float16(Float(r[d]) * k) }
    }
}

final class NpyF16: EmbedTable {
    let base: UnsafeMutableRawPointer, size: Int, cols: Int, data: Int
    init(_ url: URL, cols: Int) throws {
        let fd = open(url.path, O_RDONLY); guard fd >= 0 else { throw ProbeError("open \(url.lastPathComponent)") }
        var st = stat(); fstat(fd, &st); size = Int(st.st_size)
        guard let m = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), m != MAP_FAILED else { throw ProbeError("mmap npy") }
        close(fd); base = m; self.cols = cols
        let hl = Int(m.load(fromByteOffset: 8, as: UInt16.self)); data = 10 + hl
    }
    func copyRow(_ i: Int, to p: UnsafeMutablePointer<Float16>, stride: Int) { let r = row(i); for d in 0..<cols { p[d * stride] = r[d] } }
    func row(_ i: Int) -> UnsafePointer<Float16> { UnsafePointer((base + data + i * cols * 2).assumingMemoryBound(to: Float16.self)) }
}

// MARK: ANE tree model -------------------------------------------------------------------------------------------

struct TNode { let tok: Int; let parent: Int }

final class TreeModel {
    struct Man: Decodable { let Ts: [Int]; let PTs: [Int]; let KV: Int; let chunks: [Ch]; let head: String
        struct Ch: Decodable { let file: String; let gdn_j: [Int]; let att_j: [Int] } }
    struct Entry { let binds: [Binding]; let io: [String: Buf]; let rows: [String: Buf]; let recOut: [String: Buf]; let kvNew: [String: Buf]; let head: [String: Buf]
                   var kh: [String: Buf] = [:], vn: [String: Buf] = [:], cum: [String: Buf] = [:]; var hx: Buf? = nil }
    struct PEntry { let binds: [Binding]; let io: [String: Buf]; let y: Buf; let convNew: [String: Buf]; let recOut: [String: Buf]; let kvNew: [String: Buf] }

    var keep: [Any] = []
    let Ts: [Int], KV: Int, man: Man, emb: EmbedTable
    var kv: [String: Buf] = [:], rec: [String: Buf] = [:], conv: [String: Buf] = [:]
    let mask: Buf
    var e: [Int: Entry] = [:], pe: [Int: PEntry] = [:]
    var hplan: Binding? = nil, hx: Buf? = nil, ho: [String: Buf] = [:]
    var pos = 0, lastArg = 0, calls = 0
    var lazy = false   // 4B builds: no cmask/clast; entries return kh/vn/cum and the host folds committed rows into rec
    let inv: [Double] = (0..<32).map { 1.0 / pow(1e7, Double(2 * $0) / 64.0) }   // rot 64 of head_dim 256, theta 1e7
    var callMs: [Double] = [], hostMs: [Double] = []
    var lastT = 0
    var keepHidden = false, hid: [[Float]] = []   // MTP drafts: the head input (main hidden before the final norm) of committed rows

    init(dir: URL, emb: EmbedTable, entries: [Int]?) async throws {
        man = try JSONDecoder().decode(Man.self, from: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
        Ts = man.Ts.filter { entries == nil || entries!.contains($0) }; KV = man.KV; self.emb = emb
        var models: [AIModel] = []
        for ch in man.chunks { models.append(try await loadModel(dir.appendingPathComponent(ch.file), gpu: false)) }
        let head = try await loadModel(dir.appendingPathComponent(man.head), gpu: false)
        keep += models; keep.append(head)
        let T0 = Ts[0]
        let f0 = try models.map { try Fn($0, "t\(T0)") }
        for (i, ch) in man.chunks.enumerated() {
            for j in ch.att_j { for s in ["k", "v"] { kv["\(i)\(s)\(j)"] = try f0[i].buf("\(s)\(j)") } }
            for j in ch.gdn_j { rec["\(i)_\(j)"] = try f0[i].buf("rec\(j)"); conv["\(i)_\(j)"] = try f0[i].buf("conv\(j)") }
        }
        mask = try f0[0].buf("mask")
        keep.append(f0)
        for T in Ts {
            let fn = try models.map { try Fn($0, "t\(T)") }; let hf = try Fn(head, "t\(T)")
            var io: [String: Buf] = [:]
            let own = ["cos", "sin", "anc", "tsel", "cmask", "clast"].filter { fn[0].specs[$0] != nil }
            lazy = fn[0].specs["cmask"] == nil
            for n in ["x"] + own { io[n] = try fn[0].buf(n) }
            var kh: [String: Buf] = [:], vn: [String: Buf] = [:], cum: [String: Buf] = [:]
            var binds: [Binding] = [], x = io["x"]!, rows: [String: Buf] = [:], ro: [String: Buf] = [:], kn: [String: Buf] = [:]
            for (i, ch) in man.chunks.enumerated() {
                let y = i + 1 < man.chunks.count ? try fn[i + 1].buf("x") : try hf.buf("x")
                var ins: [String: Buf] = ["x": x, "mask": mask], outs: [String: Buf] = ["y": y]
                for n in own { ins[n] = io[n]! }
                for j in ch.gdn_j {
                    ins["conv\(j)"] = conv["\(i)_\(j)"]!; ins["rec\(j)"] = rec["\(i)_\(j)"]!
                    let r = try fn[i].buf("rows\(j)"); outs["rows\(j)"] = r; rows["\(i)_\(j)"] = r
                    if lazy {
                        let a = try fn[i].buf("kh\(j)"), b = try fn[i].buf("vn\(j)"), c = try fn[i].buf("cum\(j)")
                        outs["kh\(j)"] = a; outs["vn\(j)"] = b; outs["cum\(j)"] = c; kh["\(i)_\(j)"] = a; vn["\(i)_\(j)"] = b; cum["\(i)_\(j)"] = c
                    } else { let o = try fn[i].buf("rec_out\(j)"); outs["rec_out\(j)"] = o; ro["\(i)_\(j)"] = o }
                }
                for j in ch.att_j {
                    ins["k\(j)"] = kv["\(i)k\(j)"]!; ins["v\(j)"] = kv["\(i)v\(j)"]!
                    for s in ["k", "v"] { let b = try fn[i].buf("\(s)\(j)_new"); outs["\(s)\(j)_new"] = b; kn["\(i)\(s)\(j)"] = b }
                }
                binds.append(try Binding(fn[i], ins, outs)); x = y
            }
            var hout: [String: Buf] = [:]; for n in ["logits", "pm", "ps"] { hout[n] = try hf.buf(n) }
            binds.append(try Binding(hf, ["x": x], hout))
            e[T] = Entry(binds: binds, io: io, rows: rows, recOut: ro, kvNew: kn, head: hout, kh: kh, vn: vn, cum: cum, hx: x)
            keep.append(fn); keep.append(hf)
        }
        for TP in man.PTs {
            let fn = try models.map { try Fn($0, "p\(TP)") }
            var io: [String: Buf] = [:]
            for n in ["x", "cos", "sin", "valid", "sel_out"] { io[n] = try fn[0].buf(n) }
            var binds: [Binding] = [], x = io["x"]!, cn: [String: Buf] = [:], ro: [String: Buf] = [:], kn: [String: Buf] = [:]
            for (i, ch) in man.chunks.enumerated() {
                let y = i + 1 < man.chunks.count ? try fn[i + 1].buf("x") : try fn[i].buf("y")
                var ins: [String: Buf] = ["x": x, "mask": mask], outs: [String: Buf] = ["y": y]
                for n in ["cos", "sin", "valid", "sel_out"] { ins[n] = io[n]! }
                for j in ch.gdn_j {
                    ins["conv\(j)"] = conv["\(i)_\(j)"]!; ins["rec\(j)"] = rec["\(i)_\(j)"]!
                    let c = try fn[i].buf("conv_new\(j)"), o = try fn[i].buf("rec_out\(j)"); outs["conv_new\(j)"] = c; outs["rec_out\(j)"] = o
                    cn["\(i)_\(j)"] = c; ro["\(i)_\(j)"] = o
                }
                for j in ch.att_j {
                    ins["k\(j)"] = kv["\(i)k\(j)"]!; ins["v\(j)"] = kv["\(i)v\(j)"]!
                    for s in ["k", "v"] { let b = try fn[i].buf("\(s)\(j)_new"); outs["\(s)\(j)_new"] = b; kn["\(i)\(s)\(j)"] = b }
                }
                binds.append(try Binding(fn[i], ins, outs)); x = y
            }
            pe[TP] = PEntry(binds: binds, io: io, y: x, convNew: cn, recOut: ro, kvNew: kn)
            keep.append(fn)
        }
        if !pe.isEmpty {
            let hf = try Fn(head, "t\(T0)"); let x = try hf.buf("x")
            for n in ["logits", "pm", "ps"] { ho[n] = try hf.buf(n) }
            hplan = try Binding(hf, ["x": x], ho); hx = x; keep.append(hf)
        }
        reset()
    }

    func describe() -> [String: Any] {
        var d: [String: Any] = ["Ts": Ts, "PTs": man.PTs]
        if let a = e[Ts[0]] { for (k, b) in a.io { d["t_\(k)"] = "\(b.shape) \(b.strides)" }; for (k, b) in a.head { d["h_\(k)"] = "\(b.shape) \(b.strides)" } }
        d["mask"] = "\(mask.shape) \(mask.strides)"; if let b = kv.first?.value { d["kv"] = "\(b.shape) \(b.strides)" }
        if let b = rec.first?.value { d["rec"] = "\(b.shape) \(b.strides)" }; if let b = conv.first?.value { d["conv"] = "\(b.shape) \(b.strides)" }
        if let a = e[Ts[0]], let b = a.rows.first?.value { d["rows"] = "\(b.shape) \(b.strides)" }
        if let a = e[Ts[0]], let b = a.kvNew.first?.value { d["kv_new"] = "\(b.shape) \(b.strides)" }
        if let a = e[Ts[0]], let b = a.kh.first?.value { d["kh"] = "\(b.shape) \(b.strides)"; d["vn"] = "\(a.vn.first!.value.shape)"; d["cum"] = "\(a.cum.first!.value.shape)"; d["lazy"] = lazy }
        return d
    }

    func reset() { for b in rec.values { b.zero() }; for b in conv.values { b.zero() }; pos = 0 }
    struct Snap { let pos: Int; let last: Int; let rec: [String: Data]; let conv: [String: Data] }
    func snapshot() -> Snap { Snap(pos: pos, last: lastArg, rec: rec.mapValues { $0.snapshot() }, conv: conv.mapValues { $0.snapshot() }) }
    func restore(_ s: Snap) { for (k, b) in rec { b.restore(s.rec[k]!) }; for (k, b) in conv { b.restore(s.conv[k]!) }; pos = s.pos; lastArg = s.last }

    func writeX(_ x: Buf, _ ids: [Int], T: Int) {
        x.zero(); let s1 = x.strides[1], s3 = x.strides[3]
        for (t, id) in ids.enumerated() { emb.copyRow(id, to: x.p + t * s3, stride: s1) }
    }
    func writeRope(_ cos: Buf, _ sin: Buf, _ posv: [Double]) {
        let s0 = cos.strides[0], s1 = cos.strides[1]
        for (t, pv) in posv.enumerated() { for j in 0..<32 {
            let a = pv * inv[j], c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
            cos.p[t * s0 + j * s1] = c; cos.p[t * s0 + (j + 32) * s1] = c; sin.p[t * s0 + j * s1] = s; sin.p[t * s0 + (j + 32) * s1] = s
        } }
    }
    func writeMask() { mask.fill(Float16(-10000)); for i in 0..<pos { mask.p[i * mask.strides[1]] = 0 } }
    func appendKV(_ src: [String: Buf], n: Int) { appendKV(src, idx: Array(0..<n)) }
    /// rows idx of the new k / v (in that order) to history positions pos, pos+1, ...
    func appendKV(_ src: [String: Buf], idx: [Int]) {
        for (k, b) in kv { let s = src[k]!
            for h in 0..<b.shape[0] { for (t, r) in idx.enumerated() { for d in 0..<b.shape[2] { b.p[h * b.strides[0] + (pos + t) * b.strides[1] + d * b.strides[2]] = s.p[h * s.strides[0] + r * s.strides[1] + d * s.strides[2]] } } }
        }
    }
    /// rows of a (1, H, 1, T) buffer as Float vectors
    func cols(_ b: Buf, _ idx: [Int]) -> [[Float]] {
        let s1 = b.strides[1], s3 = b.strides[3], H = b.shape[1]
        return idx.map { r in (0..<H).map { Float(b.p[$0 * s1 + r * s3]) } }
    }
    /// main hidden (head input) of rows of the last tree call
    func hidden(_ rows: [Int]) -> [[Float]] { cols(e[lastT]!.hx!, rows) }

    /// After run(nodes, commit: 0): commit the root path `path` (row indices, path[0] = 0, each the parent of the next).
    func acceptPath(_ path: [Int]) {
        let en = e[lastT]!, n = path.count, tf = nowMs()
        precondition(lazy, "acceptPath needs a lazy build")
        fold(en, idx: path)
        for (k, b) in conv { let r = en.rows[k]!   // rows = [history 3 ; T rows]; sequence = history ++ path rows
            for t in 0..<3 { let s = n + t, src = s < 3 ? s : 3 + path[s - 3]
                for c in 0..<b.shape[1] { b.p[t * b.strides[0] + c * b.strides[1]] = r.p[src * r.strides[0] + c * r.strides[1]] } }
        }
        appendKV(en.kvNew, idx: path)
        hostMs.append(nowMs() - tf)
        pos += n
        lastArg = argmax(en.head["logits"]!, row: path.last!, pm: en.head["pm"])
    }
    /// argmax of one logits row: the part with the largest pm (per-part max from the head), then that part only
    func argmax(_ lg: Buf, row r: Int, pm: Buf? = nil) -> Int {
        let s0 = lg.strides[0], s1 = lg.strides[1], V = lg.shape[1]
        var lo = 0, hi = V
        if let pm, pm.shape[1] > 1 {
            var bp = 0, bv = -Float.infinity
            for k in 0..<pm.shape[1] { let x = Float(pm.p[r * pm.strides[0] + k * pm.strides[1]]); if x > bv { bv = x; bp = k } }
            let w = V / pm.shape[1]; lo = bp * w; hi = bp == pm.shape[1] - 1 ? V : lo + w
        }
        var best = -Float.infinity, bi = 0
        for v in lo..<hi { let x = Float(lg.p[r * s0 + v * s1]); if x > best { best = x; bi = v } }
        return bi
    }
    func logitsRow(_ lg: Buf, row r: Int) -> [Float] { (0..<lg.shape[1]).map { Float(lg.p[r * lg.strides[0] + $0 * lg.strides[1]]) } }
    func runBinds(_ bs: [Binding]) async throws { let t0 = nowMs(); for b in bs { try await b.run() }; callMs.append(nowMs() - t0); calls += 1 }

    /// nodes in topological order (parent: row index or -1); rows 0..<commit are a chain from the root and get committed.
    /// Returns the head buffers (logits rows = nodes).
    @discardableResult
    func run(_ nodes: [TNode], commit: Int, forceT: Int? = nil) async throws -> Buf {
        let n = nodes.count
        let T = forceT ?? Ts.first { $0 >= n }!
        let en = e[T]!, io = en.io
        lastT = T
        let anc = io["anc"]!, tsel = io["tsel"]!
        anc.zero(); tsel.zero()
        var depth = [Int](repeating: 0, count: n)
        let a0 = anc.strides[0], a1 = anc.strides[1]
        for (i, nd) in nodes.enumerated() {
            let p = nd.parent
            depth[i] = p < 0 ? 0 : depth[p] + 1
            if p >= 0 { for c in 0..<T { anc.p[i * a0 + c * a1] = anc.p[p * a0 + c * a1] } }
            anc.p[i * a0 + i * a1] = 1
            var a = p
            for k in 1...3 {
                if a >= 0 { tsel.p[tsel.at([k - 1, i, 3 + a])] = 1; a = nodes[a].parent }
                else { let back = k - depth[i]; tsel.p[tsel.at([k - 1, i, 3 - back])] = 1 }
            }
        }
        for i in n..<T { anc.p[i * a0 + i * a1] = 1 }
        writeX(io["x"]!, nodes.map { $0.tok }, T: T)
        writeRope(io["cos"]!, io["sin"]!, (0..<T).map { $0 < n ? Double(pos + depth[$0]) : 0 })
        writeMask()
        if !lazy {
            let cm = io["cmask"]!, cl = io["clast"]!; cm.zero(); cl.zero()
            if commit > 0 { for t in 0..<commit { cm.p[t * cm.strides[1]] = 1 }; cl.p[(commit - 1) * cl.strides[1]] = 1 }
        }
        try await runBinds(en.binds)
        let lg = en.head["logits"]!
        if commit > 0 {
            let tf = nowMs()
            if keepHidden { hid += cols(en.hx!, Array(0..<commit)) }
            if lazy { fold(en, idx: Array(0..<commit)) } else { for (k, b) in rec { b.copy(from: en.recOut[k]!) } }
            for (k, b) in conv { let r = en.rows[k]!   // rows = [history 3 ; T rows]: new history = rows[commit ..< commit+3]
                for t in 0..<3 { for c in 0..<b.shape[1] { b.p[t * b.strides[0] + c * b.strides[1]] = r.p[(commit + t) * r.strides[0] + c * r.strides[1]] } }
            }
            appendKV(en.kvNew, n: commit)
            hostMs.append(nowMs() - tf)
            pos += commit
            lastArg = argmax(lg, row: commit - 1, pm: en.head["pm"])
        }
        return lg
    }

    /// fold.c in Swift: rec = rec * exp(g[n-1]) + sum_i exp(min(0, g[n-1] - g[i])) * k[i]^T v[i], per head.
    /// rec (H, K, V), k (H, T, K), v (H, T, V), g = cum (H, T, 1); one layer per thread.
    func fold(_ en: Entry, idx: [Int]) {
        let n = idx.count
        let keys = Array(rec.keys)
        DispatchQueue.concurrentPerform(iterations: keys.count) { li in
            let key = keys[li], r = rec[key]!, k = en.kh[key]!, v = en.vn[key]!, g = en.cum[key]!
            let H = r.shape[0], K = r.shape[1], V = r.shape[2]
            let rs = r.strides, ks = k.strides, vs = v.strides, gs = g.strides
            var w = [Float](repeating: 0, count: n), acc = [Float](repeating: 0, count: V)
            for h in 0..<H {
                let last = Float(g.p[h * gs[0] + idx[n - 1] * gs[1]]), keep = expf(last)
                for i in 0..<n { w[i] = expf(min(0, last - Float(g.p[h * gs[0] + idx[i] * gs[1]]))) }
                for row in 0..<K {
                    let out = r.p + h * rs[0] + row * rs[1]
                    for d in 0..<V { acc[d] = Float(out[d * rs[2]]) * keep }
                    for i in 0..<n {
                        let c = w[i] * Float(k.p[h * ks[0] + idx[i] * ks[1] + row * ks[2]])
                        let vp = v.p + h * vs[0] + idx[i] * vs[1]
                        for d in 0..<V { acc[d] += c * Float(vp[d * vs[2]]) }
                    }
                    for d in 0..<V { out[d * rs[2]] = Float16(acc[d]) }
                }
            }
        }
    }

    /// up to TP ids of one sequence through p<TP>, head on the last row
    func prefill(_ ids: [Int]) async throws {
        let n = ids.count, TP = pe.keys.sorted().first { $0 >= n }!
        let en = pe[TP]!, io = en.io
        writeX(io["x"]!, ids, T: TP)
        writeRope(io["cos"]!, io["sin"]!, (0..<TP).map { Double(min(pos + $0, pos + n - 1)) })
        let va = io["valid"]!; va.zero(); for t in 0..<n { va.p[t * va.strides[1]] = 1 }
        let so = io["sel_out"]!; so.zero(); for k in 0..<3 { so.p[so.at([k, n + k])] = 1 }
        writeMask()
        try await runBinds(en.binds)
        if keepHidden { hid += cols(en.y, Array(0..<n)) }
        let hx = hx!; hx.zero()
        for d in 0..<hx.shape[1] { hx.p[d * hx.strides[1]] = en.y.p[d * en.y.strides[1] + (n - 1) * en.y.strides[3]] }
        try await runBinds([hplan!])
        for (k, b) in rec { b.copy(from: en.recOut[k]!) }
        for (k, b) in conv { b.copy(from: en.convNew[k]!) }
        appendKV(en.kvNew, n: n)
        pos += n
        lastArg = argmax(ho["logits"]!, row: 0, pm: ho["pm"])
    }

    /// commit ids: p64 blocks when longer than 8, else chains through the tree entries. Returns argmax after the last id.
    func feed(_ ids: [Int]) async throws -> Int {
        let TP = pe.keys.max() ?? 0; var a = 0
        while a < ids.count {
            let r = ids.count - a
            if TP > 0 && r > 8 { let blk = Array(ids[a..<min(ids.count, a + TP)]); try await prefill(blk); a += blk.count }
            else { let blk = Array(ids[a..<min(ids.count, a + 8)]); try await run(blk.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: blk.count); a += blk.count }
        }
        return lastArg
    }
}

/// Every tree entry against t8 on the same tokens (chains / trees of depth <= 8), and p64 prefill against t8 chains.
func treeCheck(_ m: TreeModel, _ ids: [Int], log: ProbeLog) async throws -> [[String: Any]] {
    func cmp(_ a: [[Float]], _ b: [[Float]]) -> [String: Any] {
        var same = 0, md: Float = 0
        for (x, y) in zip(a, b) {
            if x.indices.max(by: { x[$0] < x[$1] }) == y.indices.max(by: { y[$0] < y[$1] }) { same += 1 }
            for i in 0..<x.count { md = max(md, abs(x[i] - y[i])) }
        }
        return ["argmax_same": "\(same)/\(a.count)", "max_abs_diff": r1(Double(md) * 1000) / 1000]
    }
    var res: [[String: Any]] = []
    let base = Array(ids[0..<8]), more = Array(ids[8...])
    m.reset(); try await m.run(base.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: 8, forceT: 8)
    let snap = m.snapshot()
    func seqLogits(_ toks: [Int]) async throws -> [[Float]] {          // t8 reference, exploration only
        m.restore(snap)
        let lg = try await m.run(toks.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: 0, forceT: 8)
        return (0..<toks.count).map { m.logitsRow(lg, row: $0) }
    }
    for T in m.Ts where T != 8 {
        var branches: [[Int]] = [], rows = 0, lens = [8, 6, 4, 7, 5, 3, 2]
        var li = 0
        while true { let L = min(lens[li % lens.count], T - rows, more.count); if L <= 0 { break }; branches.append(Array(more[0..<L])); rows += L; li += 1 }
        var nodes: [TNode] = [], rowIdx: [[Int]] = []
        for b in branches { var par = -1, r: [Int] = []; for t in b { nodes.append(TNode(tok: t, parent: par)); par = nodes.count - 1; r.append(par) }; rowIdx.append(r) }
        m.restore(snap)
        let lg = try await m.run(nodes, commit: 0, forceT: T)
        let tree = rowIdx.map { $0.map { m.logitsRow(lg, row: $0) } }
        var a: [[Float]] = [], b: [[Float]] = []
        for (br, tr) in zip(branches, tree) { a += tr; b += try await seqLogits(br) }
        var r = cmp(a, b); r["entry"] = "t\(T)"; r["rows"] = rows; r["branches"] = branches.map { $0.count }
        res.append(r); log.add(["stage": "check"].merging(r) { x, _ in x })
    }
    // commit path: t<T> commit chains of <= min(T,8) rows vs t8 chains, then one more t8 step from each state
    for T in m.Ts where T != 8 {
        let n = min(T, 8)
        m.reset(); var la: [[Float]] = []
        var a = 0; while a < ids.count - 1 { let blk = Array(ids[a..<min(ids.count - 1, a + n)]); let lg = try await m.run(blk.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: blk.count, forceT: T); la += (0..<blk.count).map { m.logitsRow(lg, row: $0) }; a += blk.count }
        let lgA = try await m.run([TNode(tok: ids.last!, parent: -1)], commit: 0, forceT: 8); la.append(m.logitsRow(lgA, row: 0))
        m.reset(); var lb: [[Float]] = []
        a = 0; while a < ids.count - 1 { let blk = Array(ids[a..<min(ids.count - 1, a + 8)]); let lg = try await m.run(blk.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: blk.count, forceT: 8); lb += (0..<blk.count).map { m.logitsRow(lg, row: $0) }; a += blk.count }
        let lgB = try await m.run([TNode(tok: ids.last!, parent: -1)], commit: 0, forceT: 8); lb.append(m.logitsRow(lgB, row: 0))
        var r = cmp(la, lb); r["entry"] = "t\(T) commit chains of \(n)"; res.append(r); log.add(["stage": "check"].merging(r) { x, _ in x })
    }
    if !m.pe.isEmpty {
        let body = Array(ids.dropLast())
        m.reset(); try await m.prefill(body); var la = [m.logitsRow(m.ho["logits"]!, row: 0)]
        let lgA = try await m.run([TNode(tok: ids.last!, parent: -1)], commit: 0, forceT: 8); la.append(m.logitsRow(lgA, row: 0))
        m.reset(); var a = 0, lastRow: [Float] = []
        while a < body.count { let blk = Array(body[a..<min(body.count, a + 8)]); let lg = try await m.run(blk.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: blk.count, forceT: 8); lastRow = m.logitsRow(lg, row: blk.count - 1); a += blk.count }
        var lb = [lastRow]
        let lgB = try await m.run([TNode(tok: ids.last!, parent: -1)], commit: 0, forceT: 8); lb.append(m.logitsRow(lgB, row: 0))
        var r = cmp(la, lb); r["entry"] = "p64 prefill (last row + next step)"; res.append(r); log.add(["stage": "check"].merging(r) { x, _ in x })
    }
    return res
}

