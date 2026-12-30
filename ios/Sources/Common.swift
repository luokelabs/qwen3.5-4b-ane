import CoreAI
import CoreML
import Foundation
import Darwin

nonisolated(unsafe) var appStateNow = "active"


// MARK: memory ---------------------------------------------------------------------------------------------------

func footprintMB() -> Double {
    var info = task_vm_info_data_t(); var n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1048576 : -1
}
func wiredMB() -> Double {
    var s = vm_statistics64_data_t(); var n = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &s) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &n) } }
    return kr == KERN_SUCCESS ? Double(s.wire_count) * Double(vm_kernel_page_size) / 1048576 : -1
}
func availMB() -> Int {
    #if os(iOS)
    return Int(Double(os_proc_available_memory()) / 1048576)
    #else
    return -1
    #endif
}
func peakMB() -> Double {
    var info = task_vm_info_data_t(); var n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
    return kr == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1048576 : -1
}
/// Process counters: CPU time (ms), task energy (mJ, as the kernel books it to this task), GPU time (ms).
struct Res {
    var cpuMs = 0.0, energyMJ = 0.0, gpuMs = 0.0, t = 0.0
    static func now() -> Res {
        var r = Res(); r.t = nowMs()
        var u = rusage(); getrusage(RUSAGE_SELF, &u)
        r.cpuMs = Double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000 + Double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1000
        var pi = task_power_info_v2_data_t(); var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &pi) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n) } }
        if kr == KERN_SUCCESS { r.energyMJ = Double(pi.task_energy) / 1e6; r.gpuMs = Double(pi.gpu_energy.task_gpu_utilisation) / 1e6 }
        return r
    }
    func since(_ a: Res) -> [String: Any] {
        let wall = t - a.t
        return ["wall_ms": r1(wall), "cpu_ms": r1(cpuMs - a.cpuMs), "cpu_cores": r1((cpuMs - a.cpuMs) / max(wall, 1) * 10) / 10,
                "task_energy_mj": r1(energyMJ - a.energyMJ), "task_power_w": r1((energyMJ - a.energyMJ) / max(wall, 1) * 100) / 100,
                "gpu_ms": r1(gpuMs - a.gpuMs)].merging(Battery.shared.stats(a.t, t)) { x, _ in x }
    }
}
func memSnap(_ tag: String) -> [String: Any] {
    ["tag": tag, "footprint_mb": Int(footprintMB()), "wired_mb": Int(wiredMB()), "peak_mb": Int(peakMB()), "avail_mb": availMB(),
     "thermal": ProcessInfo.processInfo.thermalState.rawValue]
}

func pct(_ a: [Double], _ q: Double) -> Double { let s = a.sorted(); return s.isEmpty ? 0 : s[min(s.count - 1, Int(Double(s.count) * q))] }
func r1(_ x: Double) -> Double { (x * 10).rounded() / 10 }

@MainActor final class ProbeLog: ObservableObject {
    @Published var lines: [String] = []
    nonisolated func add(_ obj: [String: Any]) {
        let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data()
        let s = String(decoding: data, as: UTF8.self)
        print("PROBE " + s); fflush(stdout)
        Task { @MainActor in self.lines.append(s) }
    }
}

func deviceModel() -> String {
    var u = utsname(); uname(&u)
    return withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}
