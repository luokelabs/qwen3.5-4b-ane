// Background test helper: with --keepalive the app plays silence through a .playback audio session (UIBackgroundModes
// audio), so iOS keeps it running when the screen locks, the way a voice-input app with an active audio session runs.
// App state (active / background) is tracked for the probe's sustain rows.
import AVFoundation
import UIKit

enum KeepAlive {
    static var engine: AVAudioEngine?
    static func start() {
        let s = AVAudioSession.sharedInstance()
        try? s.setCategory(.playback, options: [.mixWithOthers]); try? s.setActive(true)
        let e = AVAudioEngine(), p = AVAudioPlayerNode()
        let fmt = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1)!
        let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: 44100)!; buf.frameLength = 44100   // 1 s of zeros
        e.attach(p); e.connect(p, to: e.mainMixerNode, format: fmt)
        try? e.start(); p.scheduleBuffer(buf, at: nil, options: .loops); p.play()
        engine = e
    }
    static func trackState() {
        let nc = NotificationCenter.default
        nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil) { _ in appStateNow = "background" }
        nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: nil) { _ in appStateNow = "foreground" }
        nc.addObserver(forName: UIApplication.protectedDataWillBecomeUnavailableNotification, object: nil, queue: nil) { _ in appStateNow = "locked" }
        nc.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: nil) { _ in appStateNow = "active" }
    }
}
