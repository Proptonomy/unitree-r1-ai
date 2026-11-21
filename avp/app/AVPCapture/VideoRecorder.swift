import ARKit
@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import VisionEntitlementServices

/// One H.265 file, with a row per frame in <name>.frames.jsonl: the headset's clock, so frames line up with tracks.avp.
final class VideoFile: @unchecked Sendable {
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let framesHandle: FileHandle
    private let summaryURL: URL
    private let width: Int
    private let height: Int
    private var started = false
    private(set) var frames = 0
    private(set) var dropped = 0

    init(directory: URL, name: String, width: Int, height: Int) throws {
        self.width = width
        self.height = height
        summaryURL = directory.appending(path: "\(name).video.json")
        writer = try AVAssetWriter(outputURL: directory.appending(path: "\(name).mov"), fileType: .mov)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
        ])
        input.expectsMediaDataInRealTime = true
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        let rows = directory.appending(path: "\(name).frames.jsonl")
        FileManager.default.createFile(atPath: rows.path, contents: nil)
        framesHandle = try FileHandle(forWritingTo: rows)
    }

    func append(_ pixels: CVPixelBuffer, time: Double, extra: [String: Any]) {
        let pts = CMTime(seconds: time, preferredTimescale: 1_000_000_000)
        if !started {
            guard writer.startWriting() else { dropped += 1; return }
            writer.startSession(atSourceTime: pts)
            started = true
        }
        guard input.isReadyForMoreMediaData, adaptor.append(pixels, withPresentationTime: pts) else {
            dropped += 1
            return
        }
        var row = extra
        row["t"] = time
        row["i"] = frames
        frames += 1
        if var line = try? JSONSerialization.data(withJSONObject: row) {
            line.append(0x0A)
            try? framesHandle.write(contentsOf: line)
        }
    }

    func finish() async {
        try? framesHandle.close()
        if started {
            input.markAsFinished()
            await writer.finishWriting()
        }
        var summary: [String: Any] = ["schema": "avpcapture.video.v1", "frames": frames, "dropped": dropped,
                                      "width": width, "height": height, "writer_status": writer.status.rawValue,
                                      "completed": started && writer.status == .completed]
        if let error = writer.error { summary["error"] = error.localizedDescription }
        if let data = try? JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys, .prettyPrinted]) {
            try? data.write(to: summaryURL, options: .atomic)
        }
    }
}

/// The headset's own cameras: needs the enterprise licence and entitlement (avp/enterprise-request.md). Without them
/// `isSupported` says no and this does nothing. NOT YET RUN ON A HEADSET: no licence so far.
final class MainCamera: @unchecked Sendable {
    private let session = ARKitSession()
    private let provider = CameraFrameProvider()
    private var left: VideoFile?
    private var right: VideoFile?
    private var loop: Task<Void, Never>?
    private let lock = NSLock()

    static var licensed: Bool {
        EnterpriseLicenseDetails.shared.licenseStatus == .valid && EnterpriseLicenseDetails.shared.isApproved(for: .mainCameraAccess)
    }
    static var available: Bool { licensed && CameraFrameProvider.isSupported }

    func start(directory: URL, note: @escaping @Sendable (String) -> Void) {
        guard Self.available else { return }
        loop = Task { [self] in
            let auth = await session.requestAuthorization(for: [.cameraAccess])
            guard auth[.cameraAccess] == .allowed else { note("Camera permission denied"); return }
            do { try await session.run([provider]) } catch { note("Camera failed: \(error)"); return }
            let formats = CameraVideoFormat.supportedVideoFormats(for: .main, cameraPositions: [.left, .right])
                .filter { $0.cameraRectification == .mono }
            // the larger of the two sizes: the Mac can scale down afterwards, it cannot scale up
            guard let format = (formats.isEmpty ? CameraVideoFormat.supportedVideoFormats(for: .main, cameraPositions: [.left, .right]) : formats)
                .max(by: { $0.frameSize.height < $1.frameSize.height }),
                  let updates = provider.cameraFrameUpdates(for: format) else {
                note("No camera format")
                return
            }
            let w = Int(format.frameSize.width), h = Int(format.frameSize.height)
            do {
                let l = try VideoFile(directory: directory, name: "cam_left", width: w, height: h)
                let r = try VideoFile(directory: directory, name: "cam_right", width: w, height: h)
                lock.withLock { left = l; right = r }
                note("Main camera \(w)x\(h)")
                for await frame in updates {
                    if Task.isCancelled { break }
                    for (pos, file) in [(CameraFrameProvider.CameraPosition.left, l), (.right, r)] {
                        guard let s = frame.sample(for: pos) else { continue }
                        let k = s.parameters.intrinsics, e = s.parameters.extrinsics
                        let extra: [String: Any] = [
                            "mid_exposure": s.parameters.midExposureTimestamp,
                            "camera_position": pos == .left ? "left" : "right", "width": w, "height": h,
                            "rectification": String(describing: format.cameraRectification),
                            "matrix_layout": "column_major", "calibration_source": "ARKit.CameraFrame.Sample.Parameters",
                            "fx": k.columns.0.x, "fy": k.columns.1.y, "cx": k.columns.2.x, "cy": k.columns.2.y,
                            "intrinsics": [k.columns.0, k.columns.1, k.columns.2].flatMap { [$0.x, $0.y, $0.z] },
                            "extrinsics": [e.columns.0, e.columns.1, e.columns.2, e.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] },
                        ]
                        s.buffer.withUnsafeBuffer { px in
                            file.append(px, time: s.parameters.captureTimestamp, extra: extra)
                        }
                    }
                }
            } catch { note("Camera file: \(error)") }
        }
    }

    func stop() async {
        loop?.cancel()
        session.stop()
        _ = await loop?.value
        let (l, r) = lock.withLock { (left, right) }
        await l?.finish()
        await r?.finish()
    }
}

/// A USB camera through the Developer Strap: no licence needed. NOT YET RUN ON A HEADSET: no strap so far.
final class StrapCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let capture = AVCaptureSession()
    private let queue = DispatchQueue(label: "avp.uvc")
    private let output = AVCaptureVideoDataOutput()
    private var file: VideoFile?
    private var directory: URL?

    static var device: AVCaptureDevice? {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices.first
    }

    func start(directory: URL, note: @escaping @Sendable (String) -> Void) {
        guard let device = Self.device else { return }
        self.directory = directory
        Task {
            guard await AVCaptureDevice.requestAccess(for: .video) else { note("USB camera permission denied"); return }
            queue.async { [self] in
                capture.beginConfiguration()
                output.alwaysDiscardsLateVideoFrames = false
                output.setSampleBufferDelegate(self, queue: queue)
                if capture.canAddOutput(output) { capture.addOutput(output) }
                if let input = try? AVCaptureDeviceInput(device: device), capture.canAddInput(input) { capture.addInput(input) }
                capture.commitConfiguration()
                capture.startRunning()
                note("USB camera: \(device.localizedName)")
            }
        }
    }

    func captureOutput(_ o: AVCaptureOutput, didOutput sample: CMSampleBuffer, from c: AVCaptureConnection) {
        guard let pixels = sample.imageBuffer, let directory else { return }
        if file == nil {
            file = try? VideoFile(directory: directory, name: "cam_usb", width: CVPixelBufferGetWidth(pixels), height: CVPixelBufferGetHeight(pixels))
        }
        file?.append(pixels, time: sample.presentationTimeStamp.seconds, extra: [:])
    }

    func stop() async {
        capture.stopRunning()
        await file?.finish()
    }
}
