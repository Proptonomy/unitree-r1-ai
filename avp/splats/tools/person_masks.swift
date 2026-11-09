// White where training may look, black on people (widened): people walking through a scan otherwise train into ghosts.
//   swiftc -O avp/splats/tools/person_masks.swift -o /tmp/person_masks && /tmp/person_masks DATA/images DATA/masks
// Apple's Vision framework, on the Mac. The phone's frames are the sensor's landscape image, so each is looked at both ways up, since a person standing upright in the room
// lies on their side in the frame. Prints the share of each frame masked over 0.5 %.
import AppKit
import CoreImage
import Foundation
import Vision

let args = CommandLine.arguments
let input = URL(fileURLWithPath: args[1]), output = URL(fileURLWithPath: args[2])
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let files = try FileManager.default.contentsOfDirectory(at: input, includingPropertiesForKeys: nil).filter { $0.pathExtension == "jpg" }.sorted { $0.path < $1.path }
let ci = CIContext()
let lock = NSLock()
var masked = 0
DispatchQueue.concurrentPerform(iterations: files.count) { i in
    autoreleasepool {
        let file = files[i]
        guard let image = CIImage(contentsOf: file) else { return }
        let w = Int(image.extent.width), h = Int(image.extent.height)
        var mask = CIImage(color: .black).cropped(to: image.extent)
        for orientation in [CGImagePropertyOrientation.right, .left] {
            let request = VNGeneratePersonSegmentationRequest()
            request.qualityLevel = .accurate
            request.outputPixelFormat = kCVPixelFormatType_OneComponent8
            let handler = VNImageRequestHandler(ciImage: image, orientation: orientation)
            try? handler.perform([request])
            guard let pixels = request.results?.first?.pixelBuffer else { continue }
            // back to the stored frame: undo the orientation, stretch to the image's size
            var m = CIImage(cvPixelBuffer: pixels).oriented(orientation == .right ? .left : .right)
            m = m.transformed(by: CGAffineTransform(translationX: -m.extent.minX, y: -m.extent.minY))
            m = m.transformed(by: CGAffineTransform(scaleX: CGFloat(w) / m.extent.width, y: CGFloat(h) / m.extent.height))
            mask = m.applyingFilter("CILightenBlendMode", parameters: [kCIInputBackgroundImageKey: mask]).cropped(to: image.extent)
        }
        // threshold low and widen by about 1.5 % of the frame: the edge of a person is what ghosts
        let wide = mask.applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: max(6, w / 64)]).cropped(to: image.extent)
        let hard = wide.applyingFilter("CIColorThreshold", parameters: ["inputThreshold": 0.25])
        let keep = hard.applyingFilter("CIColorInvert")
        var bytes = [UInt8](repeating: 0, count: w * h)
        ci.render(keep, toBitmap: &bytes, rowBytes: w, bounds: image.extent, format: .L8, colorSpace: nil)
        let off = bytes.reduce(0) { $0 + ($1 < 128 ? 1 : 0) }
        let dst = output.appendingPathComponent(file.deletingPathExtension().lastPathComponent + ".png")
        let cg = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!.makeImage()!
        let rep = NSBitmapImageRep(cgImage: cg)
        try? rep.representation(using: .png, properties: [:])?.write(to: dst)
        if Double(off) > 0.005 * Double(w * h) {
            lock.lock(); masked += 1; print(file.lastPathComponent, String(format: "%.1f %%", 100 * Double(off) / Double(w * h))); lock.unlock()
        }
    }
}
print("\(masked) of \(files.count) frames have people masked")
