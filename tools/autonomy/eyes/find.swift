// Pictures in from look.py (4 bytes length, JPEG, two times of the robot's clock: asked, answered), one line of JSON out per picture: the people and faces in it. Apple's Vision, on this Mac only.
// Build: swiftc -O find.swift -o find     Run: stream.sh
// The files carry the time the picture was TAKEN, in this Mac's time, not the time it got here.
import Foundation
import Vision
import ImageIO
import UniformTypeIdentifiers
let input = FileHandle.standardInput
func take(_ n: Int) -> Data? { var d = Data(); while d.count < n { let p = input.readData(ofLength: n - d.count); if p.isEmpty { return nil }; d.append(p) }; return d }
let keep = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : nil
var ahead = Double.infinity   // this Mac's clock minus the robot's: the quickest picture had the shortest way; creeps up a little so that it can follow a drifting clock
func stamp(_ d: Data, _ at: Int) -> Double { Double(bitPattern: d.subdata(in: d.startIndex + at ..< d.startIndex + at + 8).reduce(UInt64(0)) { $0 << 8 | UInt64($1) }) }
while let head = take(4) {
  let n = head.reduce(0) { $0 << 8 | Int($1) }
  guard n > 0, n < 5_000_000, var jpg = take(n) else { break }
  while input.availableNewer(), let h = take(4), let j = take(h.reduce(0) { $0 << 8 | Int($1) }) { jpg = j }   // fell behind: only the newest counts
  guard jpg.count > 1000 else { continue }
  let come = Date().timeIntervalSince1970, asked = stamp(jpg, jpg.count - 16), answered = stamp(jpg, jpg.count - 8); jpg = Data(jpg.dropLast(16))
  guard jpg.suffix(2) == Data([0xff, 0xd9]) else { continue }
  ahead = abs(come - answered - ahead) > 5 ? come - answered : min(ahead + 0.0002, come - answered); let taken = asked + ahead, when = Date(timeIntervalSince1970: taken)
  func save(_ d: Data, _ path: String) { let part = path + ".part"; guard (try? d.write(to: URL(fileURLWithPath: part))) != nil else { return }; try? FileManager.default.setAttributes([.modificationDate: when], ofItemAtPath: part); rename(part, path) }
  let t = Date(), people = VNDetectHumanRectanglesRequest(), faces = VNDetectFaceRectanglesRequest(); people.upperBodyOnly = true
  do { try VNImageRequestHandler(data: jpg, options: [:]).perform([people, faces]) } catch { continue }
  func box(_ o: VNDetectedObjectObservation) -> [Double] { let b = o.boundingBox; return [b.minX, 1 - b.maxY, b.maxX, 1 - b.minY, Double(o.confidence)].map { ($0 * 1000).rounded() / 1000 } }
  let out: [String: Any] = ["at": taken, "late": ((Date().timeIntervalSince1970 - taken) * 1000).rounded(), "answer": ((answered - asked) * 1000).rounded(), "way": ((come - answered - ahead) * 1000).rounded(), "ms": Int(Date().timeIntervalSince(t) * 1000), "people": (people.results ?? []).map(box), "faces": (faces.results ?? []).map(box)]
  if let keep {
    save(jpg, keep)
    // a small copy for the quick mind, which looks at it before every answer
    if let s = CGImageSourceCreateWithData(jpg as CFData, nil), let c = CGImageSourceCreateThumbnailAtIndex(s, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 640] as CFDictionary) {
      let d = NSMutableData(); if let w = CGImageDestinationCreateWithData(d, UTType.jpeg.identifier as CFString, 1, nil) { CGImageDestinationAddImage(w, c, [kCGImageDestinationLossyCompressionQuality: 0.5] as CFDictionary); if CGImageDestinationFinalize(w) { save(d as Data, keep + ".small") } }
    }
  }
  // film with my own eyes: while a file REC next to the newest picture names a folder, every picture is saved there too
  if let keep, let to = try? String(contentsOfFile: (keep as NSString).deletingLastPathComponent + "/REC", encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines), !to.isEmpty { try? jpg.write(to: URL(fileURLWithPath: "\(to)/\(Int(taken * 1000)).jpg")) }
  FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]) + Data([10]))
}
extension FileHandle { func availableNewer() -> Bool { var p = pollfd(fd: fileDescriptor, events: Int16(POLLIN), revents: 0); var c: Int32 = 0; return poll(&p, 1, 0) > 0 && ioctl(fileDescriptor, 0x4004667f, &c) == 0 && c > 20_000 } }
