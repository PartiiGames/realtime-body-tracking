// Apple Vision 3D body pose (VNDetectHumanBodyPose3DRequest, macOS 14+ / iOS 17+) on video files or PNG frame folders.
// Headless: no window, no camera. Build: swiftc -O -swift-version 5 vision3d.swift -o vision3d
//   vision3d <video file | dir of f_*.png> <out.jsonl> [device: auto|cpu|gpu|ane] [max frames]
// Per frame (one JSON line): {"i","ms","n" (observations = people found),"people":[{"c17":{coco name:[x,y,z] camera-relative
// metres},"img":{coco name:[x,y] 0..1, top left},"h": body height m,"hm": height measured?,"rel":{coco name:[x,y,z]} root-relative}]}
// Prints the compute devices Vision offers per stage, which one is set, and ms p50/p90 at the end.
import AVFoundation
import CoreML
import Foundation
import ImageIO
import Vision

let args = CommandLine.arguments
guard args.count >= 3 else {
    FileHandle.standardError.write("usage: vision3d <video|png dir> <out.jsonl> [auto|cpu|gpu|ane] [max]\n".data(using: .utf8)!)
    exit(2)
}
let input = args[1], outPath = args[2]
let devName = args.count > 3 ? args[3] : "auto"
let maxFrames = args.count > 4 ? Int(args[4]) ?? 0 : 0

let joints: [(String, VNHumanBodyPose3DObservation.JointName)] = [
    ("left_shoulder", .leftShoulder), ("right_shoulder", .rightShoulder), ("left_elbow", .leftElbow), ("right_elbow", .rightElbow),
    ("left_wrist", .leftWrist), ("right_wrist", .rightWrist), ("left_hip", .leftHip), ("right_hip", .rightHip),
    ("left_knee", .leftKnee), ("right_knee", .rightKnee), ("left_ankle", .leftAnkle), ("right_ankle", .rightAnkle),
    ("top_head", .topHead), ("center_head", .centerHead), ("center_shoulder", .centerShoulder), ("spine", .spine), ("root", .root),
]

func makeRequest() -> VNDetectHumanBodyPose3DRequest {
    let r = VNDetectHumanBodyPose3DRequest()
    if let stages = try? r.supportedComputeStageDevices {
        for (stage, devs) in stages {
            print("DEVICES stage \(stage.rawValue): " + devs.map { String(describing: $0) }.joined(separator: " | "))
            if devName != "auto" {
                let pick = devs.first { d in
                    switch (devName, d) {
                    case ("cpu", .cpu): return true
                    case ("gpu", .gpu): return true
                    case ("ane", .neuralEngine): return true
                    default: return false
                    }
                }
                if let p = pick {
                    r.setComputeDevice(p, for: stage)
                    print("SET stage \(stage.rawValue) -> \(p)")
                } else {
                    print("SET stage \(stage.rawValue): no \(devName) device offered, left default")
                }
            }
        }
    } else {
        print("DEVICES: supportedComputeStageDevices failed")
    }
    return r
}

let request = makeRequest()
FileManager.default.createFile(atPath: outPath, contents: nil)
let out = FileHandle(forWritingAtPath: outPath)!
var ms: [Double] = []
var counts: [Int] = []
var idx = 0

func f3(_ m: simd_float4x4) -> String {
    let t = m.columns.3
    return String(format: "[%.5f,%.5f,%.5f]", t.x, t.y, t.z)
}

func run(_ handler: VNImageRequestHandler) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    var err: String? = nil
    do { try handler.perform([request]) } catch { err = "\(error)" }
    let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    let obs = request.results ?? []
    ms.append(dt)
    counts.append(obs.count)
    var people: [String] = []
    for o in obs {
        var c17: [String] = [], img: [String] = [], rel: [String] = []
        for (name, j) in joints {
            if let m = try? o.cameraRelativePosition(j) { c17.append("\"\(name)\":\(f3(m))") }
            if let p = try? o.recognizedPoint(j) { rel.append("\"\(name)\":\(f3(p.position))") }
            if let q = try? o.pointInImage(j) { img.append(String(format: "\"\(name)\":[%.5f,%.5f]", q.x, 1.0 - q.y)) }
        }
        let hm = o.heightEstimation == .measured
        people.append("{\"c17\":{\(c17.joined(separator: ","))},\"img\":{\(img.joined(separator: ","))},\"rel\":{\(rel.joined(separator: ","))},\"h\":\(String(format: "%.3f", o.bodyHeight)),\"hm\":\(hm)}")
    }
    var line = "{\"i\":\(idx),\"ms\":\(String(format: "%.2f", dt)),\"n\":\(obs.count),\"people\":[\(people.joined(separator: ","))]"
    if let e = err { line += ",\"err\":\"\(e.replacingOccurrences(of: "\"", with: "'"))\"" }
    line += "}\n"
    out.write(line.data(using: .utf8)!)
    idx += 1
    if idx % 100 == 0 { print("progress: \(idx) frames"); fflush(stdout) }
}

var isDir: ObjCBool = false
FileManager.default.fileExists(atPath: input, isDirectory: &isDir)
if isDir.boolValue {
    let files = try! FileManager.default.contentsOfDirectory(atPath: input).filter { $0.hasPrefix("f_") && $0.hasSuffix(".png") }.sorted()
    for f in files {
        if maxFrames > 0 && idx >= maxFrames { break }
        let url = URL(fileURLWithPath: input).appendingPathComponent(f)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            print("bad image \(f)"); exit(3)
        }
        autoreleasepool { run(VNImageRequestHandler(cgImage: img, options: [:])) }
    }
} else {
    let asset = AVURLAsset(url: URL(fileURLWithPath: input))
    let sem = DispatchSemaphore(value: 0)
    var track: AVAssetTrack? = nil
    Task { track = try? await asset.loadTracks(withMediaType: .video).first; sem.signal() }
    sem.wait()
    guard let tr = track, let reader = try? AVAssetReader(asset: asset) else { print("no video track"); exit(3) }
    let o = AVAssetReaderTrackOutput(track: tr, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
    reader.add(o)
    reader.startReading()
    while let sb = o.copyNextSampleBuffer() {
        if maxFrames > 0 && idx >= maxFrames { break }
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
        autoreleasepool { run(VNImageRequestHandler(cvPixelBuffer: pb, options: [:])) }
    }
}
try? out.close()
let s = ms.sorted()
func q(_ f: Double) -> Double { s.isEmpty ? 0 : s[Int(Double(s.count - 1) * f)] }
let found = counts.filter { $0 > 0 }.count
let maxPeople = counts.max() ?? 0
print(String(format: "VISION3D device %@ frames %d: ms p50 %.2f p90 %.2f first %.1f | frames with a person %d/%d | max people in a frame %d",
             devName, s.count, q(0.5), q(0.9), ms.first ?? 0, found, counts.count, maxPeople))
