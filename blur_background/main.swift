// blur_background: blurs everything but the people in a video, so a demo
// video doesn't show the room behind you.
//
// For each frame, Apple's Vision framework finds the people (person
// segmentation, the same kind the Mac uses for its Portrait video effect),
// and Core Image blurs everything else. The sound is copied unchanged.
//
// Usage:
//   blur_background INPUT OUTPUT [--region X Y W H] [--keep X Y W H]... [--feather SIGMA]
//                   [--keep-mask PNG] [--grow PX] [--soften SIGMA] [--smooth WEIGHT] [--blur SIGMA]
//
//   --region  blur only inside this rectangle (pixels, from the top left),
//             such as the camera's corner of a finished demo video
//   --keep    leave this rectangle sharp, such as a label or a robot (repeatable)
//   --feather soften the edges of the --keep rectangles by this many pixels
//             (default 0: hard edges), so a kept area blends into the blur
//   --keep-mask  a grayscale picture the size of the region: white stays sharp, black is
//             blurred, grey in between. A soft shape around where someone sits and works
//             keeps them steady and whole, however the person mask flickers.
//   --grow    widen the person mask by this many pixels (default 0)
//   --soften  blur the person mask's edge by this many pixels (default 2)
//   --smooth  steady the person mask over time: each frame counts this much (0 to 1,
//             default 1: no smoothing), and the mask never shrinks below the new frame's
//   --blur    blur strength in pixels (default: 3% of the region's width)

import AVFoundation
import CoreImage
import Foundation
import Vision

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("blur_background: \(message)\n".utf8))
    exit(1)
}

// MARK: - Arguments

var arguments = Array(CommandLine.arguments.dropFirst())
guard arguments.count >= 2 else {
    print("Usage: blur_background INPUT OUTPUT [--region X Y W H] [--keep X Y W H]... [--feather SIGMA] [--keep-mask PNG] [--grow PX] [--soften SIGMA] [--smooth WEIGHT] [--blur SIGMA]")
    exit(2)
}
let inputURL = URL(fileURLWithPath: arguments.removeFirst())
let outputURL = URL(fileURLWithPath: arguments.removeFirst())
var regionArgument: CGRect?
var keepArguments: [CGRect] = []
var blurArgument: Double?
var featherArgument = 0.0
var keepMaskArgument: URL?
var growArgument = 0.0
var softenArgument = 2.0
var smoothArgument = 1.0

func rectangle(_ values: ArraySlice<String>) -> CGRect {
    let numbers = values.compactMap(Double.init)
    guard numbers.count == 4 else { fail("a rectangle needs four numbers: X Y W H") }
    return CGRect(x: numbers[0], y: numbers[1], width: numbers[2], height: numbers[3])
}

var i = 0
while i < arguments.count {
    switch arguments[i] {
    case "--region" where i + 4 < arguments.count:
        regionArgument = rectangle(arguments[(i + 1)...(i + 4)])
        i += 5
    case "--keep" where i + 4 < arguments.count:
        keepArguments.append(rectangle(arguments[(i + 1)...(i + 4)]))
        i += 5
    case "--feather" where i + 1 < arguments.count:
        guard let value = Double(arguments[i + 1]) else { fail("--feather needs a number") }
        featherArgument = value
        i += 2
    case "--keep-mask" where i + 1 < arguments.count:
        keepMaskArgument = URL(fileURLWithPath: arguments[i + 1])
        i += 2
    case "--grow" where i + 1 < arguments.count, "--soften" where i + 1 < arguments.count,
         "--smooth" where i + 1 < arguments.count:
        guard let value = Double(arguments[i + 1]) else { fail("\(arguments[i]) needs a number") }
        switch arguments[i] {
        case "--grow": growArgument = value
        case "--soften": softenArgument = value
        default: smoothArgument = min(max(value, 0.01), 1)
        }
        i += 2
    case "--blur" where i + 1 < arguments.count:
        guard let value = Double(arguments[i + 1]) else { fail("--blur needs a number") }
        blurArgument = value
        i += 2
    default:
        fail("unknown or incomplete option \(arguments[i])")
    }
}

// MARK: - Reading and writing

let asset = AVURLAsset(url: inputURL)
guard let videoTrack = try? await asset.loadTracks(withMediaType: .video).first else {
    fail("no video in \(inputURL.path)")
}
let audioTrack = try? await asset.loadTracks(withMediaType: .audio).first
let naturalSize = try await videoTrack.load(.naturalSize)
let frameRate = try await videoTrack.load(.nominalFrameRate)
let width = Int(naturalSize.width), height = Int(naturalSize.height)

let reader = try AVAssetReader(asset: asset)
let videoOutput = AVAssetReaderTrackOutput(
    track: videoTrack, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
videoOutput.alwaysCopiesSampleData = false
reader.add(videoOutput)
var audioOutput: AVAssetReaderTrackOutput?
if let audioTrack {
    let output = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)  // compressed, copied as is
    reader.add(output)
    audioOutput = output
}

try? FileManager.default.removeItem(at: outputURL)
let writer = try AVAssetWriter(outputURL: outputURL, fileType: outputURL.pathExtension.lowercased() == "mov" ? .mov : .mp4)
// About the bit rate the demo recorder uses: 10 Mbit/s for 1920 x 720 at 30 a second.
let bitRate = Int(Double(width * height) * Double(max(frameRate, 30)) * 0.24)
let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: bitRate],
])
videoInput.expectsMediaDataInRealTime = false
videoInput.transform = try await videoTrack.load(.preferredTransform)
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoInput, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
])
writer.add(videoInput)
var audioInput: AVAssetWriterInput?
if let audioTrack {
    let hint = try await audioTrack.load(.formatDescriptions).first
    let input = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: hint)
    input.expectsMediaDataInRealTime = false
    writer.add(input)
    audioInput = input
}

// MARK: - Blurring one frame

// No color management, so the parts left alone come out exactly as they went in.
let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull(), .cacheIntermediates: false])
let sequence = VNSequenceRequestHandler()  // keeps the mask steady from frame to frame
let request = VNGeneratePersonSegmentationRequest()
request.qualityLevel = .accurate
request.outputPixelFormat = kCVPixelFormatType_OneComponent8

// Rectangles in Core Image's coordinates, which start at the bottom left.
func flipped(_ r: CGRect) -> CGRect { CGRect(x: r.minX, y: CGFloat(height) - r.maxY, width: r.width, height: r.height) }
let region = flipped(regionArgument ?? CGRect(x: 0, y: 0, width: width, height: height))
    .intersection(CGRect(x: 0, y: 0, width: width, height: height))
guard !region.isEmpty else { fail("the region is outside the video") }
let keep = keepArguments.map { flipped($0).intersection(region).offsetBy(dx: -region.minX, dy: -region.minY) }
let sigma = blurArgument ?? Double(region.width) * 0.03
let toLocal = CGAffineTransform(translationX: -region.minX, y: -region.minY)
let toFrame = CGAffineTransform(translationX: region.minX, y: region.minY)

// Person segmentation sometimes loses part or all of a person for a few frames, for
// example while a hand covers the face. A sudden drop in the mask's area, against its
// recent average, counts as such a dropout: the last good mask is added back in, for at
// most 1.5 seconds, so a person who really leaves isn't kept sharp for long.
var typicalCoverage: Double?
var lastGoodMask: CIImage?
var heldFrames = 0, framesHeld = 0
let maxHeldFrames = Int(Double(max(frameRate, 1)) * 1.5)

func coverage(_ mask: CIImage) -> Double {
    let average = mask.applyingFilter("CIAreaAverage", parameters: [kCIInputExtentKey: CIVector(cgRect: mask.extent)])
    var pixel = [UInt8](repeating: 0, count: 4)
    context.render(average, toBitmap: &pixel, rowBytes: 4, bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                   format: .RGBA8, colorSpace: nil)
    return Double(pixel[0]) / 255
}

func steadied(_ mask: CIImage) -> CIImage {
    let area = coverage(mask)
    if let typical = typicalCoverage, area < typical * 0.85, let held = lastGoodMask, heldFrames < maxHeldFrames {
        heldFrames += 1
        framesHeld += 1
        return held.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: mask])
    }
    heldFrames = 0
    typicalCoverage = typicalCoverage.map { $0 * 0.9 + area * 0.1 } ?? area
    if let image = context.createCGImage(mask, from: mask.extent) {
        lastGoodMask = CIImage(cgImage: image)  // a copy: Vision reuses its buffers
    }
    return mask
}

// The --keep-mask picture, stretched over the region.
let staticMask: CIImage? = {
    guard let url = keepMaskArgument else { return nil }
    guard let image = CIImage(contentsOf: url, options: [.colorSpace: NSNull()]) else { fail("can't read \(url.path)") }
    return image.transformed(by: CGAffineTransform(scaleX: region.width / image.extent.width,
                                                   y: region.height / image.extent.height))
}()

// --smooth: a running average of the person mask, so its edge doesn't flicker. The
// present frame's mask still counts in full, so a moving hand is never left behind.
var averageMask: CIImage?

func smoothedOverTime(_ mask: CIImage) -> CIImage {
    guard smoothArgument < 1 else { return mask }
    let average = averageMask.map {
        $0.applyingFilter("CIDissolveTransition", parameters: [kCIInputTargetImageKey: mask, kCIInputTimeKey: smoothArgument])
    } ?? mask
    if let image = context.createCGImage(average, from: mask.extent) {
        averageMask = CIImage(cgImage: image)
    }
    return average.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: mask])
}

func blurBackground(_ pixels: CVPixelBuffer) -> CVPixelBuffer? {
    let frame = CIImage(cvPixelBuffer: pixels, options: [.colorSpace: NSNull()])
    let local = frame.cropped(to: region).transformed(by: toLocal)  // the region, moved to the origin
    do {
        try sequence.perform([request], on: local)
    } catch {
        return nil
    }
    guard let maskPixels = request.results?.first?.pixelBuffer else { return nil }
    var mask = CIImage(cvPixelBuffer: maskPixels, options: [.colorSpace: NSNull()])
    mask = mask.transformed(by: CGAffineTransform(scaleX: local.extent.width / mask.extent.width,
                                                  y: local.extent.height / mask.extent.height))
    if growArgument > 0 {
        mask = mask.applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: growArgument])
            .cropped(to: local.extent)
    }
    // Soften the mask's edge, so the outline doesn't look cut out.
    mask = mask.clampedToExtent().applyingGaussianBlur(sigma: softenArgument).cropped(to: local.extent)
    mask = steadied(mask)
    mask = smoothedOverTime(mask)
    if let staticMask {
        mask = staticMask.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: mask])
    }
    if !keep.isEmpty {
        var kept = CIImage(color: .black).cropped(to: local.extent)
        for rect in keep {
            kept = CIImage(color: .white).cropped(to: rect).composited(over: kept)
        }
        if featherArgument > 0 {
            kept = kept.clampedToExtent().applyingGaussianBlur(sigma: featherArgument).cropped(to: local.extent)
        }
        // Sharp wherever either the person mask or a kept area says so.
        mask = kept.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: mask])
    }
    let blurred = local.clampedToExtent().applyingGaussianBlur(sigma: sigma).cropped(to: local.extent)
    let blended = local.applyingFilter("CIBlendWithMask", parameters: [
        kCIInputBackgroundImageKey: blurred,
        kCIInputMaskImageKey: mask,
    ])
    let result = blended.transformed(by: toFrame).composited(over: frame)
    guard let pool = adaptor.pixelBufferPool else { return nil }
    var output: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, pool, &output)
    guard let output else { return nil }
    context.render(result, to: output, bounds: frame.extent, colorSpace: nil)
    return output
}

// MARK: - Run

guard reader.startReading() else { fail("couldn't read \(inputURL.path): \(reader.error?.localizedDescription ?? "")") }
guard writer.startWriting() else { fail("couldn't write \(outputURL.path): \(writer.error?.localizedDescription ?? "")") }
writer.startSession(atSourceTime: .zero)

let group = DispatchGroup()
let started = Date()
var frames = 0, unchanged = 0

group.enter()
var videoDone = false
videoInput.requestMediaDataWhenReady(on: DispatchQueue(label: "video")) {
    while videoInput.isReadyForMoreMediaData && !videoDone {
        guard let sample = videoOutput.copyNextSampleBuffer() else {
            videoDone = true
            videoInput.markAsFinished()
            group.leave()
            return
        }
        guard let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        let output = blurBackground(pixels)
        if output == nil { unchanged += 1 }
        adaptor.append(output ?? pixels, withPresentationTime: time)
        frames += 1
    }
}

if let audioInput, let audioOutput {
    group.enter()
    var audioDone = false
    audioInput.requestMediaDataWhenReady(on: DispatchQueue(label: "audio")) {
        while audioInput.isReadyForMoreMediaData && !audioDone {
            guard let sample = audioOutput.copyNextSampleBuffer() else {
                audioDone = true
                audioInput.markAsFinished()
                group.leave()
                return
            }
            audioInput.append(sample)
        }
    }
}

group.wait()
await writer.finishWriting()
if writer.status != .completed {
    fail("writing failed: \(writer.error?.localizedDescription ?? "unknown error")")
}
let seconds = Date().timeIntervalSince(started)
print(String(format: "Blurred the background in %d frames in %.1f s%@.", frames, seconds,
             unchanged > 0 ? " (\(unchanged) frames left as they were: no mask)" : ""))
if framesHeld > 0 {
    print("The person mask dropped out in \(framesHeld) frames; the last good mask filled in.")
}
