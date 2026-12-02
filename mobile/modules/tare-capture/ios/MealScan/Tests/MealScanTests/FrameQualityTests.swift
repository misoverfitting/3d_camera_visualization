import XCTest
@testable import MealScan

final class FrameQualityTests: XCTestCase {
  /// A checkerboard of 6 px squares, optionally box-blurred horizontally (motion smear).
  private func frame(blur: Int, gain: Double = 1) -> [UInt8] {
    let w = 320, h = 240
    var base = [Double](repeating: 0, count: w * h)
    for y in 0..<h { for x in 0..<w { base[y * w + x] = ((x / 6 + y / 6) % 2 == 0 ? 60 : 180) * gain } }
    guard blur > 0 else { return base.map { UInt8(min(255, $0)) } }
    var out = [UInt8](repeating: 0, count: w * h)
    for y in 0..<h { for x in 0..<w {
      var s = 0.0, c = 0.0
      for k in -blur...blur where x + k >= 0 && x + k < w { s += base[y * w + x + k]; c += 1 }
      out[y * w + x] = UInt8(min(255, s / c))
    } }
    return out
  }

  private func measure(_ pixels: [UInt8]) -> FrameQuality.Measure {
    pixels.withUnsafeBufferPointer { FrameQuality.measure(luma: $0.baseAddress!, widthPx: 320, heightPx: 240, bytesPerRow: 320, stride: 1) }
  }

  func testBlurLowersSharpness() {
    let sharp = measure(frame(blur: 0)), smeared = measure(frame(blur: 4))
    XCTAssertGreaterThan(sharp.sharpness, 1.5 * smeared.sharpness)  // Smear along x only; edges along x stay sharp.
    XCTAssertEqual(sharp.meanLuma, 120, accuracy: 5)
  }

  func testSharpnessIgnoresExposure() {
    let bright = measure(frame(blur: 1)), dim = measure(frame(blur: 1, gain: 0.4))
    XCTAssertEqual(dim.sharpness, bright.sharpness, accuracy: 0.1 * bright.sharpness)
    XCTAssertLessThan(dim.meanLuma, 0.5 * bright.meanLuma)
  }

  func testScoreTradesTiltForSharpness() {
    XCTAssertEqual(FrameQuality.score(sharpness: 1, tiltDeg: 50), 0)
    XCTAssertGreaterThan(FrameQuality.score(sharpness: 0.3, tiltDeg: 30), FrameQuality.score(sharpness: 0.1, tiltDeg: 5))
    XCTAssertLessThan(FrameQuality.score(sharpness: 0.15, tiltDeg: 30), FrameQuality.score(sharpness: 0.1, tiltDeg: 5))
  }
}
