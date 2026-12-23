import Foundation

/// Picks the food photo by sharpness as well as tilt. Restaurant light makes ARKit expose
/// long, so a frame that passes the motion gate can still be smeared: the 2026-12-01 beef
/// tartare scan was the most overhead frame and also the blurriest (sharpness 0.06 vs
/// 0.12-0.71 for the other field frames, measured offline on frame.jpg).
public enum FrameQuality {
  public struct Measure: Sendable, Equatable {
    /// Laplacian variance over luma variance in the center half of the frame: contrast-free,
    /// so it compares frames of one scene, not different scenes.
    public var sharpness: Double
    /// Mean luma of the center half, 0...255.
    public var meanLuma: Double
  }

  /// Below these the photo is flagged (and named items are less reliable). From the field
  /// frames so far; recalibrate as scans with these numbers in scan.json come in.
  public static let blurrySharpness = 0.08
  public static let dimLuma = 45.0
  public static let dimAmbientLumens = 250.0

  /// Center half of an 8-bit luma plane, every `stride`-th pixel.
  public static func measure(luma: UnsafePointer<UInt8>, widthPx w: Int, heightPx h: Int, bytesPerRow: Int,
                             stride: Int = 4) -> Measure {
    let xs = Array(Swift.stride(from: w / 4, to: 3 * w / 4, by: stride))
    let ys = Array(Swift.stride(from: h / 4, to: 3 * h / 4, by: stride))
    guard xs.count >= 3, ys.count >= 3 else { return Measure(sharpness: 0, meanLuma: 0) }
    func v(_ x: Int, _ y: Int) -> Double { Double(luma[ys[y] * bytesPerRow + xs[x]]) }
    var sum = 0.0, sum2 = 0.0, lap = 0.0, lap2 = 0.0, n = 0.0, m = 0.0
    for y in 0..<ys.count { for x in 0..<xs.count {
      let c = v(x, y); sum += c; sum2 += c * c; n += 1
      guard x > 0, y > 0, x + 1 < xs.count, y + 1 < ys.count else { continue }
      let l = 4 * c - v(x - 1, y) - v(x + 1, y) - v(x, y - 1) - v(x, y + 1)
      lap += l; lap2 += l * l; m += 1
    } }
    let mean = sum / n, variance = max(1, sum2 / n - mean * mean)
    let lapVariance = max(0, lap2 / m - (lap / m) * (lap / m))
    return Measure(sharpness: lapVariance / variance, meanLuma: mean)
  }

  /// Higher is better. Overhead still matters (sizes come from the projection), so a frame
  /// at 30° must be twice as sharp as one at 10° to win; past 45° it never does.
  public static func score(sharpness: Double, tiltDeg: Double) -> Double {
    guard tiltDeg < 45 else { return 0 }
    return sharpness * max(0, 1 - tiltDeg / 50)
  }
}
