import Foundation
import simd

public enum ContainerType: String, Codable, Sendable { case plate, bowl, other }
public enum ContainerShape: String, Codable, Sendable { case round, polygon }
public enum SizingMethod: String, Codable, Sendable { case twoView, singleView, orbitEdges }

/// Rim keypoints detected in one keyframe (tare_impl.md §6.4): pixels on the outer
/// rim, each with a weight in 0...1 from predicted visibility/uncertainty. Keypoints
/// need not correspond across views.
public struct RimObservation: Sendable {
  public var keyframe: Keyframe
  public var keypointsPx: [SIMD2<Double>]
  public var weights: [Double]

  public init(keyframe: Keyframe, keypointsPx: [SIMD2<Double>], weights: [Double]? = nil) {
    precondition(weights == nil || weights!.count == keypointsPx.count)
    self.keyframe = keyframe; self.keypointsPx = keypointsPx
    self.weights = weights ?? Array(repeating: 1, count: keypointsPx.count)
  }
}

/// A rim outline that need not be round: a superellipse in the rim plane,
/// |x/halfLength|^n + |y/halfWidth|^n = 1 in axes turned `rotationRad` from the table
/// plane's x axis (toward its z axis). n = 2 is a circle or ellipse; larger n gives
/// squarer corners (a square plate with rounded corners is n of about 4 to 10).
/// Star-shaped about its center, so scaling a polar radius scales the whole outline.
///
/// The rim need not be level: plates with curved-up sides have a higher rim along those
/// sides. The rim's height above `RimEstimate.heightM` at an outline point (x, y) in the
/// outline's axes is riseAlongLength·|x/halfLength|^p + riseAlongWidth·|y/halfWidth|^p,
/// so riseAlongWidth raises the two long sides and riseAlongLength the two ends.
///
/// Free-form outlines (any shape that is star-shaped about its center: baskets, boards,
/// rounded triangles, plates with straight sides and round corners) set `radiiM`, the
/// distance from the center at equally spaced table-plane angles from 0, and `risesM`, the
/// rim's height above `RimEstimate.heightM` at the same angles. Both are interpolated
/// smoothly between angles; the superellipse parameters then only describe its extent.
public struct RimOutline: Sendable, Equatable {
  public var halfLengthM: Double
  public var halfWidthM: Double
  public var rotationRad: Double
  public var exponent: Double
  public var riseAlongLengthM: Double
  public var riseAlongWidthM: Double
  public var riseExponent: Double
  /// Free-form outline (see above); nil for a superellipse.
  public var radiiM: [Double]? = nil
  public var risesM: [Double]? = nil

  public init(halfLengthM: Double, halfWidthM: Double, rotationRad: Double, exponent: Double,
              riseAlongLengthM: Double = 0, riseAlongWidthM: Double = 0, riseExponent: Double = 4) {
    self.halfLengthM = halfLengthM; self.halfWidthM = halfWidthM; self.rotationRad = rotationRad; self.exponent = exponent
    self.riseAlongLengthM = riseAlongLengthM; self.riseAlongWidthM = riseAlongWidthM; self.riseExponent = riseExponent
  }

  /// A free-form outline. Its length and width are its extent along and across its principal
  /// axis; `riseExponent` sets how the rim's rise fades toward the center.
  public init(radiiM: [Double], risesM: [Double]? = nil, riseExponent: Double = 4) {
    precondition(radiiM.count >= 8 && (risesM == nil || risesM!.count == radiiM.count))
    self.init(halfLengthM: 0, halfWidthM: 0, rotationRad: 0, exponent: 2, riseExponent: riseExponent)
    self.radiiM = radiiM
    self.risesM = risesM.flatMap { rises in rises.allSatisfy { abs($0) < 0.0005 } ? nil : rises }
    let points = (0..<360).map { i -> SIMD2<Double> in
      let a = Double(i) * .pi / 180
      return radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
    }
    let mean = points.reduce(.zero, +) / Double(points.count)
    var xx = 0.0, xy = 0.0, yy = 0.0
    for p in points { let d = p - mean; xx += d.x * d.x; xy += d.x * d.y; yy += d.y * d.y }
    rotationRad = 0.5 * atan2(2 * xy, xx - yy)
    let axis = SIMD2(cos(rotationRad), sin(rotationRad)), across = SIMD2(-axis.y, axis.x)
    func half(_ v: SIMD2<Double>) -> Double {
      let d = points.map { simd_dot($0, v) }
      return (d.max()! - d.min()!) / 2
    }
    halfLengthM = half(axis); halfWidthM = half(across)
    if halfWidthM > halfLengthM { swap(&halfLengthM, &halfWidthM); rotationRad += .pi / 2 }
    rotationRad = remainder(rotationRad, .pi)
  }

  public var isFreeform: Bool { radiiM != nil }

  public var isLevel: Bool {
    if isFreeform { return risesM == nil }
    return abs(riseAlongLengthM) < 0.001 && abs(riseAlongWidthM) < 0.001
  }

  /// Periodic cubic (Catmull-Rom) interpolation of values at equally spaced angles from 0.
  static func periodic(_ values: [Double], atRad angleRad: Double) -> Double {
    let n = values.count
    var t = angleRad / (2 * .pi) * Double(n)
    t -= (t / Double(n)).rounded(.down) * Double(n)
    let i = Int(t.rounded(.down)) % n, f = t - t.rounded(.down)
    let p0 = values[(i + n - 1) % n], p1 = values[i], p2 = values[(i + 1) % n], p3 = values[(i + 2) % n]
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
  }

  /// Rim height above the base height at an in-plane offset from the center (on or inside the outline).
  public func riseM(atOffset p: SIMD2<Double>) -> Double {
    guard !isLevel else { return 0 }
    if let risesM {
      let a = atan2(p.y, p.x), r = radiusM(towardRad: a)
      return Self.periodic(risesM, atRad: a) * pow(min(simd_length(p) / max(r, 1e-6), 1.5), riseExponent)
    }
    let c = cos(rotationRad), s = sin(rotationRad)
    let x = abs(c * p.x + s * p.y) / halfLengthM, y = abs(-s * p.x + c * p.y) / halfWidthM
    return riseAlongLengthM * pow(min(x, 1.5), riseExponent) + riseAlongWidthM * pow(min(y, 1.5), riseExponent)
  }

  /// Rim height above the base height where the outline meets the direction `angleRad`.
  public func riseM(towardRad angleRad: Double) -> Double {
    if let risesM { return Self.periodic(risesM, atRad: angleRad) }
    return isLevel ? 0 : riseM(atOffset: radiusM(towardRad: angleRad) * SIMD2(cos(angleRad), sin(angleRad)))
  }

  public var maxRiseM: Double {
    if isFreeform { return max(0, (0..<360).map { riseM(towardRad: Double($0) * .pi / 180) }.max()!) }
    return max(0, riseAlongLengthM) + max(0, riseAlongWidthM)
  }

  public static func circle(radiusM: Double) -> RimOutline {
    RimOutline(halfLengthM: radiusM, halfWidthM: radiusM, rotationRad: 0, exponent: 2)
  }

  /// Distance from the center to the outline toward `angleRad` (table-plane angle, from x toward z).
  public func radiusM(towardRad angleRad: Double) -> Double {
    if let radiiM { return Self.periodic(radiiM, atRad: angleRad) }
    let c = abs(cos(angleRad - rotationRad)) / halfLengthM, s = abs(sin(angleRad - rotationRad)) / halfWidthM
    // Scale by the larger term first so high exponents do not underflow.
    let m = max(c, s)
    guard m > 0 else { return 0 }
    return 1 / (m * pow(pow(c / m, exponent) + pow(s / m, exponent), 1 / exponent))
  }

  /// Largest center-to-outline distance (a square's corner).
  public var circumscribedRadiusM: Double {
    (0..<360).map { radiusM(towardRad: Double($0) * .pi / 180) }.max() ?? max(halfLengthM, halfWidthM)
  }

  public var areaM2: Double {
    if isFreeform {
      let n = 720
      return (0..<n).map { i in pow(radiusM(towardRad: 2 * .pi * Double(i) / Double(n)), 2) }.reduce(0, +) * .pi / Double(n)
    }
    return 4 * halfLengthM * halfWidthM * pow(tgamma(1 + 1 / exponent), 2) / tgamma(1 + 2 / exponent)
  }

  /// Within a millimetre of a level circle.
  public var isRound: Bool {
    guard isLevel else { return false }
    let radii = (0..<180).map { radiusM(towardRad: Double($0) * .pi / 90) }
    return (radii.max()! - radii.min()!) < 0.002
  }
}

/// A rim parallel to the table plane: a circle, or `outline` when the dish is not round.
public struct RimEstimate: Sendable {
  public var centerWorld: SIMD3<Double>
  public var radiusM: Double
  /// Rim height above the table plane.
  public var heightM: Double
  /// One-sigma uncertainties from the fit covariance; nil when not estimable.
  public var radiusUncertaintyM: Double?
  public var heightUncertaintyM: Double?
  public var rmsResidualPx: Double
  public var method: SizingMethod
  public var viewCount: Int
  /// Heuristic 0...1 (see `PipelineConfig.Rim`).
  public var confidence: Double

  /// Nil for a round rim of `radiusM`. When set, `radiusM` is its circumscribed radius,
  /// so a radius test against it never cuts off part of the dish.
  public var outline: RimOutline? = nil

  public var diameterM: Double { 2 * radiusM }

  /// The outline, a circle of `radiusM` for round rims.
  public var shape: RimOutline { outline ?? .circle(radiusM: radiusM) }
  public var isRound: Bool { outline.map(\.isRound) ?? true }

  /// Distance from the center to the outline (scaled by `scale`) toward `angleRad`.
  public func reachM(towardRad angleRad: Double, scale: Double = 1) -> Double {
    scale * (outline?.radiusM(towardRad: angleRad) ?? radiusM)
  }

  /// In-plane offset from the center to the outline (scaled by `scale`) toward `angleRad`.
  public func outlineOffset(towardRad angleRad: Double, scale: Double = 1) -> SIMD2<Double> {
    reachM(towardRad: angleRad, scale: scale) * SIMD2(cos(angleRad), sin(angleRad))
  }

  /// Rim height above the table where the outline meets the direction `angleRad`
  /// (`heightM` everywhere for a level rim).
  public func heightM(towardRad angleRad: Double) -> Double {
    heightM + (outline?.riseM(towardRad: angleRad) ?? 0)
  }

  /// Highest point of the rim above the table.
  public var topHeightM: Double { heightM + (outline?.maxRiseM ?? 0) }

  /// Whether a table-plane offset from the center lies inside the outline scaled by `scale`.
  public func contains(offset: SIMD2<Double>, scale: Double = 1) -> Bool {
    simd_length(offset) <= reachM(towardRad: atan2(offset.y, offset.x), scale: scale)
  }
}

public struct ContainerGeometry: Sendable {
  public var type: ContainerType
  public var shape: ContainerShape
  public var tablePlane: Plane
  public var rim: RimEstimate

  public init(type: ContainerType, shape: ContainerShape = .round, tablePlane: Plane, rim: RimEstimate) {
    self.type = type; self.shape = shape; self.tablePlane = tablePlane; self.rim = rim
  }

  /// The plane through the rim, parallel to the table.
  public var rimPlane: Plane { tablePlane.offset(byM: rim.heightM) }
}

public enum MeasurementSource: String, Codable, Sendable { case lidar, probe, estimated }

/// Container cross-section (tare_impl.md §6.8). Radial samples run from the rim
/// center outward; depth is measured down from the rim plane.
public struct ContainerProfile: Sendable {
  public struct Sample: Sendable {
    public var radiusM: Double
    public var depthBelowRimM: Double
    public var sampleCount: Int
  }

  public var samples: [Sample]
  /// Rim plane to the lowest observed interior surface.
  public var innerDepthM: Double
  public var source: MeasurementSource
  /// The profile is the visible surface: where food covers the interior it
  /// measures the food, not the container. Consumers decide how to use that.
  public var measuresVisibleSurface: Bool
}

/// Hook for bowl interior / cross-section estimation (tare_impl.md §6.8).
public protocol ContainerProfileProvider {
  func profile(for container: ContainerGeometry, keyframes: [Keyframe]) -> ContainerProfile?
}

/// Default provider: no profile.
public struct NoContainerProfile: ContainerProfileProvider {
  public init() {}
  public func profile(for container: ContainerGeometry, keyframes: [Keyframe]) -> ContainerProfile? { nil }
}
