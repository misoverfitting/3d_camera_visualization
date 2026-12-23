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
public struct RimOutline: Sendable, Equatable {
  public var halfLengthM: Double
  public var halfWidthM: Double
  public var rotationRad: Double
  public var exponent: Double
  public var riseAlongLengthM: Double
  public var riseAlongWidthM: Double
  public var riseExponent: Double

  public init(halfLengthM: Double, halfWidthM: Double, rotationRad: Double, exponent: Double,
              riseAlongLengthM: Double = 0, riseAlongWidthM: Double = 0, riseExponent: Double = 4) {
    self.halfLengthM = halfLengthM; self.halfWidthM = halfWidthM; self.rotationRad = rotationRad; self.exponent = exponent
    self.riseAlongLengthM = riseAlongLengthM; self.riseAlongWidthM = riseAlongWidthM; self.riseExponent = riseExponent
  }

  public var isLevel: Bool { abs(riseAlongLengthM) < 0.001 && abs(riseAlongWidthM) < 0.001 }

  /// Rim height above the base height at an in-plane offset from the center (on or inside the outline).
  public func riseM(atOffset p: SIMD2<Double>) -> Double {
    guard !isLevel else { return 0 }
    let c = cos(rotationRad), s = sin(rotationRad)
    let x = abs(c * p.x + s * p.y) / halfLengthM, y = abs(-s * p.x + c * p.y) / halfWidthM
    return riseAlongLengthM * pow(min(x, 1.5), riseExponent) + riseAlongWidthM * pow(min(y, 1.5), riseExponent)
  }

  /// Rim height above the base height where the outline meets the direction `angleRad`.
  public func riseM(towardRad angleRad: Double) -> Double {
    isLevel ? 0 : riseM(atOffset: radiusM(towardRad: angleRad) * SIMD2(cos(angleRad), sin(angleRad)))
  }

  public var maxRiseM: Double { max(0, riseAlongLengthM) + max(0, riseAlongWidthM) }

  public static func circle(radiusM: Double) -> RimOutline {
    RimOutline(halfLengthM: radiusM, halfWidthM: radiusM, rotationRad: 0, exponent: 2)
  }

  /// Distance from the center to the outline toward `angleRad` (table-plane angle, from x toward z).
  public func radiusM(towardRad angleRad: Double) -> Double {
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
    4 * halfLengthM * halfWidthM * pow(tgamma(1 + 1 / exponent), 2) / tgamma(1 + 2 / exponent)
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
