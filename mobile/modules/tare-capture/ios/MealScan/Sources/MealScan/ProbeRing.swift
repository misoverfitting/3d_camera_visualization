import Foundation
import simd

public struct ProbeSpot: Sendable {
  public var index: Int
  public var positionWorld: SIMD3<Double>
  public var surfaceHeightM: Double
  /// False when no 3D points were near the spot and its height was borrowed from the
  /// other spots (or the fallback).
  public var measuredSurface: Bool
}

/// Spectrometer probe spots evenly spaced (by angle) a fixed inset inside the rim outline, placed
/// on the visible surface (plate or food) where 3D points exist.
public enum ProbeRing {
  public static func spots(rim: RimEstimate, tablePlane: Plane, surfacePointsWorld: [SIMD3<Double>] = [],
                           startAngleRad: Double = 0, config: PipelineConfig.Probe = .init()) -> [ProbeSpot] {
    guard rim.shape.halfWidthM - config.insetM > 0, rim.shape.halfLengthM - config.insetM > 0, config.count > 0 else { return [] }
    let frame = PlaneFrame(tablePlane)
    let center = frame.coordinates(rim.centerWorld)
    let surface = surfacePointsWorld.map { (position: frame.coordinates($0), heightM: frame.height($0)) }
      .filter { $0.heightM > -0.005 && $0.heightM < rim.topHeightM + 0.1 && rim.contains(offset: $0.position - center) }
    let placed = (0..<config.count).map { i -> (position: SIMD2<Double>, heightM: Double?) in
      let angle = startAngleRad + 2 * .pi * Double(i) / Double(config.count)
      let position = center + (rim.reachM(towardRad: angle) - config.insetM) * SIMD2(cos(angle), sin(angle))
      let nearby = surface.filter { simd_distance($0.position, position) <= config.surfaceSearchRadiusM }.map(\.heightM)
      return (position, nearby.count >= 3 ? Numerics.percentile(nearby, config.surfacePercentile) : nil)
    }
    // Unmeasured spots take the measured spots' median: the plate is level, so this beats a guess.
    // A pile of food at one measured spot must not lift all unmeasured plate spots.
    let shared = min(rim.heightM, max(0, Numerics.percentile(placed.compactMap(\.heightM), 0.5)
      ?? config.fallbackSurfaceHeightM))
    return placed.enumerated().map { i, spot in
      let heightM = spot.heightM ?? shared
      return ProbeSpot(index: i, positionWorld: frame.world(spot.position, heightM: heightM),
                       surfaceHeightM: heightM, measuredSurface: spot.heightM != nil)
    }
  }
}
