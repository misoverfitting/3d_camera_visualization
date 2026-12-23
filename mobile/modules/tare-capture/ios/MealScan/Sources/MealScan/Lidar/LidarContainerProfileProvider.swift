import Foundation
import simd

/// `ContainerProfileProvider` from LiDAR depth (tare_impl.md §6.8). Bins depth points
/// inside the rim by distance from the rim center and takes a low height percentile
/// per bin, i.e. the visible interior surface. With food present that surface is
/// partly food (`measuresVisibleSurface`); an empty-container capture gives the
/// true cross-section.
public struct LidarContainerProfileProvider: ContainerProfileProvider {
  public var config: PipelineConfig.Lidar

  public init(config: PipelineConfig.Lidar = .init()) { self.config = config }

  public func profile(for container: ContainerGeometry, keyframes: [Keyframe]) -> ContainerProfile? {
    let table = container.tablePlane, rim = container.rim
    let center = table.coordinates2D(rim.centerWorld)
    // Stay inside the rim lip so the rim's own top does not enter the outer bin. Bins are
    // fractions of the way from the center to the outline, so non-round dishes work too;
    // their profile radii are reported on the circle of the same area.
    let shape = rim.shape
    let maxRadiusM = (rim.isRound ? rim.radiusM : (shape.areaM2 / .pi).squareRoot()) - config.rimAnnulusM
    guard maxRadiusM > 0 else { return nil }
    let binWidthM = maxRadiusM / Double(config.profileBins)
    var bins = [[Double]](repeating: [], count: config.profileBins)
    for keyframe in keyframes {
      guard let depth = keyframe.depth else { continue }
      for p in depth.pointsWorld(minConfidence: config.minConfidence) {
        let offset = table.coordinates2D(p) - center
        let limitM = rim.reachM(towardRad: atan2(offset.y, offset.x)) - config.rimAnnulusM
        guard limitM > 0 else { continue }
        let fraction = simd_length(offset) / limitM
        guard fraction < 1 else { continue }
        bins[min(config.profileBins - 1, Int(fraction * Double(config.profileBins)))].append(table.signedDistanceM(p))
      }
    }
    let samples: [ContainerProfile.Sample] = bins.enumerated().compactMap { index, heightsM in
      guard heightsM.count >= 5, let surfaceM = Numerics.percentile(heightsM, config.profilePercentile) else { return nil }
      return .init(radiusM: (Double(index) + 0.5) * binWidthM, depthBelowRimM: rim.heightM - surfaceM, sampleCount: heightsM.count)
    }
    guard let innerDepthM = samples.map(\.depthBelowRimM).max() else { return nil }
    return ContainerProfile(samples: samples, innerDepthM: innerDepthM, source: .lidar, measuresVisibleSurface: true)
  }
}
