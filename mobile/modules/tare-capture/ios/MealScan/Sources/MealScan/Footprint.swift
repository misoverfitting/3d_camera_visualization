import Foundation
import simd

/// An item's size on the plate (tare_impl.md §6.15 output additions): area and the
/// minimum-area bounding rectangle of its outline, measured on a plane parallel to the
/// table.
public struct Footprint: Sendable, Equatable {
  public var areaM2: Double
  /// Long and short sides of the minimum-area bounding rectangle.
  public var lengthM: Double
  public var widthM: Double
  /// Height above the table of the plane the outline was projected onto.
  public var planeHeightM: Double
  /// True when that plane came from a measured item height rather than the plate surface.
  public var heightCorrected: Bool

  public init(areaM2: Double, lengthM: Double, widthM: Double, planeHeightM: Double, heightCorrected: Bool) {
    self.areaM2 = areaM2; self.lengthM = lengthM; self.widthM = widthM
    self.planeHeightM = planeHeightM; self.heightCorrected = heightCorrected
  }
}

/// Measures a mask drawn on an image (an analysis grid over it) on a plane in the world.
public enum FootprintMeasurer {
  /// `mask` is row-major on a `widthPx` x `heightPx` grid covering the image. `toPlane`
  /// maps a normalized image point (0...1, top-left origin, pixel edges at k / widthPx)
  /// to 2D coordinates on the measuring plane in meters, or nil when its ray misses it.
  ///
  /// Area sums each mask cell's projected quadrilateral, so perspective is handled per
  /// cell. Length and width come from the convex hull of the projected cell corners.
  /// Nil when the mask is empty or any needed corner does not project.
  public static func measure(mask: [Bool], widthPx w: Int, heightPx h: Int, planeHeightM: Double, heightCorrected: Bool,
                             toPlane: (SIMD2<Double>) -> SIMD2<Double>?) -> Footprint? {
    precondition(mask.count == w * h)
    // Project only the corners mask cells use, once each.
    var corners = [SIMD2<Double>?](repeating: nil, count: (w + 1) * (h + 1))
    var projected = [Bool](repeating: false, count: (w + 1) * (h + 1))
    func corner(_ x: Int, _ y: Int) -> SIMD2<Double>? {
      let i = y * (w + 1) + x
      if !projected[i] {
        projected[i] = true
        corners[i] = toPlane(SIMD2(Double(x) / Double(w), Double(y) / Double(h)))
      }
      return corners[i]
    }
    var area = 0.0, any = false
    var boundary: [SIMD2<Double>] = []
    for y in 0..<h {
      for x in 0..<w where mask[y * w + x] {
        any = true
        guard let a = corner(x, y), let b = corner(x + 1, y), let c = corner(x + 1, y + 1), let d = corner(x, y + 1) else { return nil }
        area += abs(cross(b - a, c - a) + cross(c - a, d - a)) / 2
        let edge = x == 0 || y == 0 || x == w - 1 || y == h - 1 || !mask[y * w + x - 1] || !mask[y * w + x + 1]
          || !mask[(y - 1) * w + x] || !mask[(y + 1) * w + x]
        if edge { boundary += [a, b, c, d] }
      }
    }
    guard any else { return nil }
    let (length, width) = minimumAreaRectangle(convexHull(boundary))
    return Footprint(areaM2: area, lengthM: length, widthM: width, planeHeightM: planeHeightM, heightCorrected: heightCorrected)
  }

  /// Andrew's monotone chain; counterclockwise, no repeated end point.
  public static func convexHull(_ points: [SIMD2<Double>]) -> [SIMD2<Double>] {
    let sorted = points.sorted { $0.x != $1.x ? $0.x < $1.x : $0.y < $1.y }
    guard sorted.count > 2 else { return sorted }
    func chain(_ pts: [SIMD2<Double>]) -> [SIMD2<Double>] {
      var out: [SIMD2<Double>] = []
      for p in pts {
        while out.count >= 2 && cross(out[out.count - 1] - out[out.count - 2], p - out[out.count - 2]) <= 0 { out.removeLast() }
        out.append(p)
      }
      return out
    }
    let lower = chain(sorted), upper = chain(sorted.reversed())
    return Array(lower.dropLast() + upper.dropLast())
  }

  /// Sides (long, short) of the smallest-area rectangle around a convex polygon. One
  /// side of that rectangle lies along a hull edge, so every edge direction is tried.
  public static func minimumAreaRectangle(_ hull: [SIMD2<Double>]) -> (Double, Double) {
    guard hull.count >= 2 else { return (0, 0) }
    var best = (area: Double.infinity, a: 0.0, b: 0.0)
    for i in 0..<hull.count {
      let e = hull[(i + 1) % hull.count] - hull[i]
      let len = simd_length(e)
      guard len > 0 else { continue }
      let u = e / len, v = SIMD2(-u.y, u.x)
      let us = hull.map { simd_dot($0, u) }, vs = hull.map { simd_dot($0, v) }
      let a = us.max()! - us.min()!, b = vs.max()! - vs.min()!
      if a * b < best.area { best = (a * b, a, b) }
    }
    return (max(best.a, best.b), min(best.a, best.b))
  }

  private static func cross(_ a: SIMD2<Double>, _ b: SIMD2<Double>) -> Double { a.x * b.y - a.y * b.x }
}

/// Size of one food item from its mask on the food photo: footprint on the plate and,
/// when the photo has LiDAR depth, the item's height.
public struct ItemMeasurement: Sendable {
  public var footprint: Footprint
  /// Height of the item's top above the plate surface (LiDAR only).
  public var heightM: Double?
  public var heightUncertaintyM: Double?
  /// Volume between the item's top surface and the plate surface (LiDAR only).
  public var volumeM3: Double?
  /// Mean height of the top surface above the plate surface, area-weighted (LiDAR only).
  public var meanHeightM: Double?
}

public enum ItemMeasurer {
  /// `grid` is the item mask on a `gridW` x `gridH` grid over `crop` of `keyframe`.
  /// `surfaceHeightM` is the plate surface above the table.
  ///
  /// Without a height the outline is projected onto the plate surface, which overstates
  /// tall items (their outline is seen higher up, closer to the camera). With a LiDAR
  /// height it is projected halfway up the item's mean surface: a pile's outline runs
  /// from its base on the plate to its top, so neither extreme is right.
  public static func measure(grid: [Bool], gridW: Int, gridH: Int, crop: ImageCrop, keyframe: Keyframe,
                             tablePlane: Plane, rim: RimEstimate, surfaceHeightM: Double,
                             heights: ItemHeightProvider = LidarItemHeightProvider(reference: .table),
                             lidar: PipelineConfig.Lidar = .init(), volumeCellM: Double = 0.005) -> ItemMeasurement? {
    var height: ItemHeight?
    var surface: (meanM: Double, cells: Int)?
    if let depth = keyframe.depth {
      let k = keyframe.intrinsics
      let sensor = ImageMask(widthPx: depth.widthPx, heightPx: depth.heightPx) { x, y in
        let pixel = SIMD2((Double(x) + 0.5) * Double(k.widthPx) / Double(depth.widthPx) - 0.5,
                          (Double(y) + 0.5) * Double(k.heightPx) / Double(depth.heightPx) - 0.5)
        let p = crop.normalized(sensorPixel: pixel)
        guard p.x >= 0, p.y >= 0, p.x < 1, p.y < 1 else { return false }
        return grid[Int(p.y * Double(gridH)) * gridW + Int(p.x * Double(gridW))]
      }
      height = heights.height(for: ItemSegment(id: 0, keyframeId: keyframe.id, mask: sensor),
                              container: ContainerGeometry(type: .plate, tablePlane: tablePlane, rim: rim), keyframes: [keyframe])
      surface = meanSurfaceHeight(depth.pointsWorld(insideMask: sensor, minConfidence: lidar.minConfidence),
                                  tablePlane: tablePlane, surfaceHeightM: surfaceHeightM, cellM: volumeCellM)
    }
    let aboveTable: (ItemHeight) -> Double = { $0.reference == .table ? 0 : rim.heightM }
    let topM = height.map { max(0, $0.valueM + aboveTable($0) - surfaceHeightM) }
    let meanM = height.map { max(0, ($0.meanSurfaceM ?? $0.valueM) + aboveTable($0) - surfaceHeightM) }
    let planeM = surfaceHeightM + (meanM ?? 0) / 2
    guard let footprint = FootprintMeasurer.measure(
      mask: grid, widthPx: gridW, heightPx: gridH, planeHeightM: planeM, heightCorrected: meanM != nil,
      toPlane: crop.planeMapper(keyframe: keyframe, tablePlane: tablePlane, heightM: planeM)) else { return nil }
    // Volume = footprint x area-weighted mean height. The underside is taken to be the plate
    // surface, which holds for pieces resting on it (a steak, a chicken breast), not for
    // food heaped on other food or in a deep bowl.
    let volume = surface.flatMap { $0.cells >= 6 ? footprint.areaM2 * $0.meanM : nil }
    return ItemMeasurement(footprint: footprint, heightM: topM, heightUncertaintyM: height?.uncertaintyM,
                           volumeM3: volume, meanHeightM: surface?.meanM)
  }

  /// Mean height above the plate surface of the item's top, weighting the plate evenly:
  /// depth points are binned into `cellM` squares on the table (LiDAR samples crowd where
  /// the surface is nearer the camera), each cell takes its median height.
  static func meanSurfaceHeight(_ points: [SIMD3<Double>], tablePlane: Plane, surfaceHeightM: Double,
                                cellM: Double) -> (meanM: Double, cells: Int)? {
    var cells: [SIMD2<Int>: [Double]] = [:]
    for p in points {
      let c = tablePlane.coordinates2D(p)
      cells[SIMD2(Int((c.x / cellM).rounded(.down)), Int((c.y / cellM).rounded(.down))), default: []]
        .append(max(0, tablePlane.signedDistanceM(p) - surfaceHeightM))
    }
    guard !cells.isEmpty else { return nil }
    let medians = cells.values.map { v in v.sorted()[v.count / 2] }
    return (medians.reduce(0, +) / Double(medians.count), medians.count)
  }
}

/// Grams from volume for whole pieces of protein only (a steak, a chicken breast, a fillet),
/// where density hardly varies: muscle is mostly water (1.0 g/cm³) and protein (~1.3), with
/// fat (~0.9) pulling it down, so about 1.05 g/cm³ raw or cooked. Initial estimate, to be
/// replaced by kitchen-scale tests (mobile/docs/WEIGHT_TEST.md). Piled, sliced, cubed or
/// loose foods are left out: their gaps make volume a poor guide to weight.
public enum WholePieceDensity {
  public static let gramsPerCm3 = 1.05
  static let words = ["steak", "beef", "ribeye", "sirloin", "strip", "tenderloin", "filet", "chicken", "breast", "thigh",
                      "pork", "chop", "lamb", "veal", "fish", "fillet", "salmon", "bass", "cod", "tuna", "halibut",
                      "trout", "snapper", "tofu", "sausage", "fried meat", "duck"]
  static let excluded = ["ground", "minced", "shredded", "pulled", "sliced", "diced", "cubed", "nugget", "strips", "salad", "soup", "sauce"]

  /// g/cm³ when `label` names a whole piece of protein, else nil.
  public static func density(for label: String) -> Double? {
    let l = label.lowercased()
    guard !excluded.contains(where: l.contains), words.contains(where: l.contains) else { return nil }
    return gramsPerCm3
  }

  /// Below this classifier confidence the label is a guess, and a wrong protein guess turns a
  /// pierogi or a sandwich into hundreds of grams of "meat" (field scans 2026-12-01: "chicken"
  /// at 36% and 22%). A user correction sets confidence to 1, so grams follow the corrected label.
  public static let minConfidence = 0.5

  public static func grams(label: String, confidence: Double, volumeM3: Double?) -> Double? {
    guard confidence >= minConfidence, let volumeM3, let d = density(for: label) else { return nil }
    return volumeM3 * 1e6 * d
  }
}
