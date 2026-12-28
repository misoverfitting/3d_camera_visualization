import Foundation
import simd

/// Where the table really is, measured from the orbit photos.
///
/// Without LiDAR, the phone's table plane can sit a centimetre or two off the real surface
/// (5-19 mm on Ilya's scans of 2026-12-22). The rim is fitted relative to that plane, so every
/// height inherits the error: lip heights were off by 8-17 mm while diameters were within 3%.
///
/// The table around the dish is textured (wood grain, cloth, laminate). For each height tried,
/// points in a ring around the dish are placed on a plane at that height and looked up in
/// every photo. At the real table height every photo sees the same patch of table there, so
/// the brightness agrees; elsewhere each photo sees a different patch. The score is the spread
/// of brightness across photos (each photo normalized for exposure), averaged over points.
/// Points hidden behind the dish in a photo are skipped, and a point is used only where the
/// same photos see it at every height, so every height is scored on the same samples.
public enum TableHeightCheck {
  public struct Result: Sendable {
    /// How far the real table is above the tracked plane (negative: below).
    public var offsetM: Double
    public var pointsUsed: Int
    /// Sectors of the ring scored, and how many have their own best height near the answer.
    public var sectorsUsed = 0
    public var sectorsAgreeing = 0
    /// Best score over the median score across the range (lower is a clearer minimum).
    public var minimumFraction: Double
    public var scores: [(heightM: Double, score: Double)]
  }

  /// The table's offset from `tablePlane`, or nil when the photos cannot tell (plain table,
  /// too little of it in view, or the best height at the end of the range).
  public static func measure(_ views: [EdgeView], tablePlane: Plane, rim: RimEstimate,
                             config: PipelineConfig.TableCheck = .init()) -> Result? {
    guard views.count >= config.minViews, config.stepM > 0 else { return nil }
    let frame = PlaneFrame(tablePlane)
    let center = frame.coordinates(rim.centerWorld)
    // A golden-angle spiral fills the ring evenly.
    let golden = Double.pi * (3 - 5.0.squareRoot())
    let points = (0..<config.points).map { i -> SIMD2<Double> in
      let a = Double(i) * golden, f = (Double(i) + 0.5) / Double(config.points)
      let reach = rim.reachM(towardRad: a)
      let inner = reach + config.innerGapM, outer = reach + config.outerGapM
      return center + (inner * inner + f * (outer * outer - inner * inner)).squareRoot() * SIMD2(cos(a), sin(a))
    }
    let steps = Int((config.rangeM / config.stepM).rounded())
    let heights = (-steps...steps).map { Double($0) * config.stepM }
    // The dish as a cylinder that hides the table behind it.
    let hideTopM = rim.topHeightM + 0.01
    struct View { var image: [Float]; var width: Int; var height: Int; var cameraFromWorld: simd_double4x4
      var intrinsics: CameraIntrinsics; var eye: SIMD2<Double>; var eyeHeightM: Double }
    let prepared = views.map { v -> View in
      let eye = v.keyframe.cameraCenterWorld
      return View(image: PreparedView.blur(v.image.pixels, width: v.image.widthPx, height: v.image.heightPx, sigma: 0.7),
                  width: v.image.widthPx, height: v.image.heightPx, cameraFromWorld: v.keyframe.worldFromCamera.inverse,
                  intrinsics: v.keyframe.intrinsics, eye: frame.coordinates(eye), eyeHeightM: frame.height(eye))
    }
    func hidden(_ p: SIMD2<Double>, _ h: Double, _ view: View) -> Bool {
      for k in 1...10 {
        let f = Double(k) / 11
        let q = view.eye + f * (p - view.eye), qh = view.eyeHeightM + f * (h - view.eyeHeightM)
        guard qh < hideTopM, qh > -0.02 else { continue }
        let d = q - center
        if simd_length(d) < rim.reachM(towardRad: atan2(d.y, d.x)) + 0.01 { return true }
      }
      return false
    }
    func sample(_ view: View, _ world: SIMD3<Double>) -> Float? {
      guard let px = view.intrinsics.projectPx(view.cameraFromWorld.transformPoint(world)) else { return nil }
      let x0 = Int(px.x.rounded(.down)), y0 = Int(px.y.rounded(.down))
      guard x0 >= 1, y0 >= 1, x0 + 2 < view.width, y0 + 2 < view.height else { return nil }
      let fx = Float(px.x - Double(x0)), fy = Float(px.y - Double(y0)), i = y0 * view.width + x0, img = view.image
      return img[i] * (1 - fx) * (1 - fy) + img[i + 1] * fx * (1 - fy) + img[i + view.width] * (1 - fx) * fy + img[i + view.width + 1] * fx * fy
    }
    // samples[h][v][p], NaN where not seen.
    let nV = prepared.count, nP = points.count
    var samples = [[Float]](repeating: [], count: heights.count)
    samples.withUnsafeMutableBufferPointer { out in
      let out = out
      DispatchQueue.concurrentPerform(iterations: heights.count) { hi in
        let h = heights[hi]
        var row = [Float](repeating: .nan, count: nV * nP)
        for (vi, view) in prepared.enumerated() {
          for (pi, p) in points.enumerated() where !hidden(p, h, view) {
            if let value = sample(view, frame.world(p, heightM: h)) { row[vi * nP + pi] = value }
          }
        }
        out[hi] = row
      }
    }
    // A view sample counts only where it is seen at every height.
    var seen = [Bool](repeating: true, count: nV * nP)
    for row in samples { for i in 0..<(nV * nP) where row[i].isNaN { seen[i] = false } }
    let kept = (0..<nP).filter { pi in (0..<nV).filter { seen[$0 * nP + pi] }.count >= config.minViews }
    guard kept.count >= config.minPoints else { return nil }
    // Each kept point's spread across photos, per height.
    let spreads = samples.map { row -> [Double] in
      // Normalize each photo over its kept samples (exposure differs between photos).
      var mean = [Double](repeating: 0, count: nV), sd = [Double](repeating: 1, count: nV)
      for vi in 0..<nV {
        let values = kept.compactMap { pi in seen[vi * nP + pi] ? Double(row[vi * nP + pi]) : nil }
        guard values.count > 1 else { continue }
        let m = values.reduce(0, +) / Double(values.count)
        mean[vi] = m
        sd[vi] = max(1e-6, (values.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(values.count)).squareRoot())
      }
      return kept.map { pi in
        var sum = 0.0, sum2 = 0.0, n = 0.0
        for vi in 0..<nV where seen[vi * nP + pi] {
          // Clamped, so glare or a stray object in one photo cannot dominate.
          let z = min(3, max(-3, (Double(row[vi * nP + pi]) - mean[vi]) / sd[vi]))
          sum += z; sum2 += z * z; n += 1
        }
        return sum2 / n - (sum / n) * (sum / n)
      }
    }
    // The ring is scored in sectors round the dish, each scaled by its own median and given an
    // equal vote. Something standing on the table in one sector (a phone, a box) has its own
    // sharp minimum at the wrong height, and in a plain average it can outvote the rest:
    // Morgan's empty bowl of 2026-12-28 read 21 mm high that way, LiDAR 5 mm.
    let sectorOf = kept.map { pi -> Int in
      let a = (Double(pi) * golden).truncatingRemainder(dividingBy: 2 * .pi)
      return min(config.sectors - 1, Int(a / (2 * .pi) * Double(config.sectors)))
    }
    var sectorCurves: [[Double]] = []
    for sector in 0..<config.sectors {
      let members = sectorOf.indices.filter { sectorOf[$0] == sector }
      guard members.count >= config.minSectorPoints else { continue }
      let curve = spreads.map { row in members.reduce(0.0) { $0 + row[$1] } / Double(members.count) }
      let median = curve.sorted()[curve.count / 2]
      if median > 0 { sectorCurves.append(curve.map { $0 / median }) }
    }
    guard sectorCurves.count >= config.minAgreeingSectors else { return nil }
    let scores = heights.indices.map { hi in sectorCurves.reduce(0.0) { $0 + $1[hi] } / Double(sectorCurves.count) }
    guard let best = scores.indices.min(by: { scores[$0] < scores[$1] }) else { return nil }
    let median = scores.sorted()[scores.count / 2]
    let fraction = median > 0 ? scores[best] / median : 1
    guard best > 0, best < scores.count - 1, fraction <= config.maxMinimumFraction else { return nil }
    let a = scores[best - 1], b = scores[best], c = scores[best + 1]
    let denominator = a - 2 * b + c
    let offset = heights[best] + (denominator > 0 ? 0.5 * (a - c) / denominator * config.stepM : 0)
    // Enough sectors must have their own best height near the answer; otherwise the ring holds
    // different surfaces (a stool top and the floor, a table edge) or no usable texture.
    let agreeing = sectorCurves.filter { curve in
      let own = curve.indices.min(by: { curve[$0] < curve[$1] })!
      return abs(heights[own] - offset) <= config.sectorAgreementM
    }.count
    guard agreeing >= config.minAgreeingSectors else { return nil }
    return Result(offsetM: offset, pointsUsed: kept.count, sectorsUsed: sectorCurves.count, sectorsAgreeing: agreeing,
                  minimumFraction: fraction, scores: zip(heights, scores).map { ($0, $1) })
  }

  /// The table plane moved to the measured table, and the rim with its height re-measured
  /// from it (the rim itself stays where it is in the world).
  public static func corrected(tablePlane: Plane, rim: RimEstimate, by result: Result) -> (Plane, RimEstimate) {
    var rim = rim
    rim.heightM -= result.offsetM
    return (tablePlane.offset(byM: result.offsetM), rim)
  }
}
