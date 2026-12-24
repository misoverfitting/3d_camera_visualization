import Foundation
import simd

/// Free-form rims for `EdgeRimFitter`: after the circle or superellipse fit, the outline is
/// freed into `freeformNodes` radii and rim heights at equally spaced angles, so any dish
/// that is star-shaped about its center fits: baskets, boards, rounded triangles, and
/// square plates whose straight sides and round corners a superellipse only approximates.
///
/// Each pass tries, at every node, radial moves and height changes over a range around the
/// current outline, scored by the gradient across the outline in every view (as
/// `outlineSupport`). The choice of move per node is solved jointly round the ring by
/// dynamic programming, with a cost for neighbors moving differently, so the outline stays
/// smooth where the images are silent (a side no view saw) and can still turn a corner.
/// Passes narrow the range. The outline is then re-centered on its centroid.
///
/// The free-form outline replaces the circle or superellipse only when its support is
/// clearly higher and it moved somewhere by more than a little, so round plates stay round.
extension EdgeRimFitter {
  struct FreeformFit {
    var center: SIMD2<Double>
    var baseHeightM: Double
    var outline: RimOutline
    var support: Double
    /// Support of the outline it started from, scored the same way.
    var startSupport: Double
    /// Largest distance from the starting outline.
    var maxChangeM: Double
    /// Area over the area of its convex hull (1 for a convex outline).
    var solidity: Double
  }

  func fitFreeform(_ views: [PreparedView], frame: PlaneFrame, from rim: RimEstimate) -> FreeformFit? {
    let n = config.freeformNodes
    guard n >= 8, !config.freeformPasses.isEmpty else { return nil }
    let start = frame.coordinates(rim.centerWorld)
    let angles = (0..<n).map { 2 * Double.pi * Double($0) / Double(n) }
    var radii = angles.map { rim.reachM(towardRad: $0) }
    var heights = angles.map { rim.heightM(towardRad: $0) }
    let startRadii = radii, startHeights = heights
    for (index, pass) in config.freeformPasses.enumerated() {
      // The widest pass repeats while the outline is still travelling (it started far off).
      for _ in 0..<(index == 0 ? max(1, config.freeformWidestPassRepeats) : 1) {
        let moves = freeformPass(views, frame: frame, center: start, radii: radii, heights: heights, pass: pass)
        for k in 0..<n {
          // Stay near the fitted outline and its height, and off the table.
          let reach = config.freeformMaxDeviationM, rise = config.freeformMaxHeightChangeM
          radii[k] = min(max(radii[k] + moves[k].dr, startRadii[k] - reach, 0.6 * config.minRadiusM),
                         startRadii[k] + reach, 1.45 * config.maxRadiusM)
          heights[k] = min(max(heights[k] + moves[k].dh, startHeights[k] - rise, config.freeformMinRimHeightM),
                           startHeights[k] + rise, config.maxHeightM + config.outlineMaxRiseM)
        }
        if moves.map({ abs($0.dr) }).max()! < 0.5 * pass.rangeM { break }
      }
    }
    let (center, recentered, recenteredHeights) = Self.recenter(start: start, radii: radii, heights: heights)
    let base = max(0, recenteredHeights.min()!)
    let outline = RimOutline(radiiM: recentered, risesM: recenteredHeights.map { $0 - base },
                             riseExponent: rim.outline?.riseExponent ?? 4)
    let samples = 2 * config.ringSamples
    let support = consistentSupport(views, frame: frame, outline: outline, center: center, heightM: base, samples: samples)
    let startSupport = consistentSupport(views, frame: frame, outline: rim.shape, center: start, heightM: rim.heightM, samples: samples)
    // Distance from each new outline point to the starting outline.
    let old = (0..<360).map { i -> SIMD2<Double> in start + rim.outlineOffset(towardRad: Double(i) * .pi / 180) }
    let maxChange = (0..<360).map { i -> Double in
      let a = Double(i) * .pi / 180
      let p = center + outline.radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
      return old.map { simd_distance($0, p) }.min()!
    }.max()!
    return FreeformFit(center: center, baseHeightM: base, outline: outline, support: support,
                       startSupport: startSupport, maxChangeM: maxChange, solidity: Self.solidity(outline))
  }

  /// Like `outlineSupport`, but the edge must have the same sign (darker on the same side) in
  /// every view that sees it, so the textured inside of a plate or a busy table scores low.
  func consistentSupport(_ views: [PreparedView], frame: PlaneFrame, outline: RimOutline, center: SIMD2<Double>,
                         heightM: Double, samples: Int) -> Double {
    func point(_ a: Double) -> SIMD3<Double> {
      let offset = outline.radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
      return frame.world(center + offset, heightM: heightM + outline.riseM(atOffset: offset))
    }
    var score = 0.0
    for i in 0..<samples {
      let a = 2 * Double.pi * Double(i) / Double(samples)
      let p = point(a), q = point(a + 0.002 / max(outline.radiusM(towardRad: a), 0.01))
      var total = 0.0, valid = 0
      for view in views {
        guard let p0 = view.keyframe.projectPx(p), let p1 = view.keyframe.projectPx(q), let g = view.gradient(at: p0) else { continue }
        let tangent = p1 - p0, length = simd_length(tangent)
        guard length > 1e-9 else { continue }
        total += min(1, max(-1, simd_dot(g, SIMD2(-tangent.y, tangent.x) / length) / view.gradientScale))
        valid += 1
      }
      if valid > 0 { score += abs(total) / Double(valid) * min(1, Double(valid) / (0.3 * Double(views.count))) }
    }
    return score / Double(samples)
  }

  func rimFit(_ fit: FreeformFit, frame: PlaneFrame, viewCount: Int) -> EdgeRimFit {
    let rim = RimEstimate(
      centerWorld: frame.world(fit.center, heightM: fit.baseHeightM), radiusM: fit.outline.circumscribedRadiusM,
      heightM: fit.baseHeightM, radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0,
      method: .orbitEdges, viewCount: viewCount, confidence: fit.support, outline: fit.outline)
    return EdgeRimFit(rim: rim, voteScore: 0, edgeSupport: fit.support)
  }

  /// The best move (radial, height) per node for one pass.
  private func freeformPass(_ views: [PreparedView], frame: PlaneFrame, center: SIMD2<Double>, radii: [Double],
                            heights: [Double], pass: PipelineConfig.EdgeRim.FreeformPass) -> [(dr: Double, dh: Double)] {
    let n = radii.count
    func steps(_ range: Double, _ step: Double) -> [Double] {
      guard range > 0, step > 0 else { return [0] }
      let k = Int((range / step).rounded())
      return (-k...k).map { Double($0) * step }
    }
    let drs = steps(pass.rangeM, pass.stepM), dhs = steps(pass.heightRangeM, pass.heightStepM)
    let states = drs.flatMap { dr in dhs.map { dh in (dr: dr, dh: dh) } }
    // Data term: support of a short stretch of outline around each node, per move.
    let spacing = 2 * Double.pi / Double(n)
    var score = [[Double]](repeating: [Double](repeating: 0, count: states.count), count: n)
    score.withUnsafeMutableBufferPointer { out in
      let out = out
      DispatchQueue.concurrentPerform(iterations: n) { k in
        // Sample points on this node's stretch: position, radial direction and height, and the
        // same a little further round (for the outline's tangent).
        typealias Sample = (p: SIMD2<Double>, u: SIMD2<Double>, h: Double, q: SIMD2<Double>, v: SIMD2<Double>, hq: Double)
        let samples = (-1...1).map { j -> Sample in
          let a = spacing * (Double(k) + Double(j) / 3)
          let r = RimOutline.periodic(radii, atRad: a), h = RimOutline.periodic(heights, atRad: a)
          let b = a + 0.002 / max(r, 0.01)
          let u = SIMD2(cos(a), sin(a)), v = SIMD2(cos(b), sin(b))
          return (center + r * u, u, h, center + RimOutline.periodic(radii, atRad: b) * v, v, RimOutline.periodic(heights, atRad: b))
        }
        var row = [Double](repeating: 0, count: states.count)
        for (si, state) in states.enumerated() {
          var total = 0.0, valid = 0, sampleScore = 0.0
          for s in samples {
            total = 0; valid = 0
            let point = frame.world(s.p + state.dr * s.u, heightM: s.h + state.dh)
            let ahead = frame.world(s.q + state.dr * s.v, heightM: s.hq + state.dh)
            for view in views {
              guard let p0 = view.keyframe.projectPx(point), let p1 = view.keyframe.projectPx(ahead),
                    let g = view.gradient(at: p0) else { continue }
              let tangent = p1 - p0, length = simd_length(tangent)
              guard length > 1e-9 else { continue }
              total += min(1, max(-1, simd_dot(g, SIMD2(-tangent.y, tangent.x) / length) / view.gradientScale))
              valid += 1
            }
            // Same sign in every view: the rim's edge, not texture that happens to line up.
            if valid > 0 { sampleScore += abs(total) / Double(valid) * min(1, Double(valid) / (0.3 * Double(views.count))) }
          }
          row[si] = sampleScore / Double(samples.count) + pass.outwardBiasPerMm * state.dr / 0.001
        }
        out[k] = row
      }
    }
    // Smoothness: neighbors that move differently pay per millimetre of difference.
    let S = states.count
    var transition = [Double](repeating: 0, count: S * S)
    for a in 0..<S {
      for b in 0..<S {
        transition[a * S + b] = (pass.radiusSmoothing ?? config.freeformRadiusSmoothing) * abs(states[a].dr - states[b].dr) / 0.001
          + config.freeformHeightSmoothing * abs(states[a].dh - states[b].dh) / 0.001
      }
    }
    // Viterbi round the ring, unrolled twice; the middle lap is free of the cut's effect.
    let length = 2 * n
    var cost = score[0].map { -$0 }
    var back = [[Int32]](repeating: [], count: length)
    for t in 1..<length {
      let k = t % n
      var next = [Double](repeating: .infinity, count: S), from = [Int32](repeating: 0, count: S)
      for b in 0..<S {
        var best = Double.infinity, arg = 0
        for a in 0..<S {
          let c = cost[a] + transition[a * S + b]
          if c < best { best = c; arg = a }
        }
        next[b] = best - score[k][b]; from[b] = Int32(arg)
      }
      cost = next; back[t] = from
    }
    var path = [Int](repeating: 0, count: length)
    path[length - 1] = cost.indices.min { cost[$0] < cost[$1] }!
    for t in stride(from: length - 1, to: 0, by: -1) { path[t - 1] = Int(back[t][path[t]]) }
    var moves = [(dr: Double, dh: Double)](repeating: (0, 0), count: n)
    for t in (n / 2)..<(n / 2 + n) { moves[t % n] = states[path[t]] }
    return moves
  }

  /// Area over convex hull area, from 360 outline points.
  static func solidity(_ outline: RimOutline) -> Double {
    let points = (0..<360).map { i -> SIMD2<Double> in
      let a = Double(i) * .pi / 180
      return outline.radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
    }
    func area(_ p: [SIMD2<Double>]) -> Double {
      abs(p.indices.map { i in let a = p[i], b = p[(i + 1) % p.count]; return a.x * b.y - a.y * b.x }.reduce(0, +)) / 2
    }
    // Monotone chain hull.
    let sorted = points.sorted { $0.x < $1.x || ($0.x == $1.x && $0.y < $1.y) }
    func cross(_ o: SIMD2<Double>, _ a: SIMD2<Double>, _ b: SIMD2<Double>) -> Double { (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x) }
    var lower: [SIMD2<Double>] = [], upper: [SIMD2<Double>] = []
    for p in sorted { while lower.count >= 2 && cross(lower[lower.count - 2], lower.last!, p) <= 0 { lower.removeLast() }; lower.append(p) }
    for p in sorted.reversed() { while upper.count >= 2 && cross(upper[upper.count - 2], upper.last!, p) <= 0 { upper.removeLast() }; upper.append(p) }
    let hull = Array(lower.dropLast() + upper.dropLast())
    let hullArea = area(hull)
    return hullArea > 0 ? area(points) / hullArea : 0
  }

  /// Moves the center to the outline's centroid and samples radii and heights about it.
  static func recenter(start: SIMD2<Double>, radii: [Double], heights: [Double]) -> (SIMD2<Double>, [Double], [Double]) {
    let n = radii.count, dense = 4 * n
    let points = (0..<dense).map { i -> (p: SIMD2<Double>, h: Double) in
      let a = 2 * Double.pi * Double(i) / Double(dense)
      return (start + RimOutline.periodic(radii, atRad: a) * SIMD2(cos(a), sin(a)), RimOutline.periodic(heights, atRad: a))
    }
    var area = 0.0, centroid = SIMD2<Double>.zero
    for i in 0..<dense {
      let a = points[i].p - start, b = points[(i + 1) % dense].p - start
      let cross = a.x * b.y - a.y * b.x
      area += cross / 2; centroid += (a + b) * cross / 6
    }
    guard area > 0 else { return (start, radii, heights) }
    let center = start + centroid / area
    guard simd_distance(center, start) > 0.0005 else { return (start, radii, heights) }
    var newRadii = radii, newHeights = heights
    for k in 0..<n {
      let a = 2 * Double.pi * Double(k) / Double(n), u = SIMD2(cos(a), sin(a))
      var best: (t: Double, h: Double)? = nil
      for i in 0..<dense {
        let (pa, ha) = points[i], (pb, hb) = points[(i + 1) % dense]
        let e = pb - pa, w = pa - center
        let det = u.x * (-e.y) - u.y * (-e.x)
        guard abs(det) > 1e-12 else { continue }
        // center + t·u = pa + s·e
        let t = (w.x * (-e.y) - w.y * (-e.x)) / det, s = (u.x * w.y - u.y * w.x) / det
        guard t > 0, s >= 0, s <= 1 else { continue }
        if best == nil || t > best!.t { best = (t, ha + s * (hb - ha)) }
      }
      guard let best else { return (start, radii, heights) }
      newRadii[k] = best.t; newHeights[k] = best.h
    }
    return (center, newRadii, newHeights)
  }
}
