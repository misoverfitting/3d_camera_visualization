import Foundation
import simd

/// Non-round rims for `EdgeRimFitter`: square, rectangular and oval dishes, fitted as a
/// superellipse (`RimOutline`) with the same three steps as the circle.
///
/// 1. Vote: the same edge histograms per candidate height, scored with outline templates
///    (two length:width ratios, every rotation, squarish corners) over center and size.
///    The ridge score compares the outline with the same outline moved in and out.
///    The outermost strong outline wins, as for circles.
/// 2. A finer grid at the best height (and two either side) over every parameter.
/// 3. Refine: maximize the gradient response across the projected outline in every view.
///
/// Parameters throughout: [centerX, centerZ, halfLength, halfWidth, rotation, exponent, height].
extension EdgeRimFitter {
  struct OutlineFit {
    var params: [Double]
    var voteScore: Double
    var support: Double
    var outline: RimOutline {
      RimOutline(halfLengthM: params[2], halfWidthM: params[3], rotationRad: params[4], exponent: params[5])
    }
  }

  func fitOutline(_ views: [PreparedView], frame: PlaneFrame, seed: SIMD2<Double>) -> OutlineFit? {
    guard let coarse = outlineVote(views, seed: seed) else { return nil }
    let fine = outlineGrid(views, seed: seed, around: coarse.params)
    let refined = refineOutline(views, frame: frame, from: fine.params)
    return OutlineFit(params: refined.params, voteScore: coarse.score, support: refined.support)
  }

  func rimFit(_ fit: OutlineFit, frame: PlaneFrame, viewCount: Int) -> EdgeRimFit {
    var outline = fit.outline
    // Report the long side as the length.
    if outline.halfWidthM > outline.halfLengthM {
      outline = RimOutline(halfLengthM: outline.halfWidthM, halfWidthM: outline.halfLengthM,
                           rotationRad: outline.rotationRad + .pi / 2, exponent: outline.exponent)
    }
    outline.rotationRad = remainder(outline.rotationRad, .pi)
    let p = fit.params
    let rim = RimEstimate(
      centerWorld: frame.world(SIMD2(p[0], p[1]), heightM: p[6]), radiusM: outline.circumscribedRadiusM, heightM: p[6],
      radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0,
      method: .orbitEdges, viewCount: viewCount, confidence: fit.support,
      outline: outline.isRound ? nil : outline)
    return EdgeRimFit(rim: outline.isRound ? RimEstimate(
      centerWorld: rim.centerWorld, radiusM: (outline.areaM2 / .pi).squareRoot(), heightM: rim.heightM,
      radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0, method: .orbitEdges,
      viewCount: viewCount, confidence: fit.support) : rim, voteScore: fit.voteScore, edgeSupport: fit.support)
  }

  // MARK: Templates

  /// Outline points of a unit-length outline (half-length 1) as unit directions and radii.
  struct OutlineTemplate {
    var aspect: Double, rotationRad: Double, exponent: Double
    var directions: [SIMD2<Double>]
    var unitRadii: [Double]

    init(aspect: Double, rotationRad: Double, exponent: Double, samples: Int) {
      self.aspect = aspect; self.rotationRad = rotationRad; self.exponent = exponent
      let outline = RimOutline(halfLengthM: 1, halfWidthM: aspect, rotationRad: rotationRad, exponent: exponent)
      let angles = (0..<samples).map { 2 * Double.pi * Double($0) / Double(samples) }
      directions = angles.map { SIMD2(cos($0), sin($0)) }
      unitRadii = angles.map { outline.radiusM(towardRad: $0) }
    }
  }

  /// Bilinear reads of a vote histogram centered on the seed.
  struct HistogramSampler {
    let h: UnsafeBufferPointer<Float>, size: Int, binM: Double, extent: Double

    func callAsFunction(_ p: SIMD2<Double>) -> Double {
      let gx = (p.x + extent) / binM, gy = (p.y + extent) / binM
      let x0 = Int(gx), y0 = Int(gy)
      guard gx >= 0, gy >= 0, x0 + 1 < size, y0 + 1 < size else { return 0 }
      let fx = gx - Double(x0), fy = gy - Double(y0), b = y0 * size + x0
      return Double(h[b]) * (1 - fx) * (1 - fy) + Double(h[b + 1]) * fx * (1 - fy)
        + Double(h[b + size]) * (1 - fx) * fy + Double(h[b + size + 1]) * fx * fy
    }

    /// Mean on the outline minus the mean of the outline moved `offsetM` in and out.
    func ridge(_ t: OutlineTemplate, center: SIMD2<Double>, halfLengthM: Double, offsetM: Double) -> Double {
      var on = 0.0, beside = 0.0
      for k in t.directions.indices {
        let r = halfLengthM * t.unitRadii[k], d = t.directions[k]
        on += self(center + r * d)
        beside += self(center + (r - offsetM) * d) + self(center + (r + offsetM) * d)
      }
      return (on - 0.5 * beside) / Double(t.directions.count)
    }
  }

  private var outlineExtent: Double {
    config.maxRadiusM * 1.45 + config.centerSearchM + config.outlineRidgeOffsetM + 4 * config.binM
  }

  // MARK: Vote

  private func outlineVote(_ views: [PreparedView], seed: SIMD2<Double>) -> (params: [Double], score: Double)? {
    let bin = config.binM, extent = outlineExtent
    let size = Int((2 * extent / bin).rounded(.up)) + 1
    let sizes = stride(from: config.minRadiusM, through: config.maxRadiusM + 1e-9, by: config.outlineSizeStepM).map { $0 }
    let steps = Int((config.centerSearchM / config.outlineCenterStepM).rounded())
    let offsets = (-steps...steps).map { Double($0) * config.outlineCenterStepM }
    var templates: [OutlineTemplate] = []
    for aspect in config.outlineAspects {
      // A square repeats every quarter turn, a rectangle every half turn.
      let period = aspect >= 0.999 ? Double.pi / 2 : Double.pi
      for rotation in stride(from: 0, to: period - 1e-9, by: config.outlineRotationStepRad) {
        templates.append(OutlineTemplate(aspect: aspect, rotationRad: rotation, exponent: config.outlineCoarseExponent,
                                         samples: config.outlineSamples))
      }
    }
    let heights = stride(from: 0.0, through: config.maxHeightM + 1e-9, by: config.heightStepM).map { $0 }
    typealias Best = (score: Double, params: [Double])
    var perHeight = [[Best]](repeating: [], count: heights.count)
    let config = config
    perHeight.withUnsafeMutableBufferPointer { results in
      let results = results
      DispatchQueue.concurrentPerform(iterations: heights.count) { hi in
        var histogram = Self.histogram(views, heightM: heights[hi], seed: seed, extent: extent, size: size, binM: bin)
        for _ in 0..<config.outlineSmoothingPasses { Self.smooth(&histogram, size: size) }
        var best = [Best](repeating: (-.infinity, []), count: sizes.count)
        histogram.withUnsafeBufferPointer { h in
          let sampler = HistogramSampler(h: h, size: size, binM: bin, extent: extent)
          for dz in offsets {
            for dx in offsets {
              let center = SIMD2(dx, dz)
              for t in templates {
                for (i, s) in sizes.enumerated() {
                  let score = sampler.ridge(t, center: center, halfLengthM: s, offsetM: config.outlineRidgeOffsetM)
                  if score > best[i].score {
                    best[i] = (score, [seed.x + dx, seed.y + dz, s, s * t.aspect, t.rotationRad, t.exponent, heights[hi]])
                  }
                }
              }
            }
          }
        }
        results[hi] = best
      }
    }
    let best: [Best] = sizes.indices.map { i in perHeight.map { $0[i] }.max { $0.score < $1.score }! }
    let candidates = best.indices.filter { best[$0].score > 0 }
    guard let top = candidates.map({ best[$0].score }).max() else { return nil }
    // Outermost local maximum nearly as strong as the best: the rim, not a well or food.
    let peaks = candidates.filter { i in
      best[i].score >= config.outermostScoreFraction * top
        && best[i].score >= best[max(i - 1, 0)].score && best[i].score >= best[min(i + 1, best.count - 1)].score
    }
    guard let rim = peaks.max() else { return nil }
    return (best[rim].params, best[rim].score)
  }

  // MARK: Fine grid

  private func outlineGrid(_ views: [PreparedView], seed: SIMD2<Double>, around p: [Double]) -> (params: [Double], score: Double) {
    let bin = config.binM, extent = outlineExtent
    let size = Int((2 * extent / bin).rounded(.up)) + 1
    let heights = [-0.004, -0.002, 0, 0.002, 0.004].map { p[6] + $0 }.filter { $0 >= 0 && $0 <= config.maxHeightM }
    let shifts = [-0.006, -0.003, 0, 0.003, 0.006]
    let rotations = [-6.0, -3, 0, 3, 6].map { p[4] + $0 * .pi / 180 }
    let lengths = stride(from: -0.006, through: 0.0061, by: 0.002).map { p[2] + $0 }.filter { $0 > 0.02 }
    let aspect = p[3] / p[2]
    let aspects = aspect >= 0.999 ? [1.0] : [aspect - 0.05, aspect, aspect + 0.05]
    let templates = rotations.flatMap { r in aspects.flatMap { a in [3.0, 4.5, 6, 9, 14].map {
      OutlineTemplate(aspect: a, rotationRad: r, exponent: $0, samples: 96)
    } } }
    var results = [(score: Double, params: [Double])](repeating: (-.infinity, p), count: heights.count)
    results.withUnsafeMutableBufferPointer { out in
      let out = out
      DispatchQueue.concurrentPerform(iterations: heights.count) { hi in
        var histogram = Self.histogram(views, heightM: heights[hi], seed: seed, extent: extent, size: size, binM: bin)
        Self.smooth(&histogram, size: size)
        var best: (score: Double, params: [Double]) = (-.infinity, p)
        histogram.withUnsafeBufferPointer { h in
          let sampler = HistogramSampler(h: h, size: size, binM: bin, extent: extent)
          for dz in shifts {
            for dx in shifts {
              let center = SIMD2(p[0] + dx - seed.x, p[1] + dz - seed.y)
              for t in templates {
                for length in lengths {
                  let score = sampler.ridge(t, center: center, halfLengthM: length, offsetM: 0.005)
                  if score > best.score {
                    best = (score, [p[0] + dx, p[1] + dz, length, length * t.aspect, t.rotationRad, t.exponent, heights[hi]])
                  }
                }
              }
            }
          }
        }
        out[hi] = best
      }
    }
    let best = results.max { $0.score < $1.score }
    return (best?.params ?? p, best?.score ?? 0)
  }

  // MARK: Refine

  /// Mean normalized gradient across the projected outline, over all views (as for circles).
  func outlineSupport(_ views: [PreparedView], frame: PlaneFrame, params p: [Double], samples: Int) -> Double {
    let outline = RimOutline(halfLengthM: p[2], halfWidthM: p[3], rotationRad: p[4], exponent: p[5])
    let center = SIMD2(p[0], p[1]), heightM = p[6]
    let points = (0..<samples).map { i -> (SIMD3<Double>, SIMD3<Double>) in
      let a = 2 * Double.pi * Double(i) / Double(samples)
      let r = outline.radiusM(towardRad: a)
      let b = a + 0.002 / max(r, 0.01)
      return (frame.world(center + r * SIMD2(cos(a), sin(a)), heightM: heightM),
              frame.world(center + outline.radiusM(towardRad: b) * SIMD2(cos(b), sin(b)), heightM: heightM))
    }
    var total = 0.0, valid = 0
    for view in views {
      for (point, ahead) in points {
        guard let p0 = view.keyframe.projectPx(point), let p1 = view.keyframe.projectPx(ahead),
              let g = view.gradient(at: p0) else { continue }
        let tangent = p1 - p0, length = simd_length(tangent)
        guard length > 1e-9 else { continue }
        let normal = SIMD2(-tangent.y, tangent.x) / length
        total += min(1, abs(simd_dot(g, normal)) / view.gradientScale)
        valid += 1
      }
    }
    let expected = views.count * samples
    guard valid > 0 else { return 0 }
    return total / Double(valid) * min(1, Double(valid) / (0.3 * Double(expected)))
  }

  private func refineOutline(_ views: [PreparedView], frame: PlaneFrame, from initial: [Double]) -> (params: [Double], support: Double) {
    let samples = 2 * config.ringSamples
    let window = config.refineWindowM
    let result = Numerics.nelderMead(initial: initial, steps: [0.003, 0.003, 0.003, 0.003, 0.04, 1.0, 0.003],
                                     maxEvaluations: 500) { p in
      guard abs(p[0] - initial[0]) <= window, abs(p[1] - initial[1]) <= window,
            abs(p[2] - initial[2]) <= window, abs(p[3] - initial[3]) <= window,
            abs(p[4] - initial[4]) <= 0.15, p[5] >= 2, p[5] <= 20, abs(p[6] - initial[6]) <= window,
            min(p[2], p[3]) >= 0.6 * config.minRadiusM, max(p[2], p[3]) <= config.maxRadiusM * 1.05,
            p[6] >= 0, p[6] <= config.maxHeightM else { return 1 }
      return -outlineSupport(views, frame: frame, params: p, samples: samples)
    }
    let initialSupport = outlineSupport(views, frame: frame, params: initial, samples: samples)
    return -result.value >= initialSupport ? (result.params, -result.value) : (initial, initialSupport)
  }
}
