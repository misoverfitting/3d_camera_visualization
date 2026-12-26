import XCTest
import simd
@testable import MealScan

/// Rendered grayscale images of a dish on a textured table, seen from an orbit.
/// The dish is a cylinder: a flat top at the rim height (lip, then a darker well and
/// optional food inside it) over a darker side wall.
struct DishImageScene {
  var radiusM: Double
  var rimHeightM: Double
  var wellRadiusM: Double
  var food: (center: SIMD2<Double>, radiusM: Double)? = nil
  /// A non-round dish: this outline replaces the circle of `radiusM`, and the well is the
  /// outline scaled by wellRadiusM / radiusM.
  var outline: RimOutline? = nil

  func inside(_ p: SIMD2<Double>, scale: Double = 1) -> Bool {
    simd_length(p) <= scale * (outline?.radiusM(towardRad: atan2(p.y, p.x)) ?? radiusM)
  }

  func intensity(_ ray: Ray, frame: PlaneFrame, center: SIMD2<Double>) -> Float {
    let o = frame.coordinates(ray.originWorld) - center, oh = frame.height(ray.originWorld)
    let d = SIMD2(simd_dot(ray.directionWorld, frame.x), simd_dot(ray.directionWorld, frame.z))
    let dh = simd_dot(ray.directionWorld, frame.normal)
    guard dh < 0 else { return 0.5 }
    if let outline {
      // March down from above the highest rim. The dish's top surface rises like its rim
      // (RimOutline.riseM), so curved-up sides stand above the ends; below it is side wall.
      let stepM = 0.0005, topM = rimHeightM + outline.maxRiseM + 0.001
      var h = topM
      while h > 0 {
        let q = o + (h - oh) / dh * d
        if inside(q) {
          let surfaceM = rimHeightM + outline.riseM(atOffset: q)
          if h <= surfaceM {
            guard surfaceM - h < 2 * stepM else { return 0.6 }
            if let food, simd_distance(q, food.center) <= food.radiusM { return 0.35 }
            return inside(q, scale: wellRadiusM / radiusM) ? 0.78 : 0.93
          }
        }
        h -= stepM
      }
      return tableIntensity(o + (0 - oh) / dh * d + center)
    }
    let top = o + (rimHeightM - oh) / dh * d
    if inside(top) {
      if let food, simd_distance(top, food.center) <= food.radiusM { return 0.35 }
      return inside(top, scale: wellRadiusM / radiusM) ? 0.78 : 0.93
    }
    // Side wall: first hit of the cylinder below the rim.
    let a = simd_dot(d, d), b = 2 * simd_dot(o, d), c = simd_dot(o, o) - radiusM * radiusM
    let disc = b * b - 4 * a * c
    if disc >= 0 {
      let t = (-b - disc.squareRoot()) / (2 * a)
      let h = oh + t * dh
      if t > 0, h >= 0, h <= rimHeightM { return 0.6 }
    }
    return tableIntensity(o + (0 - oh) / dh * d + center)
  }

  func tableIntensity(_ table: SIMD2<Double>) -> Float {
    // Blocky texture: plenty of straight clutter edges at table height.
    let cell = SIMD2<Int>(Int((table.x / 0.017).rounded(.down)), Int((table.y / 0.023).rounded(.down)))
    var hash = UInt64(bitPattern: Int64(cell.x &* 73_856_093 ^ cell.y &* 19_349_663))
    hash = (hash ^ (hash >> 13)) &* 0x5bd1e995
    return 0.22 + 0.2 * Float(hash % 1000) / 1000
  }

  func render(_ keyframe: Keyframe, noise: inout GaussianNoise) -> GrayImage {
    let k = keyframe.intrinsics, frame = PlaneFrame(Synthetic.table)
    let center = frame.coordinates(Synthetic.dishCenter)
    var pixels = [Float](repeating: 0, count: k.widthPx * k.heightPx)
    for y in 0..<k.heightPx {
      for x in 0..<k.widthPx {
        let value = intensity(keyframe.rayWorld(throughPx: SIMD2(Double(x), Double(y))), frame: frame, center: center)
        pixels[y * k.widthPx + x] = 255 * (value + Float(noise.next(sigma: 0.01)))
      }
    }
    return GrayImage(widthPx: k.widthPx, heightPx: k.heightPx, pixels: pixels)
  }
}

final class OrbitTests: XCTestCase {
  static let small = Synthetic.rgb.scaled(toWidthPx: 480, heightPx: 360)

  /// Orbit keyframes looking at the dish: an overhead view plus rings at two elevations.
  static func orbit(distanceM: Double = 0.4) -> [Keyframe] {
    var eyes: [SIMD3<Double>] = [SIMD3(0.01, distanceM, 0.0)]
    for (elevationDeg, count) in [(60.0, 5), (35.0, 6)] {
      for i in 0..<count {
        let azimuth = 2 * .pi * Double(i) / Double(count) + elevationDeg
        let e = elevationDeg * .pi / 180
        eyes.append(distanceM * SIMD3(cos(e) * cos(azimuth), sin(e), cos(e) * sin(azimuth)))
      }
    }
    return eyes.enumerated().map { i, offset in
      Keyframe(id: i, timestampS: Double(i), intrinsics: small,
               worldFromCamera: Synthetic.pose(eye: Synthetic.dishCenter + offset, target: Synthetic.dishCenter))
    }
  }

  func fit(_ scene: DishImageScene, seedOffset: SIMD3<Double>) throws -> EdgeRimFit {
    var noise = GaussianNoise(seed: 7)
    let views = Self.orbit().map { EdgeView(keyframe: $0, image: scene.render($0, noise: &noise)) }
    return try EdgeRimFitter().fit(views, tablePlane: Synthetic.table, seedWorld: Synthetic.dishCenter + seedOffset).get()
  }

  func assertRim(_ fit: EdgeRimFit, radiusM: Double, heightM: Double, file: StaticString = #filePath, line: UInt = #line) {
    let rim = fit.rim
    XCTAssertEqual(rim.diameterM, 2 * radiusM, accuracy: 0.004, "diameter", file: file, line: line)
    XCTAssertEqual(rim.heightM, heightM, accuracy: 0.004, "height", file: file, line: line)
    XCTAssertLessThan(simd_distance(Synthetic.table.coordinates2D(rim.centerWorld),
                                    Synthetic.table.coordinates2D(Synthetic.dishCenter)), 0.004, "center", file: file, line: line)
    XCTAssertEqual(rim.method, .orbitEdges, file: file, line: line)
  }

  func testEdgeFitFindsPlateRimNotWellOrFood() throws {
    let plate = DishImageScene(radiusM: 0.13, rimHeightM: 0.02, wellRadiusM: 0.09, food: (SIMD2(0.02, -0.01), 0.045))
    let fit = try fit(plate, seedOffset: SIMD3(0.03, 0, -0.02))
    assertRim(fit, radiusM: 0.13, heightM: 0.02)
    XCTAssertGreaterThan(fit.edgeSupport, 0.3)
  }

  func assertOutline(_ fit: EdgeRimFit, _ truth: RimOutline, heightM: Double,
                     file: StaticString = #filePath, line: UInt = #line) {
    guard let outline = fit.rim.outline else { return XCTFail("expected a non-round outline", file: file, line: line) }
    XCTAssertEqual(outline.halfLengthM, truth.halfLengthM, accuracy: 0.004, "half-length", file: file, line: line)
    XCTAssertEqual(outline.halfWidthM, truth.halfWidthM, accuracy: 0.004, "half-width", file: file, line: line)
    // Compare outlines, not parameters: a square's rotation repeats every quarter turn.
    let worst = (0..<72).map { i -> Double in
      let a = Double(i) * .pi / 36
      return abs(outline.radiusM(towardRad: a) - truth.radiusM(towardRad: a))
    }.max()!
    XCTAssertLessThan(worst, 0.005, "outline", file: file, line: line)
    // Rim height all the way round (the base height and the rises trade off against each other).
    for i in 0..<16 {
      let angle = Double(i) * .pi / 8
      XCTAssertEqual(fit.rim.heightM(towardRad: angle), heightM + truth.riseM(towardRad: angle), accuracy: 0.004,
                     "height toward \(i * 360 / 16)°", file: file, line: line)
    }
    XCTAssertLessThan(simd_distance(Synthetic.table.coordinates2D(fit.rim.centerWorld),
                                    Synthetic.table.coordinates2D(Synthetic.dishCenter)), 0.004, "center", file: file, line: line)
    XCTAssertEqual(fit.rim.radiusM, truth.circumscribedRadiusM, accuracy: 0.006, "circumscribed radius", file: file, line: line)
  }

  func testEdgeFitFindsSquarePlate() throws {
    let square = RimOutline(halfLengthM: 0.11, halfWidthM: 0.11, rotationRad: 20 * .pi / 180, exponent: 8)
    let plate = DishImageScene(radiusM: 0.11, rimHeightM: 0.025, wellRadiusM: 0.08,
                               food: (SIMD2(0.02, -0.01), 0.04), outline: square)
    let fit = try fit(plate, seedOffset: SIMD3(0.03, 0, -0.02))
    assertOutline(fit, square, heightM: 0.025)
    XCTAssertGreaterThan(fit.edgeSupport, 0.3)
  }

  func testEdgeFitFindsRectangularPlate() throws {
    let rectangle = RimOutline(halfLengthM: 0.13, halfWidthM: 0.09, rotationRad: -30 * .pi / 180, exponent: 6)
    let plate = DishImageScene(radiusM: 0.13, rimHeightM: 0.02, wellRadiusM: 0.1, outline: rectangle)
    assertOutline(try fit(plate, seedOffset: SIMD3(-0.02, 0, 0.03)), rectangle, heightM: 0.02)
  }

  func testEdgeFitFindsNearlySquareRectangle() throws {
    // Between the vote's length:width ratios; an earlier version put the long sides on the well.
    let rectangle = RimOutline(halfLengthM: 0.12, halfWidthM: 0.10, rotationRad: 0.2, exponent: 8)
    let plate = DishImageScene(radiusM: 0.12, rimHeightM: 0.015, wellRadiusM: 0.09, outline: rectangle)
    assertOutline(try fit(plate, seedOffset: .zero), rectangle, heightM: 0.015)
  }

  func testEdgeFitFindsPlateWithRaisedSides() throws {
    // Two sides curve up 2.5 cm above the ends. A level outline put those sides too far out.
    let plate = RimOutline(halfLengthM: 0.12, halfWidthM: 0.10, rotationRad: -0.3, exponent: 8,
                           riseAlongWidthM: 0.025, riseExponent: 3)
    let scene = DishImageScene(radiusM: 0.12, rimHeightM: 0.015, wellRadiusM: 0.09, outline: plate)
    assertOutline(try fit(scene, seedOffset: SIMD3(0.01, 0, 0.01)), plate, heightM: 0.015)
  }

  // MARK: Free-form outlines

  /// A rectangle with straight sides and round corners (a superellipse only approximates it).
  static func roundedRectangle(halfLengthM a: Double, halfWidthM b: Double, cornerM rc: Double, rotationRad: Double) -> RimOutline {
    func inside(_ p: SIMD2<Double>) -> Bool {
      let q = SIMD2(abs(p.x) - (a - rc), abs(p.y) - (b - rc))
      return simd_length(simd_max(q, .zero)) + min(max(q.x, q.y), 0) - rc <= 0
    }
    return RimOutline(radiiM: (0..<360).map { i in
      let angle = Double(i) * .pi / 180 - rotationRad, d = SIMD2(cos(angle), sin(angle))
      var lo = 0.0, hi = 0.5
      for _ in 0..<50 { let mid = (lo + hi) / 2; if inside(mid * d) { lo = mid } else { hi = mid } }
      return lo
    })
  }

  /// Outline points in the table plane about the dish center.
  func points(_ outline: RimOutline, center: SIMD2<Double> = .zero) -> [SIMD2<Double>] {
    (0..<360).map { i in
      let a = Double(i) * .pi / 180
      return center + outline.radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
    }
  }

  /// Every point of each outline within `toleranceM` of the other, and the rim height round it.
  func assertSameShape(_ fit: EdgeRimFit, _ truth: RimOutline, heightM: Double, toleranceM: Double = 0.004,
                       file: StaticString = #filePath, line: UInt = #line) {
    guard let outline = fit.rim.outline else { return XCTFail("expected a non-round outline", file: file, line: line) }
    let center = Synthetic.table.coordinates2D(fit.rim.centerWorld) - Synthetic.table.coordinates2D(Synthetic.dishCenter)
    let found = points(outline, center: center), expected = points(truth)
    func worst(_ a: [SIMD2<Double>], _ b: [SIMD2<Double>]) -> Double { a.map { p in b.map { simd_distance(p, $0) }.min()! }.max()! }
    XCTAssertLessThan(max(worst(found, expected), worst(expected, found)), toleranceM, "outline", file: file, line: line)
    for i in 0..<16 {
      let a = Double(i) * .pi / 8, p = center + outline.radiusM(towardRad: a) * SIMD2(cos(a), sin(a))
      XCTAssertEqual(fit.rim.heightM(towardRad: a), heightM + truth.riseM(towardRad: atan2(p.y, p.x)), accuracy: 0.004,
                     "height toward \(i * 360 / 16)°", file: file, line: line)
    }
  }

  func testEdgeFitFindsStraightSidedRectangle() throws {
    // A deep rectangular basket: straight sides, 3 cm corners, 5 cm tall.
    let basket = Self.roundedRectangle(halfLengthM: 0.12, halfWidthM: 0.08, cornerM: 0.03, rotationRad: 0.4)
    let scene = DishImageScene(radiusM: 0.12, rimHeightM: 0.05, wellRadiusM: 0.1, outline: basket)
    let fit = try fit(scene, seedOffset: SIMD3(0.02, 0, -0.01))
    assertSameShape(fit, basket, heightM: 0.05, toleranceM: 0.003)
  }

  func testEdgeFitFindsSquarePlateWithSharpCorners() throws {
    let square = Self.roundedRectangle(halfLengthM: 0.11, halfWidthM: 0.11, cornerM: 0.012, rotationRad: -0.25)
    let scene = DishImageScene(radiusM: 0.11, rimHeightM: 0.02, wellRadiusM: 0.085, food: (SIMD2(0.02, -0.01), 0.04),
                               outline: square)
    assertSameShape(try fit(scene, seedOffset: SIMD3(-0.02, 0, 0.02)), square, heightM: 0.02, toleranceM: 0.003)
  }

  func testEdgeFitFindsAnyShape() throws {
    // A rounded triangle and an egg-shaped dish: neither is a superellipse.
    let triangle = RimOutline(radiiM: (0..<360).map { 0.105 + 0.02 * cos(3 * (Double($0) * .pi / 180 - 0.3)) })
    let tri = DishImageScene(radiusM: 0.125, rimHeightM: 0.02, wellRadiusM: 0.1, outline: triangle)
    assertSameShape(try fit(tri, seedOffset: SIMD3(0.02, 0, 0.01)), triangle, heightM: 0.02)
    let egg = RimOutline(radiiM: (0..<360).map { i in let a = Double(i) * .pi / 180; return 0.1 + 0.018 * cos(a) + 0.01 * cos(2 * a) })
    let eggScene = DishImageScene(radiusM: 0.128, rimHeightM: 0.025, wellRadiusM: 0.1, outline: egg)
    assertSameShape(try fit(eggScene, seedOffset: SIMD3(-0.01, 0, 0.02)), egg, heightM: 0.025)
  }

  func testFreeformOutlineGeometry() {
    let circle = RimOutline(radiiM: [Double](repeating: 0.1, count: 36))
    XCTAssertEqual(circle.radiusM(towardRad: 0.123), 0.1, accuracy: 1e-12)
    XCTAssertEqual(circle.areaM2, .pi * 0.01, accuracy: 1e-9)
    XCTAssertTrue(circle.isRound)
    XCTAssertTrue(circle.isLevel)
    let rect = Self.roundedRectangle(halfLengthM: 0.12, halfWidthM: 0.08, cornerM: 0.03, rotationRad: 0.4)
    XCTAssertEqual(rect.halfLengthM, 0.12, accuracy: 0.0005)
    XCTAssertEqual(rect.halfWidthM, 0.08, accuracy: 0.0005)
    XCTAssertEqual(remainder(rect.rotationRad - 0.4, .pi), 0, accuracy: 0.01)
    XCTAssertEqual(rect.areaM2, 4 * 0.12 * 0.08 - (4 - .pi) * 0.03 * 0.03, accuracy: 2e-5)
    let raised = RimOutline(radiiM: [Double](repeating: 0.1, count: 8), risesM: [0, 0.01, 0.02, 0.01, 0, 0.01, 0.02, 0.01])
    XCTAssertEqual(raised.riseM(towardRad: .pi / 2), 0.02, accuracy: 1e-12)
    XCTAssertEqual(raised.riseM(atOffset: SIMD2(0, 0.05)), 0.02 * pow(0.5, 4), accuracy: 1e-12)
    XCTAssertFalse(raised.isLevel)
    // Re-centering a circle drawn about an off-center point.
    let off = SIMD2(0.01, -0.02)
    let radii = (0..<72).map { k -> Double in
      // Distance from `off` to the circle of radius 0.1 about the origin, toward angle k.
      let u = SIMD2(cos(2 * Double.pi * Double(k) / 72), sin(2 * Double.pi * Double(k) / 72)), b = simd_dot(off, u)
      return -b + (b * b - simd_length_squared(off) + 0.01).squareRoot()
    }
    let (center, recentered, _) = EdgeRimFitter.recenter(start: off, radii: radii, heights: [Double](repeating: 0.02, count: 72))
    XCTAssertLessThan(simd_length(center), 0.0005)
    XCTAssertEqual(recentered.max()!, 0.1, accuracy: 0.0005)
    XCTAssertEqual(recentered.min()!, 0.1, accuracy: 0.0005)
  }

  func testTableCheckFindsTheRealTable() throws {
    // The tracked plane is 12 mm above (then 9 mm below) the real table; the photos say so.
    let bowl = DishImageScene(radiusM: 0.09, rimHeightM: 0.05, wellRadiusM: 0.075)
    var noise = GaussianNoise(seed: 3)
    let views = Self.orbit().map { EdgeView(keyframe: $0, image: bowl.render($0, noise: &noise)) }
    for offset in [0.012, -0.009] {
      let tracked = Synthetic.table.offset(byM: offset)
      let rim = RimEstimate(centerWorld: Synthetic.dishCenter + 0.05 * Synthetic.table.normalWorld, radiusM: 0.09, heightM: 0.05 - offset,
                            radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0, method: .orbitEdges, viewCount: views.count, confidence: 1)
      let check = try XCTUnwrap(TableHeightCheck.measure(views, tablePlane: tracked, rim: rim))
      XCTAssertEqual(check.offsetM, -offset, accuracy: 0.0015)
      let (table, corrected) = TableHeightCheck.corrected(tablePlane: tracked, rim: rim, by: check)
      XCTAssertEqual(corrected.heightM, 0.05, accuracy: 0.0015)
      XCTAssertEqual(table.signedDistanceM(Synthetic.dishCenter), 0, accuracy: 0.0015)
    }
  }

  func testEdgeFitKeepsRoundPlatesRound() throws {
    let plate = DishImageScene(radiusM: 0.13, rimHeightM: 0.02, wellRadiusM: 0.09, food: (SIMD2(0.02, -0.01), 0.045))
    XCTAssertNil(try fit(plate, seedOffset: SIMD3(0.03, 0, -0.02)).rim.outline)
  }

  func testEdgeFitMeasuresDeepBowlHeight() throws {
    let bowl = DishImageScene(radiusM: 0.08, rimHeightM: 0.06, wellRadiusM: 0.07)
    assertRim(try fit(bowl, seedOffset: SIMD3(-0.02, 0, 0.02)), radiusM: 0.08, heightM: 0.06)
  }

  func testEdgeFitNeedsViews() {
    let views = Self.orbit().prefix(2).map { EdgeView(keyframe: $0, image: GrayImage(widthPx: 480, heightPx: 360, pixels: .init(repeating: 0, count: 480 * 360))) }
    guard case .failure(.insufficientViews) = EdgeRimFitter().fit(Array(views), tablePlane: Synthetic.table, seedWorld: Synthetic.dishCenter) else {
      return XCTFail("expected insufficientViews")
    }
  }

  func testEdgeFitRejectsVerticalOnlyCameraTravelBeforeEstimatingHeight() {
    let views = (0..<4).map { i in
      let frame = Synthetic.keyframe(id: i, offset: SIMD3(0.02, 0, 0.03), heightM: 0.3 + Double(i) * 0.05, intrinsics: Self.small)
      return EdgeView(keyframe: frame, image: GrayImage(widthPx: 480, heightPx: 360, pixels: .init(repeating: 0, count: 480 * 360)))
    }
    guard case .failure(.insufficientBaseline) = EdgeRimFitter().fit(views, tablePlane: Synthetic.table, seedWorld: Synthetic.dishCenter) else {
      return XCTFail("An orbit needs horizontal travel before reporting a rim height")
    }
  }

  func testOrbitSelectorSpreadsKeyframesAndTracksCoverage() {
    var selector = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table)
    let views = Self.orbit()
    XCTAssertNil(selector.consider(views[1], angularSpeedDegS: 5, speedMS: 0.05))
    XCTAssertEqual(selector.consider(views[1], angularSpeedDegS: 5, speedMS: 0.05), .redundant)
    XCTAssertEqual(selector.consider(views[2], angularSpeedDegS: 90, speedMS: 0.05), .moving)
    for view in views.dropFirst(2) { XCTAssertNil(selector.consider(view, angularSpeedDegS: 5, speedMS: 0.05)) }
    XCTAssertEqual(selector.coverage, 11.0 / 24, accuracy: 1e-9)
    // A camera looking away from the dish is rejected.
    let away = Keyframe(id: 99, timestampS: 0, intrinsics: Self.small, worldFromCamera: Synthetic.pose(
      eye: Synthetic.dishCenter + SIMD3(0, 0.4, 0.2), target: Synthetic.dishCenter + SIMD3(0, 0.4, 1)))
    XCTAssertEqual(selector.consider(away, angularSpeedDegS: 0, speedMS: 0), .outOfFrame)
  }

  private func orbitView(azimuth: Double, elevation: Double, id: Int = 0) -> Keyframe {
    let a = azimuth * .pi / 180, e = elevation * .pi / 180
    let offset = 0.4 * SIMD3(cos(e) * cos(a), sin(e), cos(e) * sin(a))
    return Keyframe(id: id, timestampS: Double(id), intrinsics: Self.small,
                    worldFromCamera: Synthetic.pose(eye: Synthetic.dishCenter + offset, target: Synthetic.dishCenter))
  }

  func testLocalSweepsCannotSpendBudgetOnOccupiedCells() {
    var selector = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table)
    XCTAssertNil(selector.consider(orbitView(azimuth: 5, elevation: 20), angularSpeedDegS: 0, speedMS: 0))
    // More than 8 degrees away, but still the same cell.
    var refresh = selector
    XCTAssertNil(refresh.consider(orbitView(azimuth: 20, elevation: 20), angularSpeedDegS: 0, speedMS: 0))
    XCTAssertEqual(refresh.replacementIndex, 0)
    XCTAssertEqual(refresh.coverage, selector.coverage)
    XCTAssertEqual(refresh.directions.count, 1)
    // Discard a refresh when its image is not sharper, as the capture layer does.
    XCTAssertEqual(selector.directions.count, 1)
    for _ in 0..<40 {
      refresh = selector
      _ = refresh.consider(orbitView(azimuth: 20, elevation: 30), angularSpeedDegS: 0, speedMS: 0)
    }
    XCTAssertEqual(selector.directions.count, 1)
    XCTAssertNil(selector.consider(orbitView(azimuth: 50, elevation: 30), angularSpeedDegS: 0, speedMS: 0))
  }

  func testHighOrbitNeedsLowerViewsToComplete() {
    var selector = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table)
    for i in 0..<12 {
      XCTAssertNil(selector.consider(orbitView(azimuth: Double(i) * 30 + 15, elevation: 60), angularSpeedDegS: 0, speedMS: 0))
    }
    XCTAssertEqual(selector.coverage, 0.5, accuracy: 1e-9)
    XCTAssertEqual(selector.coveredCellsByBand, [0, 12])
    XCTAssertFalse(selector.hasEnoughViews)
    for i in 0..<4 {
      XCTAssertNil(selector.consider(orbitView(azimuth: Double(i) * 30 + 15, elevation: 30), angularSpeedDegS: 0, speedMS: 0))
    }
    XCTAssertTrue(selector.hasEnoughViews)
  }

  func testCrossingBandBoundaryStillRequiresAngularSeparation() {
    var selector = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table)
    XCTAssertNil(selector.consider(orbitView(azimuth: 15, elevation: 44), angularSpeedDegS: 0, speedMS: 0))
    XCTAssertEqual(selector.consider(orbitView(azimuth: 15, elevation: 46), angularSpeedDegS: 0, speedMS: 0), .redundant)
    XCTAssertNil(selector.consider(orbitView(azimuth: 15, elevation: 60), angularSpeedDegS: 0, speedMS: 0))
    XCTAssertEqual(selector.coveredCellsByBand, [1, 1])
  }

  func testCapacityIsReportedEvenForRedundantOrMovingPose() {
    var config = PipelineConfig.Orbit()
    config.maxKeyframes = 1
    var selector = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table, config: config)
    let view = orbitView(azimuth: 15, elevation: 30)
    XCTAssertNil(selector.consider(view, angularSpeedDegS: 0, speedMS: 0))
    XCTAssertTrue(selector.isFull)
    XCTAssertEqual(selector.consider(view, angularSpeedDegS: 90, speedMS: 1), .full)
  }

  func testDiscardedImageReservationDoesNotConsumeCoverage() {
    var committed = OrbitSelector(targetWorld: Synthetic.dishCenter, tablePlane: Synthetic.table)
    let view = orbitView(azimuth: 15, elevation: 30)
    var tentative = committed
    XCTAssertNil(tentative.consider(view, angularSpeedDegS: 0, speedMS: 0))
    // The image failed: leave committed untouched. The same candidate remains eligible.
    XCTAssertEqual(committed.coverage, 0)
    XCTAssertTrue(committed.directions.isEmpty)
    tentative = committed
    XCTAssertNil(tentative.consider(view, angularSpeedDegS: 0, speedMS: 0))
    committed = tentative  // Successful image build.
    XCTAssertEqual(committed.coverage, 1.0 / 24, accuracy: 1e-9)
    XCTAssertEqual(committed.directions.count, 1)
  }

  func testProbeSpotsSitInsideRimOnTheSurface() {
    let rim = RimEstimate(centerWorld: Synthetic.dishCenter + SIMD3(0, 0.02, 0), radiusM: 0.13, heightM: 0.02,
                          radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0,
                          method: .orbitEdges, viewCount: 12, confidence: 1)
    // Surface points 15 mm up, only on the +X half of the plate; unmeasured spots borrow their height.
    let center = Synthetic.table.coordinates2D(Synthetic.dishCenter)
    let points = stride(from: 0.0, to: 0.12, by: 0.004).flatMap { x in
      stride(from: -0.12, to: 0.12, by: 0.004).map { z in Synthetic.table.pointWorld(at: center + SIMD2(x, z), heightM: 0.015) }
    }
    let spots = ProbeRing.spots(rim: rim, tablePlane: Synthetic.table, surfacePointsWorld: points)
    XCTAssertEqual(spots.count, 8)
    for spot in spots {
      let offset = Synthetic.table.coordinates2D(spot.positionWorld) - center
      XCTAssertEqual(simd_length(offset), 0.13 - 0.0254, accuracy: 1e-9)
      if offset.x > 0.01 {
        XCTAssertTrue(spot.measuredSurface); XCTAssertEqual(spot.surfaceHeightM, 0.015, accuracy: 1e-9)
      } else if offset.x < -0.02 {
        XCTAssertFalse(spot.measuredSurface); XCTAssertEqual(spot.surfaceHeightM, 0.015, accuracy: 1e-9)
      }
      XCTAssertEqual(Synthetic.table.signedDistanceM(spot.positionWorld), spot.surfaceHeightM, accuracy: 1e-9)
    }
    // With no points at all, the fallback plate-floor height is used.
    XCTAssertEqual(ProbeRing.spots(rim: rim, tablePlane: Synthetic.table).map(\.surfaceHeightM), Array(repeating: 0.008, count: 8))
  }

  func testRimOutlineGeometry() {
    let circle = RimOutline.circle(radiusM: 0.1)
    XCTAssertEqual(circle.radiusM(towardRad: 0.7), 0.1, accuracy: 1e-12)
    XCTAssertEqual(circle.areaM2, .pi * 0.01, accuracy: 1e-12)
    XCTAssertTrue(circle.isRound)
    let square = RimOutline(halfLengthM: 0.1, halfWidthM: 0.1, rotationRad: 0, exponent: 40)
    XCTAssertEqual(square.radiusM(towardRad: 0), 0.1, accuracy: 1e-12)
    XCTAssertEqual(square.radiusM(towardRad: .pi / 4), 0.1 * 2.0.squareRoot() * pow(2, -1.0 / 40), accuracy: 1e-9)
    XCTAssertEqual(square.areaM2, 0.04, accuracy: 0.0005)
    XCTAssertFalse(square.isRound)
    // Very large exponents must not underflow to zero or infinity.
    XCTAssertEqual(RimOutline(halfLengthM: 0.1, halfWidthM: 0.05, rotationRad: 0, exponent: 400).radiusM(towardRad: .pi / 2), 0.05, accuracy: 1e-9)
  }

  func testProbeSpotsFollowASquareRim() {
    let square = RimOutline(halfLengthM: 0.1, halfWidthM: 0.1, rotationRad: 0.3, exponent: 8)
    let rim = RimEstimate(centerWorld: Synthetic.dishCenter + SIMD3(0, 0.02, 0), radiusM: square.circumscribedRadiusM, heightM: 0.02,
                          radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0,
                          method: .orbitEdges, viewCount: 12, confidence: 1, outline: square)
    let center = Synthetic.table.coordinates2D(Synthetic.dishCenter)
    let spots = ProbeRing.spots(rim: rim, tablePlane: Synthetic.table)
    XCTAssertEqual(spots.count, 8)
    for spot in spots {
      let offset = Synthetic.table.coordinates2D(spot.positionWorld) - center
      let reach = square.radiusM(towardRad: atan2(offset.y, offset.x))
      XCTAssertEqual(simd_length(offset), reach - 0.0254, accuracy: 1e-9)
      XCTAssertTrue(rim.contains(offset: offset))
    }
    // A point just past a side is outside, though well within the circumscribed radius.
    XCTAssertFalse(rim.contains(offset: 0.105 * SIMD2(cos(0.3), sin(0.3))))
    XCTAssertTrue(rim.contains(offset: 0.095 * SIMD2(cos(0.3), sin(0.3))))
  }
}
