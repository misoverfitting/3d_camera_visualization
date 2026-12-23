import XCTest
import simd
@testable import MealScan

final class FootprintTests: XCTestCase {
  /// A rectangle `length` x `width` (m) on the plane `heightM` above the table, centered
  /// `offset` from the dish center and turned by `angle`, drawn into a grid over `crop`.
  func mask(length: Double, width: Double, angle: Double, offset: SIMD2<Double>, heightM: Double,
            keyframe: Keyframe, crop: ImageCrop, gridW: Int, gridH: Int) -> [Bool] {
    let center = Synthetic.table.coordinates2D(Synthetic.dishCenter) + offset
    let u = SIMD2(cos(angle), sin(angle)), v = SIMD2(-sin(angle), cos(angle))
    let toPlane = crop.planeMapper(keyframe: keyframe, tablePlane: Synthetic.table, heightM: heightM)
    return (0..<(gridW * gridH)).map { i in
      let p = SIMD2((Double(i % gridW) + 0.5) / Double(gridW), (Double(i / gridW) + 0.5) / Double(gridH))
      guard let q = toPlane(p) else { return false }
      let d = q - center
      return abs(simd_dot(d, u)) <= length / 2 && abs(simd_dot(d, v)) <= width / 2
    }
  }

  func testRectangleOnPlateFromAnObliqueView() throws {
    // About 25° off overhead, like the app's food photo.
    let keyframe = Synthetic.keyframe(id: 0, offset: SIMD3(0.12, 0, 0.12))
    let crop = ImageCrop(x0Px: 360, y0Px: 120, widthPx: 1200, heightPx: 1200, rotatedClockwise: true)
    let bits = mask(length: 0.12, width: 0.06, angle: 0.5, offset: SIMD2(0.02, -0.01), heightM: 0.008,
                    keyframe: keyframe, crop: crop, gridW: 256, gridH: 256)
    let footprint = try XCTUnwrap(FootprintMeasurer.measure(
      mask: bits, widthPx: 256, heightPx: 256, planeHeightM: 0.008, heightCorrected: false,
      toPlane: crop.planeMapper(keyframe: keyframe, tablePlane: Synthetic.table, heightM: 0.008)))
    XCTAssertEqual(footprint.areaM2, 0.0072, accuracy: 0.0072 * 0.05)
    XCTAssertEqual(footprint.lengthM, 0.12, accuracy: 0.005)
    XCTAssertEqual(footprint.widthM, 0.06, accuracy: 0.005)
  }

  func testWrongPlaneHeightOverstatesSize() throws {
    // An item top 4 cm up measured on the plate plane looks bigger (rays spread further).
    let keyframe = Synthetic.keyframe(id: 0, offset: SIMD3(0.05, 0, 0.05))
    let crop = ImageCrop(x0Px: 360, y0Px: 120, widthPx: 1200, heightPx: 1200, rotatedClockwise: false)
    let bits = mask(length: 0.08, width: 0.08, angle: 0, offset: .zero, heightM: 0.04, keyframe: keyframe, crop: crop, gridW: 200, gridH: 200)
    func measured(_ h: Double) throws -> Double {
      try XCTUnwrap(FootprintMeasurer.measure(mask: bits, widthPx: 200, heightPx: 200, planeHeightM: h, heightCorrected: h > 0,
        toPlane: crop.planeMapper(keyframe: keyframe, tablePlane: Synthetic.table, heightM: h))).lengthM
    }
    XCTAssertEqual(try measured(0.04), 0.08, accuracy: 0.004)
    XCTAssertGreaterThan(try measured(0), 0.08 * 1.08)
  }

  func testEmptyMaskAndHullHelpers() {
    XCTAssertNil(FootprintMeasurer.measure(mask: [Bool](repeating: false, count: 16), widthPx: 4, heightPx: 4,
                                           planeHeightM: 0, heightCorrected: false) { $0 })
    let square = [SIMD2(0.0, 0), SIMD2(1.0, 0), SIMD2(1.0, 1), SIMD2(0.0, 1), SIMD2(0.5, 0.5)]
    XCTAssertEqual(FootprintMeasurer.convexHull(square).count, 4)
    let (a, b) = FootprintMeasurer.minimumAreaRectangle(FootprintMeasurer.convexHull(square))
    XCTAssertEqual(a, 1, accuracy: 1e-12); XCTAssertEqual(b, 1, accuracy: 1e-12)
  }

  func testLidarHeightCorrectsTheFootprint() throws {
    // An 8 cm square block, 4 cm tall, on a plate whose floor is 6 mm up.
    let rim = RimEstimate(centerWorld: Synthetic.dishCenter + SIMD3(0, 0.02, 0), radiusM: 0.13, heightM: 0.02,
                          radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0, method: .orbitEdges,
                          viewCount: 12, confidence: 1)
    let scene = Synthetic.plate(radiusM: 0.13, rimHeightM: 0.02) { p in abs(p.x) <= 0.04 && abs(p.y) <= 0.04 ? 0.04 : nil }
    let keyframe = Synthetic.keyframe(id: 3, offset: SIMD3(0.04, 0, 0.04), depth: scene)
    let crop = ImageCrop(x0Px: 360, y0Px: 120, widthPx: 1200, heightPx: 1200, rotatedClockwise: true)
    let bits = mask(length: 0.08, width: 0.08, angle: 0, offset: .zero, heightM: 0.04, keyframe: keyframe, crop: crop, gridW: 160, gridH: 160)
    let lidar = try XCTUnwrap(ItemMeasurer.measure(grid: bits, gridW: 160, gridH: 160, crop: crop, keyframe: keyframe,
                                                   tablePlane: Synthetic.table, rim: rim, surfaceHeightM: 0.006))
    XCTAssertEqual(try XCTUnwrap(lidar.heightM), 0.034, accuracy: 0.004)
    XCTAssertTrue(lidar.footprint.heightCorrected)
    // A block's outline is its top, so the halfway plane still reads about 8% large; a pile reads closer.
    XCTAssertEqual(lidar.footprint.lengthM, 0.08, accuracy: 0.08 * 0.10)
    // The block holds 8 x 8 x 3.4 cm = 217.6 cm³ above the plate floor.
    XCTAssertEqual(try XCTUnwrap(lidar.volumeM3) * 1e6, 217.6, accuracy: 217.6 * 0.15)
    XCTAssertEqual(try XCTUnwrap(lidar.meanHeightM), 0.034, accuracy: 0.005)

    var flat = keyframe
    flat.depth = nil
    let plain = try XCTUnwrap(ItemMeasurer.measure(grid: bits, gridW: 160, gridH: 160, crop: crop, keyframe: flat,
                                                   tablePlane: Synthetic.table, rim: rim, surfaceHeightM: 0.006))
    XCTAssertNil(plain.heightM)
    XCTAssertNil(plain.volumeM3)
    XCTAssertFalse(plain.footprint.heightCorrected)
    XCTAssertGreaterThan(plain.footprint.lengthM, lidar.footprint.lengthM)
  }

  func testSteakShapedPieceVolume() throws {
    // A rounded "steak": 14 x 9 cm ellipse, 2.5 cm thick with edges tapering over 1 cm.
    let rim = RimEstimate(centerWorld: Synthetic.dishCenter + SIMD3(0, 0.02, 0), radiusM: 0.13, heightM: 0.02,
                          radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0, method: .orbitEdges,
                          viewCount: 12, confidence: 1)
    func thickness(_ p: SIMD2<Double>) -> Double? {
      let r = sqrt(pow(p.x / 0.07, 2) + pow(p.y / 0.045, 2))
      guard r <= 1 else { return nil }
      let edge = (1 - r) * 0.045  // Roughly the distance to the edge along the short axis.
      return 0.006 + 0.025 * min(1, edge / 0.01)
    }
    let scene = Synthetic.plate(radiusM: 0.13, rimHeightM: 0.02, extra: thickness)
    let keyframe = Synthetic.keyframe(id: 4, offset: SIMD3(0.05, 0, 0.06), depth: scene)
    let crop = ImageCrop(x0Px: 360, y0Px: 120, widthPx: 1200, heightPx: 1200, rotatedClockwise: false)
    // Outline as the segmenter would see it: where the top surface projects (the piece's own silhouette).
    let center = Synthetic.table.coordinates2D(Synthetic.dishCenter)
    let toTable = crop.planeMapper(keyframe: keyframe, tablePlane: Synthetic.table, heightM: 0.006)
    let bits = (0..<(160 * 160)).map { i -> Bool in
      let p = SIMD2((Double(i % 160) + 0.5) / 160, (Double(i / 160) + 0.5) / 160)
      guard let q = toTable(p) else { return false }
      return thickness(q - center) != nil
    }
    // Exact volume above the 6 mm floor by numeric integration.
    var exact = 0.0
    for x in stride(from: -0.07, to: 0.07, by: 0.0005) { for y in stride(from: -0.045, to: 0.045, by: 0.0005) {
      if let t = thickness(SIMD2(x, y)) { exact += (t - 0.006) * 0.0005 * 0.0005 }
    } }
    let m = try XCTUnwrap(ItemMeasurer.measure(grid: bits, gridW: 160, gridH: 160, crop: crop, keyframe: keyframe,
                                               tablePlane: Synthetic.table, rim: rim, surfaceHeightM: 0.006))
    let volume = try XCTUnwrap(m.volumeM3)
    XCTAssertEqual(volume, exact, accuracy: exact * 0.15)
    XCTAssertEqual(try XCTUnwrap(WholePieceDensity.grams(label: "steak", confidence: 0.9, volumeM3: volume)), exact * 1e6 * 1.05, accuracy: exact * 1e6 * 0.2)
  }

  func testDensityOnlyForWholePieces() {
    XCTAssertEqual(WholePieceDensity.density(for: "steak"), 1.05)
    XCTAssertEqual(WholePieceDensity.density(for: "Sea bass"), 1.05)
    XCTAssertEqual(WholePieceDensity.density(for: "chicken breast"), 1.05)
    XCTAssertNil(WholePieceDensity.density(for: "ground meat"))
    XCTAssertNil(WholePieceDensity.density(for: "rice"))
    XCTAssertNil(WholePieceDensity.density(for: "chicken salad"))
    XCTAssertNil(WholePieceDensity.grams(label: "steak", confidence: 0.9, volumeM3: nil))
  }

  func testNoGramsForUncertainLabels() {
    // Field scan 2026-12-01: pierogi read as "chicken" at 36% became 364 g of meat.
    XCTAssertNil(WholePieceDensity.grams(label: "chicken", confidence: 0.36, volumeM3: 347e-6))
    XCTAssertNil(WholePieceDensity.grams(label: "chicken", confidence: 0.22, volumeM3: 338e-6))
    // A user correction sets confidence to 1, so grams follow the corrected label both ways.
    XCTAssertEqual(try XCTUnwrap(WholePieceDensity.grams(label: "sea bass", confidence: 1, volumeM3: 100e-6)), 105, accuracy: 1e-9)
    XCTAssertNil(WholePieceDensity.grams(label: "potato", confidence: 1, volumeM3: 347e-6))
    XCTAssertNotNil(WholePieceDensity.grams(label: "steak", confidence: WholePieceDensity.minConfidence, volumeM3: 100e-6))
  }
}
