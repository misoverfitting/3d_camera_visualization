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

    var flat = keyframe
    flat.depth = nil
    let plain = try XCTUnwrap(ItemMeasurer.measure(grid: bits, gridW: 160, gridH: 160, crop: crop, keyframe: flat,
                                                   tablePlane: Synthetic.table, rim: rim, surfaceHeightM: 0.006))
    XCTAssertNil(plain.heightM)
    XCTAssertFalse(plain.footprint.heightCorrected)
    XCTAssertGreaterThan(plain.footprint.lengthM, lidar.footprint.lengthM)
  }
}
