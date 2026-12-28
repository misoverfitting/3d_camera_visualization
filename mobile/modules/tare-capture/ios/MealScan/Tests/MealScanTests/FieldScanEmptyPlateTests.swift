import XCTest
import simd
import ImageIO
import CoreGraphics
@testable import MealScan

/// The learned segmenter's regions on saved field scans (ml/data/field-scans, not in git),
/// checked against the bare plate as the app does (`PlateItems.droppingBarePlate`). Skipped
/// when the recordings are missing.
final class FieldScanEmptyPlateTests: XCTestCase {
  static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../../../../../ml/data/field-scans").standardized

  struct Scan { var image: RGBImage; var ring: [Bool]; var regions: [ItemRegion]; var labels: [String] }

  /// The plate photo at the analysis grid size, the bare-plate band (78-90% of the rim, as
  /// `FoodID.identifyOnDevice`), and the segmenter's regions from the saved masks.
  func load(_ scan: String) throws -> Scan {
    let dir = Self.root.appendingPathComponent(scan)
    guard let data = try? Data(contentsOf: dir.appendingPathComponent("geometry.json")),
          let scanData = try? Data(contentsOf: dir.appendingPathComponent("scan.json")) else { throw XCTSkip("no scan at \(dir.path)") }
    let g = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let saved = try XCTUnwrap(JSONSerialization.jsonObject(with: scanData) as? [String: Any])
    func vector(_ v: Any?) throws -> SIMD3<Double> { let a = try XCTUnwrap(v as? [Double]); return SIMD3(a[0], a[1], a[2]) }
    let grid = try XCTUnwrap(g["grid"] as? [String: Int]), w = grid["width"]!, h = grid["height"]!
    let c = try XCTUnwrap(g["crop"] as? [String: Any])
    let crop = ImageCrop(x0Px: (c["x0"] as! NSNumber).doubleValue, y0Px: (c["y0"] as! NSNumber).doubleValue,
                         widthPx: (c["width"] as! NSNumber).doubleValue, heightPx: (c["height"] as! NSNumber).doubleValue,
                         rotatedClockwise: c["rotatedClockwise"] as! Bool)
    let photo = try XCTUnwrap(g["photo"] as? [String: Any])
    let k = photo["intrinsics"] as! [String: Double], m = photo["worldFromCamera"] as! [Double]
    let keyframe = Keyframe(id: 0, timestampS: 0,
                            intrinsics: CameraIntrinsics(fxPx: k["fx"]!, fyPx: k["fy"]!, cxPx: k["cx"]!, cyPx: k["cy"]!,
                                                         widthPx: Int(k["width"]!), heightPx: Int(k["height"]!)),
                            worldFromCamera: simd_double4x4(columns: (SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                                                      SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15]))))
    let t = try XCTUnwrap(g["table"] as? [String: Any])
    let table = Plane(pointWorld: try vector(t["point"]), normalWorld: try vector(t["normal"]))
    let r = try XCTUnwrap(g["rim"] as? [String: Any])
    var rim = RimEstimate(centerWorld: try vector(r["center"]), radiusM: r["radiusM"] as! Double, heightM: r["heightM"] as! Double,
                          radiusUncertaintyM: nil, heightUncertaintyM: nil, rmsResidualPx: 0, method: .orbitEdges, viewCount: 0, confidence: 1)
    if let o = r["outline"] as? [String: Any] {
      if let radii = o["radiiM"] as? [Double] {
        rim.outline = RimOutline(radiiM: radii, risesM: o["risesM"] as? [Double], riseExponent: o["riseExponent"] as? Double ?? 4)
      } else {
        rim.outline = RimOutline(halfLengthM: o["halfLengthM"] as! Double, halfWidthM: o["halfWidthM"] as! Double,
                                 rotationRad: o["rotationRad"] as! Double, exponent: o["exponent"] as! Double,
                                 riseAlongLengthM: o["riseAlongLengthM"] as? Double ?? 0, riseAlongWidthM: o["riseAlongWidthM"] as? Double ?? 0,
                                 riseExponent: o["riseExponent"] as? Double ?? 4)
      }
    }
    let surface = g["surfaceHeightM"] as? Double
    let interior = try XCTUnwrap(crop.outline(of: rim, tablePlane: table, in: keyframe, scale: 0.9, atHeightM: surface))
    let ringOutline = try XCTUnwrap(crop.outline(of: rim, tablePlane: table, in: keyframe, scale: 0.78, atHeightM: surface))
    let ring = zip(PlateItems.rasterize(interior, widthPx: w, heightPx: h), PlateItems.rasterize(ringOutline, widthPx: w, heightPx: h)).map { $0 && !$1 }

    func pixels(_ name: String, gray: Bool) -> [UInt8]? {
      guard let source = CGImageSourceCreateWithURL(dir.appendingPathComponent(name) as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
      let channels = gray ? 1 : 4
      var bytes = [UInt8](repeating: 0, count: w * h * channels)
      let space = gray ? CGColorSpaceCreateDeviceGray() : CGColorSpace(name: CGColorSpace.sRGB)!
      let context = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * channels, space: space,
                              bitmapInfo: gray ? 0 : CGImageAlphaInfo.premultipliedLast.rawValue)!
      context.interpolationQuality = gray ? .none : .medium
      context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
      return bytes
    }
    let rgba = try XCTUnwrap(pixels("plate.jpg", gray: false))
    let savedRegions = (saved["regions"] as? [[String: Any]]) ?? []
    var regions: [ItemRegion] = [], labels: [String] = []
    for (i, row) in savedRegions.enumerated() {
      guard let mask = pixels("region-\(i)-mask.png", gray: true)?.map({ $0 > 127 }) else { continue }
      let box = row["box"] as! [Double]
      regions.append(ItemRegion(widthPx: w, heightPx: h, mask: mask, areaPx: mask.filter { $0 }.count,
                                box: SIMD4(box[0], box[1], box[2], box[3]), points: []))
      labels.append(row["segmenterClass"] as? String ?? "?")
    }
    return Scan(image: RGBImage(widthPx: w, heightPx: h, rgba: rgba), ring: ring, regions: regions, labels: labels)
  }

  /// Empty plates: Ilya's six measured plates (2026-12-22) and Morgan's white bowl
  /// (2026-12-28). The segmenter called every one food (ice cream, milkshake, sauce, juice).
  /// Plates with food: Morgan's dinners of 2026-12-01 and 2026-12-18, and the fried rice.
  func testSegmenterRegionsOnBarePlateAreDropped() throws {
    let empty = ["ilya/FoodScans/20261222-170730", "ilya/FoodScans/20261222-170951", "ilya/FoodScans/20261222-171317",
                 "ilya/FoodScans/20261222-171449", "ilya/FoodScans/20261222-171609", "ilya/FoodScans/20261222-171724",
                 "morgan/pull-20261228/20261228-170247"]
    let food = ["morgan/pull-20261228/20261201-202519", "morgan/pull-20261228/20261201-202745", "morgan/pull-20261228/20261201-204213",
                "morgan/pull-20261228/20261218-194219", "morgan/pull-20261228/20261228-170729"]
    var emptyKept = 0, foodDropped = 0, foodRegions = 0
    for (name, isEmpty) in empty.map({ ($0, true) }) + food.map({ ($0, false) }) {
      let scan = try load(name)
      let (kept, unlike) = PlateItems.droppingBarePlate(scan.regions, image: scan.image, ring: scan.ring)
      let total = scan.regions.reduce(0) { $0 + $1.areaPx }
      let rows = zip(scan.labels, zip(scan.regions, unlike ?? [])).map { label, pair in
        String(format: "%@ %d%% (%.0f%% unlike)", label, 100 * pair.0.areaPx / max(1, total), 100 * pair.1)
      }
      print("BARE \(isEmpty ? "empty" : "food ") \(name.split(separator: "/").last!) kept \(kept.count)/\(scan.regions.count): \(rows.joined(separator: ", "))")
      if isEmpty { emptyKept += kept.count } else {
        foodRegions += scan.regions.count
        foodDropped += scan.regions.count - kept.count
      }
    }
    print("BARE empty plates: \(emptyKept) regions kept; food plates: \(foodDropped) of \(foodRegions) regions look like plate")
    // 13 of 14 regions on empty plates look like plate; the one left is the painted plate's
    // pattern. On food plates 3 of 20 do: sour cream in a white ramekin (two regions) and
    // mashed potato, which LiDAR height keeps (FoodID.identifyOnDevice).
    XCTAssertLessThanOrEqual(emptyKept, 1)
    XCTAssertLessThanOrEqual(foodDropped, 3)
  }
}
