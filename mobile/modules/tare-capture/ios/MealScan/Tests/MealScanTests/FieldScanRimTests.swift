import XCTest
import simd
import ImageIO
import CoreGraphics
import UniformTypeIdentifiers
@testable import MealScan

/// Rim fitting on orbits recorded by the app (ml/data/field-scans, not in git). Skipped when
/// the recordings are missing.
final class FieldScanRimTests: XCTestCase {
  static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../../../../../ml/data/field-scans").standardized

  /// Edge views at the app's fitting size, the table, and the seed (the saved rim's center).
  func load(_ scan: String) throws -> (views: [EdgeView], table: Plane, seed: SIMD3<Double>) {
    let (views, table, seed, _) = try loadFull(scan)
    return (views, table, seed)
  }

  func loadFull(_ scan: String) throws -> (views: [EdgeView], table: Plane, seed: SIMD3<Double>, photos: [(CGImage, Keyframe)]) {
    var photos: [(CGImage, Keyframe)] = []
    let dir = Self.root.appendingPathComponent(scan).appendingPathComponent("orbit")
    guard let data = try? Data(contentsOf: dir.appendingPathComponent("orbit.json")) else { throw XCTSkip("no recording at \(dir.path)") }
    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    func vector(_ v: Any?) throws -> SIMD3<Double> { let a = try XCTUnwrap(v as? [Double]); return SIMD3(a[0], a[1], a[2]) }
    let t = try XCTUnwrap(json["table"] as? [String: Any]), rim = try XCTUnwrap(json["rim"] as? [String: Any])
    let table = Plane(pointWorld: try vector(t["point"]), normalWorld: try vector(t["normal"]))
    let views = try XCTUnwrap(json["frames"] as? [[String: Any]]).map { f -> EdgeView in
      let k = f["intrinsics"] as! [String: Double], m = f["worldFromCamera"] as! [Double]
      let pose = simd_double4x4(columns: (SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                          SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15])))
      let source = CGImageSourceCreateWithURL(dir.appendingPathComponent(f["image"] as! String) as CFURL, nil)!
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil)!
      let w = 480, h = 360
      var bytes = [UInt8](repeating: 0, count: w * h)
      let context = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
      context.interpolationQuality = .high
      context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
      let full = CameraIntrinsics(fxPx: k["fx"]!, fyPx: k["fy"]!, cxPx: k["cx"]!, cyPx: k["cy"]!,
                                  widthPx: Int(k["width"]!), heightPx: Int(k["height"]!))
      photos.append((image, Keyframe(id: 0, timestampS: 0, intrinsics: full, worldFromCamera: pose)))
      return EdgeView(keyframe: Keyframe(id: f["index"] as! Int, timestampS: 0, intrinsics: full.scaled(toWidthPx: w, heightPx: h),
                                         worldFromCamera: pose),
                      image: GrayImage(widthPx: w, heightPx: h, pixels: bytes.map(Float.init)))
    }
    return (views, table, try vector(rim["center"]), photos)
  }

  /// A heavily patterned square plate with upturned sides, beside cups and a teapot. The
  /// free-form outline from a poor starting fit wanders round the cups; it must not be used.
  /// (The starting superellipse itself is about half the plate here: a known failure.)
  func testFreeformDoesNotFollowClutter() throws {
    let (views, table, seed) = try load("morgan/latest/FoodScans/20261218-135220")
    let frame = PlaneFrame(table), fitter = EdgeRimFitter()
    var parametric = PipelineConfig.EdgeRim(); parametric.fitFreeform = false
    let start = try EdgeRimFitter(config: parametric).fit(views, tablePlane: table, seedWorld: seed).get()
    let free = try XCTUnwrap(fitter.fitFreeform(views.map { PreparedView($0, config: fitter.config, frame: frame) }, frame: frame, from: start.rim))
    XCTAssertLessThan(free.solidity, fitter.config.freeformMinSolidity)
    let fit = try fitter.fit(views, tablePlane: table, seedWorld: seed).get()
    XCTAssertFalse(fit.rim.outline?.isFreeform ?? false)
  }

  /// Ilya's scans of 2026-12-22 against his tape measurements (largest diameter, height of
  /// the outer lip above the table, inches). Prints a table and overlays; no assertions yet.
  /// Scans are paired with his labels by what the photos show (his list is not in scan
  /// order); awaiting his confirmation, and a re-measure of the speckled bowl.
  func testIlyaPlates() throws {
    let scans: [(String, String, Double, Double)] = [
      ("20261222-170730", "normal white plate", 11.9, 1.1), ("20261222-170951", "colorful bowl", 6.5, 3.8),
      ("20261222-171135", "blue bowl", 5.9, 3.3), ("20261222-171317", "colorful mid plate", 8, 2.15),
      ("20261222-171449", "small plate", 8, 0.9), ("20261222-171609", "nice plate", 10.5, 1),
      ("20261222-171724", "larger white bowl", 8.5, 1.5)]
    let out = ProcessInfo.processInfo.environment["FIELD_OVERLAYS"]
    for (scan, name, dIn, hIn) in scans {
      let (views, table, seed, photos) = try loadFull("ilya/FoodScans/" + scan)
      let frame = PlaneFrame(table)
      var parametricConfig = PipelineConfig.EdgeRim(); parametricConfig.fitFreeform = false
      let parametric = try EdgeRimFitter(config: parametricConfig).fit(views, tablePlane: table, seedWorld: seed).get()
      let final = try EdgeRimFitter().fit(views, tablePlane: table, seedWorld: seed).get()
      func size(_ rim: RimEstimate) -> (d: Double, h: Double) {
        let o = rim.shape
        return (1000 * max(2 * o.halfLengthM, (0..<180).map { i in let a = Double(i) * .pi / 180; return o.radiusM(towardRad: a) + o.radiusM(towardRad: a + .pi) }.max()!), 1000 * rim.topHeightM)
      }
      let p = size(parametric.rim), f = size(final.rim)
      let fitter = EdgeRimFitter()
      if let free = fitter.fitFreeform(views.map { PreparedView($0, config: fitter.config, frame: frame) }, frame: frame, from: parametric.rim) {
        print(String(format: "FREE %@ support %.3f vs %.3f (+%.3f) change %.1f mm solidity %.3f", scan, free.support, free.startSupport,
                     free.support - free.startSupport, 1000 * free.maxChangeM, free.solidity))
      }
      print(String(format: "ILYA %@ %-20@ true %4.0f / %4.1f mm | fit %4.0f / %4.1f (%+4.0f%% / %+5.1f mm) %@ | final %4.0f / %4.1f (%+4.0f%% / %+5.1f mm) %@ support %.2f",
                   scan, name, dIn * 25.4, hIn * 25.4, p.d, p.h, 100 * (p.d / (dIn * 25.4) - 1), p.h - hIn * 25.4, parametric.rim.outline == nil ? "round" : "shape",
                   f.d, f.h, 100 * (f.d / (dIn * 25.4) - 1), f.h - hIn * 25.4, final.rim.outline?.isFreeform == true ? "free" : (final.rim.outline == nil ? "round" : "shape"), final.edgeSupport))
      guard let out else { continue }
      for (i, (image, kf)) in photos.enumerated() where i == 0 || i == photos.count / 2 {
        let w = image.width, h = image.height
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        ctx.setLineWidth(4)
        for (rim, color) in [(parametric.rim, CGColor(red: 1, green: 0, blue: 0, alpha: 1)), (final.rim, CGColor(red: 0, green: 1, blue: 0, alpha: 1))] {
          ctx.setStrokeColor(color)
          let center = frame.coordinates(rim.centerWorld)
          var first = true
          for j in 0...360 {
            let a = Double(j) * .pi / 180
            guard let px = kf.projectPx(frame.world(center + rim.outlineOffset(towardRad: a), heightM: rim.heightM(towardRad: a))) else { first = true; continue }
            let q = CGPoint(x: px.x, y: Double(h) - px.y)
            if first { ctx.move(to: q); first = false } else { ctx.addLine(to: q) }
          }
          ctx.strokePath()
        }
        let url = URL(fileURLWithPath: out).appendingPathComponent("\(scan)-\(i).jpg")
        let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, [kCGImageDestinationLossyCompressionQuality: 0.6] as CFDictionary)
        CGImageDestinationFinalize(dest)
      }
    }
  }
}
