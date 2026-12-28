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
    // Scans fitted with the table check saved the moved plane; start from the tracked one.
    let saved = Plane(pointWorld: try vector(t["point"]), normalWorld: try vector(t["normal"]))
    let table = saved.offset(byM: -((json["tableCheckM"] as? Double) ?? 0))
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
  /// order). The speckled bowl was re-measured at 9.9-10 in (first 8.5 in).
  func testIlyaPlates() throws {
    let scans: [(String, String, Double, Double)] = [
      ("20261222-170730", "normal white plate", 11.9, 1.1), ("20261222-170951", "colorful bowl", 6.5, 3.8),
      ("20261222-171135", "blue bowl", 5.9, 3.3), ("20261222-171317", "colorful mid plate", 8, 2.15),
      ("20261222-171449", "small plate", 8, 0.9), ("20261222-171609", "nice plate", 10.5, 1),
      ("20261222-171724", "larger white bowl", 9.95, 1.5)]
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

  /// The table check moves the tracked plane to the real floor, which fixes the lip heights
  /// (they were 8-17 mm off). The speckled bowl is left out until Ilya re-measures its height
  /// (its first diameter was 1.5 in off); its photos show too little table to check anyway.
  func testTableCheckFixesLipHeights() throws {
    let scans: [(String, Double)] = [("20261222-170730", 1.1), ("20261222-170951", 3.8), ("20261222-171135", 3.3),
      ("20261222-171317", 2.15), ("20261222-171449", 0.9), ("20261222-171609", 1), ("20261222-171724", 1.5)]
    var errors: [Double] = []
    for (scan, hIn) in scans {
      let (views, table, seed) = try load("ilya/FoodScans/" + scan)
      let fit = try EdgeRimFitter().fit(views, tablePlane: table, seedWorld: seed).get()
      if ProcessInfo.processInfo.environment["TABLE_CURVES"] != nil {
        var c = PipelineConfig.TableCheck(); c.maxMinimumFraction = 2; c.minPoints = 1
        if let r = TableHeightCheck.measure(views, tablePlane: table, rim: fit.rim, config: c) {
          print("CURVE \(scan) \(r.pointsUsed) pts " + r.scores.enumerated().filter { $0.offset % 2 == 0 }.map { String(format: "%+.0f:%.2f", 1000 * $0.element.heightM, $0.element.score) }.joined(separator: " "))
        } else { print("CURVE \(scan) none") }
      }
      guard let check = TableHeightCheck.measure(views, tablePlane: table, rim: fit.rim) else {
        // The speckled bowl filled the photos: too little table seen from enough of them.
        XCTAssertEqual(scan, "20261222-171724", "no table check")
        print("TABLE \(scan) not enough table in view; plane kept")
        continue
      }
      let (_, rim) = TableHeightCheck.corrected(tablePlane: table, rim: fit.rim, by: check)
      let truth = hIn * 25.4, error = 1000 * rim.topHeightM - truth
      print(String(format: "TABLE %@ floor %+5.1f mm (%d points, %d/%d sectors agree, minimum %.2f of median) | lip %5.1f -> %5.1f mm vs %5.1f (error %+5.1f -> %+5.1f)",
                   scan, 1000 * check.offsetM, check.pointsUsed, check.sectorsAgreeing, check.sectorsUsed, check.minimumFraction, 1000 * fit.rim.topHeightM, 1000 * rim.topHeightM,
                   truth, 1000 * fit.rim.topHeightM - truth, error))
      if scan != "20261222-171724" { errors.append(abs(error)); XCTAssertLessThan(abs(error), 6, scan) }
    }
    if !errors.isEmpty { print(String(format: "TABLE mean |error| %.1f mm over %d dishes", errors.reduce(0, +) / Double(errors.count), errors.count)) }
  }

  /// Morgan's LiDAR phone with the camera-only debug switch (2026-12-28): the same bowl empty
  /// and with fried rice, on a wood table with clutter (and, in the rice scan, the table edge
  /// and floor below) in the ring. LiDAR depth recorded on the same frames gives the truth:
  /// the table's offset from the tracked plane (median LiDAR height 3-16 cm beyond the rim)
  /// and the lip above it (98th percentile of LiDAR heights inside the rim).
  func testTableCheckAgainstLidar() throws {
    let scans: [(String, Double, Double)] = [("20261228-170247", 0.0048, 0.0430), ("20261228-170729", -0.0048, 0.0457)]
    for (scan, lidarFloor, lidarLip) in scans {
      let (views, table, seed) = try load("morgan/pull-20261228/" + scan)
      let fit = try EdgeRimFitter().fit(views, tablePlane: table, seedWorld: seed).get()
      let check = TableHeightCheck.measure(views, tablePlane: table, rim: fit.rim)
      let rim = check.map { TableHeightCheck.corrected(tablePlane: table, rim: fit.rim, by: $0).1 } ?? fit.rim
      print(String(format: "LIDAR %@ check %@ (LiDAR %+.1f) | lip %.1f mm, LiDAR %.1f above its floor (error %+.1f)", scan,
                   check.map { String(format: "%+.1f mm, %d/%d sectors", 1000 * $0.offsetM, $0.sectorsAgreeing, $0.sectorsUsed) } ?? "declined",
                   1000 * lidarFloor, 1000 * rim.topHeightM, 1000 * lidarLip, 1000 * (rim.topHeightM + (check == nil ? -lidarFloor : 0) - lidarLip)))
      if let check { XCTAssertEqual(check.offsetM, lidarFloor, accuracy: 0.006, scan) }
      // A round bowl stays round (the free-form outline only added noise), and the lip lands
      // within 5 mm of LiDAR's.
      XCTAssertFalse(fit.rim.outline?.isFreeform ?? false, scan)
      XCTAssertEqual(rim.topHeightM + (check == nil ? -lidarFloor : 0), lidarLip, accuracy: 0.005, scan)
    }
  }

  /// Diagnostic (HEIGHT_PROFILE=1): best circle edge support at each rim height.
  func testIlyaHeightProfile() throws {
    guard ProcessInfo.processInfo.environment["HEIGHT_PROFILE"] != nil else { throw XCTSkip("diagnostic") }
    let scans: [(String, Double, Double)] = [("20261222-170730", 11.9, 1.1), ("20261222-170951", 6.5, 3.8), ("20261222-171135", 5.9, 3.3),
      ("20261222-171317", 8, 2.15), ("20261222-171449", 8, 0.9), ("20261222-171609", 10.5, 1), ("20261222-171724", 9.95, 1.5)]
    for (scan, dIn, hIn) in scans {
      let (views, table, seed) = try load("ilya/FoodScans/" + scan)
      let fitter = EdgeRimFitter(), frame = PlaneFrame(table)
      let prepared = views.map { PreparedView($0, config: fitter.config, frame: frame) }
      let fit = try fitter.fit(views, tablePlane: table, seedWorld: seed).get()
      let c0 = frame.coordinates(fit.rim.centerWorld)
      var line = String(format: "PROFILE %@ true %.0f/%.0f fit %.0f/%.0f |", scan, dIn * 25.4, hIn * 25.4, 2000 * fit.rim.radiusM, 1000 * fit.rim.heightM)
      for hMm in stride(from: 0.0, through: 110, by: 5) {
        let h = hMm / 1000
        // Start from the radius that keeps the fitted rim's overhead projection (top views constrain r/(depth)).
        let r0 = fit.rim.radiusM
        let best = Numerics.nelderMead(initial: [c0.x, c0.y, r0], steps: [0.004, 0.004, 0.006], maxEvaluations: 200) { p in
          guard p[2] > 0.03, p[2] < 0.25 else { return 1 }
          return -fitter.outlineSupport(prepared, frame: frame, outline: .circle(radiusM: p[2]), center: SIMD2(p[0], p[1]), heightM: h, samples: 96)
        }
        line += String(format: " %3.0f:%.2f/%3.0f", hMm, -best.value, 2000 * best.params[2])
      }
      print(line)
    }
  }
}
