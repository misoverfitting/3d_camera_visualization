import CoreGraphics
import Foundation
import ImageIO
import simd
import UIKit
import UniformTypeIdentifiers
import ZIPFoundation

// Field log for on-device food ID: every identification saves what the model saw to
// Documents/FoodScans/<time>/, so failures can be sorted into segmentation vs. classifier
// mistakes, and the frames reused for training without labeling anything by hand.
//   frame.jpg      full camera frame (sensor orientation) used for the photo
//   plate.jpg      upright plate crop the segmenter and classifier ran on
//   overlay.jpg    plate.jpg with region i tinted palette color i, the bare-plate ring
//                  blue and everything outside the searched interior darkened
//   plate-input.jpg  whole-plate classifier input
//   region-<i>.jpg classifier input for region i
//   scan.json      predictions, boxes, points, item sizes, model version
//   geometry.json, depth.f32, region-<i>-mask.png  geometry to redo measurements offline
//   orbit/         every orbit keyframe: color, pose, LiDAR depth (FoodScanLog.saveOrbit)
//   corrections.json  what the user said the food actually was, when they corrected it
// Visible in the Files app (UIFileSharingEnabled) and shared as one zip from the app.

enum FoodScanLog {
  static var root: URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("FoodScans", isDirectory: true)
  }

  static var count: Int {
    (try? FileManager.default.contentsOfDirectory(atPath: root.path).filter { !$0.hasPrefix(".") }.count) ?? 0
  }

  /// Returns the folder name, or nil when saving failed (never fails identification).
  @discardableResult
  static func save(frameJPEG: Data, plate: CGImage, scan: LocalFoodScan, info: [String: Any]) -> String? {
    let stamp = DateFormatter()
    stamp.locale = Locale(identifier: "en_US_POSIX")
    stamp.dateFormat = "yyyyMMdd-HHmmss"
    let name = stamp.string(from: Date())
    let folder = root.appendingPathComponent(name, isDirectory: true)
    do {
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      try frameJPEG.write(to: folder.appendingPathComponent("frame.jpg"))
      write(plate, to: folder.appendingPathComponent("plate.jpg"))
      if let overlay = scan.overlay { write(overlay, to: folder.appendingPathComponent("overlay.jpg")) }
      if let input = scan.plateInput { write(input, to: folder.appendingPathComponent("plate-input.jpg")) }
      for (i, region) in scan.regions.enumerated() { write(region.crop, to: folder.appendingPathComponent("region-\(i).jpg")) }

      func ranked(_ list: [(String, Double)]) -> [[String: Any]] { list.map { ["label": $0.0, "p": $0.1] } }
      var json = info
      json["time"] = ISO8601DateFormatter().string(from: Date())
      json["dish"] = ranked(scan.dish)
      json["wholePlate"] = ranked(scan.wholePlate)
      json["itemFinder"] = scan.itemFinder
      json["regions"] = scan.regions.enumerated().map { i, region -> [String: Any] in
        ["index": i, "color": FoodState.palette[i % FoodState.palette.count].1,
         "box": [region.box.x, region.box.y, region.box.z, region.box.w], "areaFraction": region.areaFraction,
         "top": ranked(region.topK), "classifierTop": ranked(region.classifierTopK), "points": region.points.map { [$0.x, $0.y] },
         "segmenterClass": region.segmenterClass as Any, "unlikePlate": region.unlikePlate as Any]
      }
      // Dropped as bare plate (look like the plate, no LiDAR height): not shown.
      json["barePlateItems"] = scan.barePlateItems.map { item -> [String: Any] in
        ["label": item.label, "confidence": item.confidence, "regions": item.regions,
         "heightCm": (item.measurement?.heightM).map { $0 * 100 } as Any]
      }
      json["items"] = scan.items.enumerated().map { i, item -> [String: Any] in
        var row: [String: Any] = ["index": i, "label": item.label, "category": item.category, "confidence": item.confidence,
                                  "points": item.points.count, "regions": item.regions, "top": ranked(item.topK)]
        if item.maybeBarePlate { row["maybeBarePlate"] = true }
        if let n = FoodNutrition.per100g(item.label) { row["per100g"] = n.json }
        if let m = item.measurement {
          row.merge(m.json) { $1 }
          if let grams = WholePieceDensity.grams(label: item.label, confidence: item.confidence, volumeM3: m.volumeM3) { row["grams"] = grams }
        }
        return row
      }
      let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
      try data.write(to: folder.appendingPathComponent("scan.json"))
      return name
    } catch {
      return nil
    }
  }

  /// Everything needed to redo the measurements offline (ml/ tools, kitchen-scale tests):
  /// camera and depth geometry, the crop, table plane, rim and region masks.
  ///   geometry.json   intrinsics, poses (column-major 4x4), crop, plane, rim, surface height
  ///   depth.f32       LiDAR depth in meters, little-endian float32, row-major (when present)
  ///   depth-confidence.u8  ARKit confidence 0-2 per depth pixel (when present)
  ///   region-<i>-mask.png  region i's mask on the analysis grid
  static func saveGeometry(folder name: String, keyframe: Keyframe, crop: ImageCrop, table: Plane, rim: RimEstimate,
                           surfaceHeightM: Double, scan: LocalFoodScan) {
    let folder = root.appendingPathComponent(name, isDirectory: true)
    func matrix(_ m: simd_double4x4) -> [Double] { (0..<4).flatMap { c in (0..<4).map { r in m[c][r] } } }
    func intrinsics(_ k: CameraIntrinsics) -> [String: Any] {
      ["fx": k.fxPx, "fy": k.fyPx, "cx": k.cxPx, "cy": k.cyPx, "width": k.widthPx, "height": k.heightPx]
    }
    var json: [String: Any] = [
      "photo": ["intrinsics": intrinsics(keyframe.intrinsics), "worldFromCamera": matrix(keyframe.worldFromCamera)],
      "crop": ["x0": crop.x0Px, "y0": crop.y0Px, "width": crop.widthPx, "height": crop.heightPx, "rotatedClockwise": crop.rotatedClockwise],
      "table": ["point": [table.pointWorld.x, table.pointWorld.y, table.pointWorld.z],
                "normal": [table.normalWorld.x, table.normalWorld.y, table.normalWorld.z]],
      "rim": rimJSON(rim),
      "surfaceHeightM": surfaceHeightM, "grid": ["width": scan.gridW, "height": scan.gridH],
    ]
    if let depth = keyframe.depth {
      json["depth"] = ["width": depth.widthPx, "height": depth.heightPx, "intrinsics": intrinsics(depth.intrinsics),
                       "worldFromCamera": matrix(depth.worldFromCamera)]
      try? depth.depthM.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: folder.appendingPathComponent("depth.f32"))
      if let confidence = depth.confidence { try? Data(confidence).write(to: folder.appendingPathComponent("depth-confidence.u8")) }
    }
    if let data = try? JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]) {
      try? data.write(to: folder.appendingPathComponent("geometry.json"))
    }
    for (i, region) in scan.regions.enumerated() {
      let bytes = region.mask.map { $0 ? UInt8(255) : 0 }
      guard let provider = CGDataProvider(data: Data(bytes) as CFData),
            let image = CGImage(width: scan.gridW, height: scan.gridH, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: scan.gridW,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                                decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithURL(folder.appendingPathComponent("region-\(i)-mask.png") as CFURL,
                                                              UTType.png.identifier as CFString, 1, nil) else { continue }
      CGImageDestinationAddImage(destination, image, nil)
      CGImageDestinationFinalize(destination)
    }
  }

  /// The whole orbit, so depth methods (LiDAR fusion, camera-only dense matching in
  /// ml/mvs) can be replayed and scored against each other on the same capture:
  ///   orbit/orbit.json        per frame: intrinsics (full resolution), worldFromCamera
  ///                           (column-major 4x4), timestamp, sharpness, file names; plus
  ///                           the table plane, the camera-only rim and the LiDAR rim
  ///   orbit/frame-<i>.jpg     color image in sensor orientation
  ///   orbit/depth-<i>.f32     LiDAR depth in meters, little-endian float32, row-major
  ///   orbit/confidence-<i>.u8 ARKit confidence 0-2 per depth pixel
  /// The rim as saved in geometry.json and orbit.json. Non-round rims add their outline:
  /// a superellipse in the table plane (MealScan `RimOutline`), or for any other shape also
  /// `radiiM` (distance from the center at equally spaced table-plane angles from 0) and
  /// `risesM` (rim height above `heightM` at those angles); `radiusM` is then the
  /// circumscribed radius.
  static func rimJSON(_ rim: RimEstimate) -> [String: Any] {
    var json: [String: Any] = ["center": [rim.centerWorld.x, rim.centerWorld.y, rim.centerWorld.z],
                               "radiusM": rim.radiusM, "heightM": rim.heightM]
    if let o = rim.outline {
      json["outline"] = ["halfLengthM": o.halfLengthM, "halfWidthM": o.halfWidthM, "rotationRad": o.rotationRad,
                         "exponent": o.exponent, "areaM2": o.areaM2,
                         "riseAlongLengthM": o.riseAlongLengthM, "riseAlongWidthM": o.riseAlongWidthM, "riseExponent": o.riseExponent]
      if let radii = o.radiiM {
        var outline = json["outline"] as! [String: Any]
        outline["radiiM"] = radii
        if let rises = o.risesM { outline["risesM"] = rises }
        json["outline"] = outline
      }
    }
    return json
  }

  static func saveOrbit(folder name: String, frames: [OrbitFrame], table: Plane, rim: RimEstimate,
                        lidarRim: RimReference?, surfaceHeightM: Double, tableCheckM: Double? = nil, cameraOnly: Bool = false) {
    let folder = root.appendingPathComponent(name, isDirectory: true).appendingPathComponent("orbit", isDirectory: true)
    guard (try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)) != nil else { return }
    func matrix(_ m: simd_double4x4) -> [Double] { (0..<4).flatMap { c in (0..<4).map { r in m[c][r] } } }
    func intrinsics(_ k: CameraIntrinsics) -> [String: Any] {
      ["fx": k.fxPx, "fy": k.fyPx, "cx": k.cxPx, "cy": k.cyPx, "width": k.widthPx, "height": k.heightPx]
    }
    var rows: [[String: Any]] = []
    for (i, frame) in frames.enumerated() {
      let k = frame.keyframe
      var row: [String: Any] = ["index": i, "timestampS": k.timestampS, "intrinsics": intrinsics(k.intrinsics),
                                "worldFromCamera": matrix(k.worldFromCamera), "tracking": k.tracking.rawValue]
      if let sharpness = k.sharpness { row["sharpness"] = sharpness }
      if let jpeg = frame.jpeg, (try? jpeg.write(to: folder.appendingPathComponent("frame-\(i).jpg"))) != nil {
        row["image"] = "frame-\(i).jpg"
      }
      if let depth = k.depth {
        try? depth.depthM.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: folder.appendingPathComponent("depth-\(i).f32"))
        row["depth"] = ["file": "depth-\(i).f32", "width": depth.widthPx, "height": depth.heightPx,
                        "intrinsics": intrinsics(depth.intrinsics)] as [String: Any]
        if let confidence = depth.confidence {
          try? Data(confidence).write(to: folder.appendingPathComponent("confidence-\(i).u8"))
          row["confidence"] = "confidence-\(i).u8"
        }
      }
      rows.append(row)
    }
    var json: [String: Any] = [
      "frames": rows,
      "table": ["point": [table.pointWorld.x, table.pointWorld.y, table.pointWorld.z],
                "normal": [table.normalWorld.x, table.normalWorld.y, table.normalWorld.z]],
      "rim": rimJSON(rim),
      "surfaceHeightM": surfaceHeightM,
    ]
    // The table plane above was moved this far from the tracked one by the photo check
    // (MealScan TableHeightCheck); the tracked plane is `table` minus this along its normal.
    if let tableCheckM { json["tableCheckM"] = tableCheckM }
    // LiDAR phone fitting as camera-only (debug switch); depth was still recorded.
    if cameraOnly { json["cameraOnlyDebug"] = true }
    // Camera-only rim against the LiDAR rim on the same capture (tare_impl.md §4 validation).
    // The LiDAR reference fits a circle, so it only checks round rims.
    if let lidarRim, rim.isRound {
      json["lidarRim"] = ["radiusM": lidarRim.radiusM, "heightM": lidarRim.heightM,
                          "diameterErrorMm": 2000 * (rim.radiusM - lidarRim.radiusM),
                          "heightErrorMm": 1000 * (rim.heightM - lidarRim.heightM)]
    }
    if let data = try? JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]) {
      try? data.write(to: folder.appendingPathComponent("orbit.json"))
    }
  }

  /// The user's corrections for a saved scan (FoodID.demoCorrect), replacing earlier ones.
  static func saveCorrections(_ corrections: [[String: Any]], folder: String) {
    guard let data = try? JSONSerialization.data(withJSONObject: ["corrections": corrections], options: [.prettyPrinted, .sortedKeys])
    else { return }
    try? data.write(to: root.appendingPathComponent(folder, isDirectory: true).appendingPathComponent("corrections.json"))
  }

  /// The meal that followed a scan (MealSession.swift): weights, what was left, the intake, and
  /// the end-of-meal photo.
  static func saveMeal(_ meal: [String: Any], endPhotoJPEG: Data?, folder: String) {
    let dir = root.appendingPathComponent(folder, isDirectory: true)
    if let data = try? JSONSerialization.data(withJSONObject: meal, options: [.prettyPrinted, .sortedKeys]) {
      try? data.write(to: dir.appendingPathComponent("meal.json"))
    }
    if let endPhotoJPEG { try? endPhotoJPEG.write(to: dir.appendingPathComponent("end.jpg")) }
  }

  /// All saved scans as one zip in the temporary directory.
  static func zip() throws -> URL {
    guard count > 0 else { throw RimTapException("No food scans saved yet.") }
    let out = FileManager.default.temporaryDirectory.appendingPathComponent("FoodScans-\(UIDevice.current.name.filter { $0.isLetter || $0.isNumber }).zip")
    if FileManager.default.fileExists(atPath: out.path) { try FileManager.default.removeItem(at: out) }
    try FileManager.default.zipItem(at: root, to: out)
    return out
  }

  private static func write(_ image: CGImage, to url: URL) {
    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
    CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
    CGImageDestinationFinalize(destination)
  }
}
