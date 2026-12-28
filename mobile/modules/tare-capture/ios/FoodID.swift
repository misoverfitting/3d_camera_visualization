import ARKit
import CoreImage
import ImageIO
import SceneKit
import simd

// Food identification for the plate demo: the most overhead orbit photo, cropped to
// the plate, is labeled on the phone (LocalFoodID.swift, logged by FoodScanLog.swift) or,
// legacy, by the backend (server/app/food_vision.py), which asks Claude for each item's
// label and 2-3 points inside it. Points are lifted onto the plate with
// LiDAR depth when available (else the plate surface plane) and drawn in the item's color.

struct FoodPhoto {
  var keyframe: Keyframe  // Full-resolution intrinsics, with depth when the session has it.
  var jpeg: Data
  var tiltDeg: Double
  var quality = FrameQuality.Measure(sharpness: 0, meanLuma: 0)
  /// ARKit's ambient light estimate (lumens, about 1000 in a well-lit room) and exposure.
  var ambientLumens: Double?
  var exposureS: Double?
  var score: Double { FrameQuality.score(sharpness: quality.sharpness, tiltDeg: tiltDeg) }
  var blurry: Bool { quality.sharpness < FrameQuality.blurrySharpness }
  var dim: Bool { quality.meanLuma < FrameQuality.dimLuma || (ambientLumens ?? .infinity) < FrameQuality.dimAmbientLumens }

  var json: [String: Any] {
    var out: [String: Any] = ["tiltDeg": tiltDeg, "sharpness": quality.sharpness, "meanLuma": quality.meanLuma,
                              "blurry": blurry, "dim": dim]
    if let ambientLumens { out["ambientLumens"] = ambientLumens }
    if let exposureS { out["exposureMs"] = exposureS * 1000 }
    return out
  }
}

struct FoodItem {
  var label: String
  var category: String
  var confidence: Double
  var colorIndex: Int
  var points: [FoodPoint]
  /// Runner-up labels from the on-device classifier.
  var alternatives: [String] = []
  /// Footprint on the plate and (LiDAR) height.
  var measurement: ItemMeasurement?
  /// Index in the saved scan's items, for corrections.
  var scanIndex: Int?
  /// The model's label when the user changed it.
  var predicted: String?
  /// Looks like bare plate and there was no LiDAR height to say otherwise.
  var maybeBarePlate = false
}

/// Per-100 g values for item labels (Assets/nutrition_per100g.json, ml/foodclass/nutrition_table.py).
enum FoodNutrition {
  static let table: NutritionTable? = {
    let bundle = Bundle.main.url(forResource: "TareCaptureAssets", withExtension: "bundle").flatMap(Bundle.init(url:)) ?? .main
    return bundle.url(forResource: "nutrition_per100g", withExtension: "json")
      .flatMap { try? Data(contentsOf: $0) }.flatMap { try? NutritionTable(json: $0) }
  }()

  static func per100g(_ label: String) -> Per100g? { table?.lookup(label) }
}

struct FoodState {
  enum Phase: String { case idle, working, done, failed }
  var phase = Phase.idle
  var error: String?
  var items: [FoodItem] = []
  /// "on-device" or "claude".
  var source = "on-device"
  var model: String?
  /// Whole-plate dish guess (Food-101 classes), best first.
  var dish: [(String, Double)] = []
  /// Folder of this scan in the field log, and how many scans are saved.
  var saved: String?
  var savedCount = 0
  /// User corrections to this scan, oldest first (also saved as corrections.json).
  var corrections: [[String: Any]] = []
  /// The user's name for the dish, when they corrected it.
  var dishCorrected: String?

  static let palette: [(UIColor, String)] = [
    "#E4572E", "#17BEBB", "#FFC914", "#76B041", "#B07CFF", "#FF6F91", "#2E86AB", "#F18F01",
  ].map { hex in
    let v = Int(hex.dropFirst(), radix: 16)!
    return (UIColor(red: CGFloat((v >> 16) & 255) / 255, green: CGFloat((v >> 8) & 255) / 255,
                    blue: CGFloat(v & 255) / 255, alpha: 1), hex)
  }

  var status: [String: Any] {
    var out: [String: Any] = ["phase": phase.rawValue, "source": source]
    if let error { out["error"] = error }
    if let model { out["model"] = model }
    if let best = dish.first {
      out["dish"] = ["label": dishCorrected ?? best.0, "confidence": dishCorrected == nil ? best.1 : 1,
                     "alternatives": dish.map(\.0).filter { $0 != (dishCorrected ?? best.0) }.prefix(2).map { $0 },
                     "corrected": dishCorrected != nil] as [String: Any]
    }
    if let saved { out["saved"] = saved }
    out["savedCount"] = savedCount
    out["items"] = items.map { item -> [String: Any] in
      var row: [String: Any] = ["label": item.label, "category": item.category, "confidence": item.confidence,
       "color": Self.palette[item.colorIndex % Self.palette.count].1, "points": item.points.count,
       "alternatives": item.alternatives, "corrected": item.predicted != nil]
      if item.maybeBarePlate { row["maybeBarePlate"] = true }
      if let n = FoodNutrition.per100g(item.label) { row["per100g"] = n.json }
      if let m = item.measurement {
        row.merge(m.json) { $1 }
        if let grams = WholePieceDensity.grams(label: item.label, confidence: item.confidence, volumeM3: m.volumeM3) { row["grams"] = grams }
      }
      return row
    }
    return out
  }
}

extension TareCaptureView {
  /// Keeps the best accepted frame (tilt under 45°) as the food photo: sharp and overhead
  /// (FrameQuality.score), not just the most overhead, which in dim light was often smeared.
  func considerFoodPhoto(_ frame: ARFrame, pose: simd_double4x4) {
    let forward = -SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
    let tilt = acos(min(1, max(-1, simd_dot(simd_normalize(forward), SIMD3(0, -1, 0))))) * 180 / .pi
    guard tilt < 45 else { return }
    let buffer = frame.capturedImage
    guard let quality = Self.frameQuality(buffer) else { return }
    // 5% better to switch, so near-equal frames don't churn keyframe copies and JPEG encodes.
    let score = FrameQuality.score(sharpness: quality.sharpness, tiltDeg: tilt)
    guard demo.photo == nil || score > demo.photo!.score * 1.05 else { return }
    var candidate = FoodPhoto(keyframe: Keyframe(frame: frame, id: -1, includeDepth: true), jpeg: Data(), tiltDeg: tilt,
                              quality: quality, ambientLumens: frame.lightEstimate.map { Double($0.ambientIntensity) })
    if #available(iOS 15.0, *) { candidate.exposureS = frame.camera.exposureDuration }
    let generation = demo.generation, context = demo.ciContext
    demo.photo = candidate  // Claim the slot; JPEG follows.
    demo.queue.async { [weak self] in
      guard let color = CGColorSpace(name: CGColorSpace.sRGB),
            let jpeg = context.jpegRepresentation(of: CIImage(cvPixelBuffer: buffer), colorSpace: color,
              options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.9])
      else { return }
      DispatchQueue.main.async {
        guard let self, generation == self.demo.generation, self.demo.photo?.tiltDeg == tilt,
              self.demo.photo?.quality == quality else { return }
        self.demo.photo?.jpeg = jpeg
      }
    }
  }

  /// Sharpness and brightness of the luma plane (ARKit frames are biplanar YCbCr).
  static func frameQuality(_ buffer: CVPixelBuffer) -> FrameQuality.Measure? {
    guard CVPixelBufferGetPlaneCount(buffer) >= 1 else { return nil }
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
    return FrameQuality.measure(luma: base.assumingMemoryBound(to: UInt8.self),
                                widthPx: CVPixelBufferGetWidthOfPlane(buffer, 0), heightPx: CVPixelBufferGetHeightOfPlane(buffer, 0),
                                bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
  }

  /// `onDevice`: PlateItems + the bundled Core ML classifier (LocalFoodID.swift), no
  /// network. Otherwise the backend's Claude endpoint.
  /// How far past the rim, as a fraction of its radius, food that continues from the plate
  /// is followed (PlateItems.regions `reach`). 1.45 covered every overhang and oval-plate end
  /// in the 2026-12-01 field scans, replayed offline; the crop around the rim is 5% wider.
  static let foodReach = 1.45

  func demoIdentify(onDevice: Bool, _ completion: @escaping (Result<[String: Any], Error>) -> Void) {
    guard demo.stage == .done, let rim = demo.fit?.rim, let table = demo.table else {
      return completion(.failure(RimTapException("Finish the plate scan first.")))
    }
    guard demo.fitError == nil, (demo.fit?.edgeSupport ?? 0) >= (demo.selector?.config.minRimSupport ?? 0.3) else {
      return completion(.failure(RimTapException("The plate outline is uncertain. Restart and recapture before identifying food.")))
    }
    guard let photo = demo.photo, !photo.jpeg.isEmpty else {
      return completion(.failure(RimTapException("No overhead photo yet. Restart and include a view from above.")))
    }
    let base = Bundle.main.object(forInfoDictionaryKey: "TareApiURL") as? String
    let url = base.flatMap { URL(string: $0.trimmingCharacters(in: CharacterSet(charactersIn: "/")) + "/api/food/identify") }
    if !onDevice && url == nil {
      return completion(.failure(RimTapException("No backend configured. Build with TARE_API_URL set.")))
    }
    let classifier = onDevice ? LocalFoodClassifier.shared : nil
    if onDevice && classifier == nil {
      return completion(.failure(RimTapException("The on-device food model is missing from the app.")))
    }
    guard demo.food.phase != .working else { return completion(.failure(RimTapException("Already identifying."))) }
    demo.food = FoodState(phase: .working, source: onDevice ? "on-device" : "claude", model: classifier.map { "FoodClassifier \($0.version)" })
    emit("Identifying the food…")
    let token = Bundle.main.object(forInfoDictionaryKey: "TareApiToken") as? String
    let generation = demo.generation, context = demo.ciContext
    let orbit = demo.orbit, lidarRim = demo.lidar, tableCheckM = demo.tableCheckM, cameraOnly = demo.cameraOnly
    let surfaceHeightM = Numerics.percentile(demo.spots.map(\.surfaceHeightM), 0.5) ?? PipelineConfig.Probe().fallbackSurfaceHeightM

    func finish(_ result: Result<[FoodItem], Error>, dish: [(String, Double)] = [], saved: String? = nil) {
      DispatchQueue.main.async { [weak self] in
        guard let self, generation == self.demo.generation else { return }
        self.demo.food.dish = dish; self.demo.food.saved = saved; self.demo.food.savedCount = FoodScanLog.count
        switch result {
        case .success(let items):
          self.demo.food.phase = .done; self.demo.food.items = items
          self.emit(items.isEmpty ? "No food found on the plate." : "Found \(items.count) item\(items.count == 1 ? "" : "s").")
        case .failure(let error):
          self.demo.food.phase = .failed; self.demo.food.error = "\(error)"
          self.emit("Food identification failed: \(error)")
        }
        self.drawDemo()
        switch result {
        case .success: completion(.success(self.demo.food.status))
        case .failure(let error): completion(.failure(error))
        }
      }
    }

    func lift(_ point: SIMD2<Double>, _ crop: ImageCrop) -> FoodPoint? {
      FoodPointLifter.lift(crop.sensorPixel(normalized: point), keyframe: photo.keyframe,
                           rim: rim, tablePlane: table, surfaceHeightM: surfaceHeightM, reach: Self.foodReach)
    }

    demo.queue.async {
      guard let crop = ImageCrop.around(rim, tablePlane: table, in: photo.keyframe, margin: Self.foodReach + 0.05, rotatedClockwise: true),
            let upright = Self.uprightCrop(photo.jpeg, crop: crop, maxSidePx: 1092) else {
        return finish(.failure(RimTapException("The plate is not inside the overhead photo.")))
      }
      if let classifier {
        do {
          let (scan, image) = try Self.identifyOnDevice(photo: photo, crop: crop, upright: upright, rim: rim, table: table,
                                                        surfaceHeightM: surfaceHeightM, classifier: classifier, context: context)
          let saved = FoodScanLog.save(frameJPEG: photo.jpeg, plate: image, scan: scan, info: [
            "model": "FoodClassifier \(classifier.version)", "tiltDeg": photo.tiltDeg, "photo": photo.json,
            "fusion": classifier.fusion.map { ["alpha": $0.alpha, "beta": $0.beta, "segmenterProbs": scan.fusedWithSegmenter] as Any } ?? NSNull(),
            "rimDiameterMm": rim.radiusM * 2000, "rim": FoodScanLog.rimJSON(rim), "surfaceHeightMm": surfaceHeightM * 1000])
          if let saved {
            FoodScanLog.saveGeometry(folder: saved, keyframe: photo.keyframe, crop: crop, table: table, rim: rim,
                                     surfaceHeightM: surfaceHeightM, scan: scan)
            FoodScanLog.saveOrbit(folder: saved, frames: orbit, table: table, rim: rim, lidarRim: lidarRim,
                                  surfaceHeightM: surfaceHeightM, tableCheckM: tableCheckM, cameraOnly: cameraOnly)
          }
          let items = scan.items.enumerated().compactMap { index, result -> FoodItem? in
            let points = result.points.compactMap { lift($0, crop) }
            guard !points.isEmpty else { return nil }
            return FoodItem(label: result.label, category: result.category, confidence: result.confidence, colorIndex: index,
                            points: points, alternatives: result.topK.dropFirst().map(\.0),
                            measurement: result.measurement, scanIndex: index, maybeBarePlate: result.maybeBarePlate)
          }
          finish(.success(items), dish: scan.dish, saved: saved)
        } catch {
          finish(.failure(error))
        }
        return
      }
      guard let url, let upload = Self.jpeg(upright, context: context) else {
        return finish(.failure(RimTapException("Could not encode the plate photo.")))
      }
      var request = URLRequest(url: url, timeoutInterval: 90)
      request.httpMethod = "POST"
      let boundary = "tare-\(UUID().uuidString)"
      request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
      if let token { request.setValue(token, forHTTPHeaderField: "X-Tare-Token") }
      var body = Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"image\"; filename=\"plate.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".utf8)
      body.append(upload)
      body.append(Data("\r\n--\(boundary)--\r\n".utf8))
      URLSession.shared.uploadTask(with: request, from: body) { data, response, error in
        if let error { return finish(.failure(RimTapException("Could not reach the server: \(error.localizedDescription)"))) }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard let data, let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
          return finish(.failure(RimTapException("Server returned HTTP \(status) with no JSON.")))
        }
        guard status == 200, let items = json["items"] as? [[String: Any]] else {
          return finish(.failure(RimTapException("Server error \(status): \(json["detail"] as? String ?? "unknown")")))
        }
        let lifted = items.enumerated().compactMap { index, item -> FoodItem? in
          let points = (item["points"] as? [[Double]] ?? []).compactMap { p -> FoodPoint? in
            p.count == 2 ? lift(SIMD2(p[0], p[1]), crop) : nil
          }
          guard !points.isEmpty else { return nil }
          return FoodItem(label: item["label"] as? String ?? "food", category: item["category"] as? String ?? "other",
                          confidence: item["confidence"] as? Double ?? 0, colorIndex: index, points: points)
        }
        finish(.success(lifted))
      }.resume()
    }
  }

  /// On-device identification of one photo cropped to the plate: items with their footprint (and,
  /// with LiDAR, height and volume), plus the upright plate image. Also used for the end-of-meal photo.
  static func identifyOnDevice(photo: FoodPhoto, crop: ImageCrop, upright: CIImage, rim: RimEstimate, table: Plane,
                               surfaceHeightM: Double, classifier: LocalFoodClassifier, context: CIContext) throws -> (LocalFoodScan, CGImage) {
    // Bare plate is expected between 78% and 90% of the rim radius; food is searched inside
    // 90% and followed out to `foodReach` where it continues past that.
    guard let interior = crop.outline(of: rim, tablePlane: table, in: photo.keyframe, scale: 0.9, atHeightM: surfaceHeightM),
          let ring = crop.outline(of: rim, tablePlane: table, in: photo.keyframe, scale: 0.78, atHeightM: surfaceHeightM),
          let reach = crop.outline(of: rim, tablePlane: table, in: photo.keyframe, scale: foodReach, atHeightM: surfaceHeightM),
          let image = context.createCGImage(upright, from: upright.extent) else {
      throw RimTapException("The plate is not inside the photo.")
    }
    var scan = try classifier.identify(image, interior: interior, ring: ring, reach: reach, context: context)
    for i in scan.items.indices {
      scan.items[i].measurement = ItemMeasurer.measure(
        grid: scan.mask(of: scan.items[i]), gridW: scan.gridW, gridH: scan.gridH, crop: crop, keyframe: photo.keyframe,
        tablePlane: table, rim: rim, surfaceHeightM: surfaceHeightM)
    }
    // Items that look like bare plate: dropped when LiDAR finds them flat (an empty plate, at
    // the start or end of a meal), kept when it finds height (white food on a white plate).
    // Without LiDAR they stay, flagged for the user.
    let maxHeight = PlateItems.Config().maxBarePlateHeightM
    var kept: [LocalFoodResult] = []
    for var item in scan.items {
      if item.maybeBarePlate, let height = item.measurement?.heightM {
        if height < maxHeight { scan.barePlateItems.append(item); continue }
        item.maybeBarePlate = false
      }
      kept.append(item)
    }
    scan.items = kept
    return (scan, image)
  }

  /// The user renames an item (`label` nil: not food, so it is removed) or the dish
  /// (`index` nil). Logged next to the saved scan so field scans become labeled data.
  func demoCorrect(index: Int?, label: String?) throws -> [String: Any] {
    guard demo.food.phase == .done else { throw RimTapException("Identify the food first.") }
    var entry: [String: Any] = ["time": ISO8601DateFormatter().string(from: Date())]
    if let index {
      guard demo.food.items.indices.contains(index) else { throw RimTapException("No such item.") }
      let item = demo.food.items[index]
      entry["target"] = "item"; entry["scanIndex"] = item.scanIndex as Any
      entry["predicted"] = item.predicted ?? item.label; entry["from"] = item.label; entry["to"] = label ?? NSNull()
      if let label {
        demo.food.items[index].predicted = item.predicted ?? item.label
        demo.food.items[index].label = label
        demo.food.items[index].category = LocalFoodClassifier.shared?.categories[label] ?? "other"
        demo.food.items[index].confidence = 1
      } else {
        demo.food.items.remove(at: index)
      }
    } else {
      guard let label, !demo.food.dish.isEmpty else { throw RimTapException("No dish to correct.") }
      entry["target"] = "dish"; entry["predicted"] = demo.food.dish[0].0
      entry["from"] = demo.food.dishCorrected ?? demo.food.dish[0].0; entry["to"] = label
      demo.food.dishCorrected = label
    }
    demo.food.corrections.append(entry)
    if let saved = demo.food.saved { FoodScanLog.saveCorrections(demo.food.corrections, folder: saved) }
    drawDemo()
    emit(label.map { "Saved: \($0)." } ?? "Removed that item.")
    return demo.food.status
  }

  /// Crops the sensor-orientation JPEG, rotates it upright and scales it down.
  static func uprightCrop(_ jpeg: Data, crop: ImageCrop, maxSidePx: Double) -> CIImage? {
    guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
          let full = CGImageSourceCreateImageAtIndex(source, 0, nil),
          let cropped = full.cropping(to: CGRect(x: crop.x0Px, y: crop.y0Px, width: crop.widthPx, height: crop.heightPx)) else { return nil }
    var image = CIImage(cgImage: cropped)
    if crop.rotatedClockwise { image = image.oriented(.right) }
    let scale = min(1, maxSidePx / max(image.extent.width, image.extent.height))
    image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    return image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
  }

  static func jpeg(_ image: CIImage, context: CIContext) -> Data? {
    guard let color = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    return context.jpegRepresentation(of: image, colorSpace: color,
      options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.88])
  }

  /// Colored discs on each item's points and a floating label above them.
  func drawFood(table: Plane) {
    let up = SIMD3<Float>(table.normalWorld)
    for item in demo.food.items {
      let color = FoodState.palette[item.colorIndex % FoodState.palette.count].0
      for point in item.points {
        let disc = SCNCylinder(radius: 0.006, height: 0.001)
        disc.materials = [demoMaterial(color)]
        let node = SCNNode(geometry: disc)
        node.simdPosition = SIMD3<Float>(point.positionWorld + (demo.heightOffsetM + 0.0005) * table.normalWorld)
        node.simdOrientation = simd_quatf(from: SIMD3(0, 1, 0), to: up)
        demo.node.addChildNode(node)
      }
      let centroid = item.points.map(\.positionWorld).reduce(.zero, +) / Double(item.points.count)
      // The name, and under it the per-100 g marker ("165–328 kcal per 100 g" / "10 g fat, 24 g protein").
      let marker = SCNNode()
      func line(_ string: String, size: CGFloat, weight: UIFont.Weight, y: Float) {
        let text = SCNText(string: string, extrusionDepth: 0)
        text.font = UIFont.systemFont(ofSize: size, weight: weight)
        text.flatness = 0.2
        text.materials = [demoMaterial(color)]
        let node = SCNNode(geometry: text)
        let (minBound, maxBound) = node.boundingBox
        node.pivot = SCNMatrix4MakeTranslation((minBound.x + maxBound.x) / 2, minBound.y, 0)
        node.position = SCNVector3(0, y, 0)
        marker.addChildNode(node)
      }
      line(item.label, size: 10, weight: .bold, y: 0)
      if let n = FoodNutrition.per100g(item.label) {
        for (k, text) in n.markerLines.enumerated() { line(text, size: 5.5, weight: .semibold, y: -8 - 7 * Float(k)) }
      }
      marker.scale = SCNVector3(0.0015, 0.0015, 0.0015)  // 10 pt glyphs ≈ 1.5 cm tall.
      marker.simdPosition = SIMD3<Float>(centroid + (demo.heightOffsetM + 0.04) * table.normalWorld)
      let billboard = SCNBillboardConstraint()
      billboard.freeAxes = .Y
      marker.constraints = [billboard]
      demo.node.addChildNode(marker)
    }
  }
}

extension ItemMeasurement {
  /// Centimeters for the app and the field log.
  var json: [String: Any] {
    var out: [String: Any] = ["areaCm2": footprint.areaM2 * 1e4, "lengthCm": footprint.lengthM * 100,
                              "widthCm": footprint.widthM * 100, "footprintHeightCorrected": footprint.heightCorrected]
    if let heightM { out["heightCm"] = heightM * 100 }
    if let heightUncertaintyM { out["heightUncertaintyCm"] = heightUncertaintyM * 100 }
    if let volumeM3 { out["volumeCm3"] = volumeM3 * 1e6 }
    if let meanHeightM { out["meanHeightCm"] = meanHeightM * 100 }
    return out
  }
}
