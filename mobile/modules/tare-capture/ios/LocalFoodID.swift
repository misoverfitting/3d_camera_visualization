import CoreImage
import CoreML
import Vision
import simd

// On-device food identification, no network. Items come from the learned segmenter
// (LocalFoodSegmenter, ml/foodseg) when the app has it, else from `PlateItems`' color and
// texture rules against the bare plate. The bundled Core ML classifier (ml/foodclass) names
// each item from a padded crop with everything else dimmed, like the training crops, and
// names the whole plate as a dish.
//
// Classifier formats (FoodClassifier.labels.json "format"):
// - "two-head": outputs "dish" (Food-101 classes) and "item" (ingredient classes).
// - v1 (no format): one softmax over every label; the dish is the best Food-101 label.

struct LocalFoodResult {
  var label: String
  var category: String
  var confidence: Double
  var topK: [(String, Double)]
  /// Normalized points in the upright crop.
  var points: [SIMD2<Double>]
  /// Indices into `LocalFoodScan.regions` that make up this item.
  var regions: [Int] = []
  /// Size on the plate (FoodID.swift fills it in).
  var measurement: ItemMeasurement?
  /// Every region looks like the bare plate in color and texture (PlateItems.droppingBarePlate):
  /// probably plate the segmenter called food, unless LiDAR finds height (FoodID.swift).
  var maybeBarePlate = false
}

/// Everything one identification saw, kept for the field log (FoodScanLog.swift).
struct LocalFoodScan {
  struct Region {
    var box: SIMD4<Double>
    var areaFraction: Double
    var topK: [(String, Double)]
    /// The classifier's own best 3, before fusing with the dish and segmenter (ItemFusion).
    var classifierTopK: [(String, Double)] = []
    var points: [SIMD2<Double>]
    var crop: CGImage
    /// The segmenter's class for the region, when the segmenter found it.
    var segmenterClass: String?
    /// Region mask on the analysis grid (`LocalFoodScan.gridW` x `gridH`).
    var mask: [Bool]
    /// Fraction of the region unlike the bare plate in color or texture; nil when not checked.
    var unlikePlate: Double?
  }
  var gridW = 0, gridH = 0
  /// Regions merged by label: what the app shows.
  var items: [LocalFoodResult] = []
  /// Items dropped as bare plate (look like the plate and LiDAR found no height), for the log.
  var barePlateItems: [LocalFoodResult] = []
  /// Every region the segmenter proposed, before merging, in segmenter order.
  var regions: [Region] = []
  /// Best Food-101 dish classes for the whole plate.
  var dish: [(String, Double)] = []
  /// Best classes of any kind for the whole plate.
  var wholePlate: [(String, Double)] = []
  var plateInput: CGImage?
  var overlay: CGImage?
  /// "segmenter <version>" or "plate-items".
  var itemFinder = "plate-items"
  /// The segmenter gave class probabilities, so item names used them (ItemFusion).
  var fusedWithSegmenter = false

  /// Union of the item's region masks on the analysis grid.
  func mask(of item: LocalFoodResult) -> [Bool] {
    var out = [Bool](repeating: false, count: gridW * gridH)
    for r in item.regions where regions.indices.contains(r) {
      for (i, on) in regions[r].mask.enumerated() where on { out[i] = true }
    }
    return out
  }
}

final class LocalFoodClassifier {
  static let name = "FoodClassifier"
  private static var cached: LocalFoodClassifier??

  /// Nil when the model is not in the app bundle.
  static var shared: LocalFoodClassifier? {
    if let cached { return cached }
    let made = try? LocalFoodClassifier()
    cached = .some(made)
    return made
  }

  let model: VNCoreMLModel
  let categories: [String: String]
  let version: String
  /// Food-101 classes: whole dishes, as opposed to the ingredients FoodSeg103 adds.
  let dishes: Set<String>
  /// Two-head models: label lists for the "dish" and "item" outputs.
  let dishLabels: [String]
  let itemLabels: [String]
  var twoHead: Bool { !itemLabels.isEmpty }
  /// Two-head only, when dish_items.json is in the app.
  let fusion: ItemFusion?
  /// Fusion weights tuned on FoodSeg103 val (python -m foodclass.fusion tune).
  static let fusionAlpha = 1.0, fusionBeta = 0.3

  private init() throws {
    let bundle = Bundle.main.url(forResource: "TareCaptureAssets", withExtension: "bundle").flatMap(Bundle.init(url:)) ?? .main
    guard let url = bundle.url(forResource: Self.name, withExtension: "mlmodelc") else { throw RimTapException("No on-device food model in the app.") }
    let config = MLModelConfiguration()
    config.computeUnits = .all
    let ml = try MLModel(contentsOf: url, configuration: config)
    model = try VNCoreMLModel(for: ml)
    let meta = ml.modelDescription.metadata
    version = meta[.versionString] as? String ?? "unknown"
    let user = meta[.creatorDefinedKey] as? [String: String] ?? [:]
    categories = user["categories"].flatMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: String] } ?? [:]
    let labels = bundle.url(forResource: "\(Self.name).labels", withExtension: "json")
      .flatMap { try? Data(contentsOf: $0) }
      .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    let twoHead = labels?["format"] as? String == "two-head"
    dishLabels = twoHead ? labels?["dishes"] as? [String] ?? [] : []
    itemLabels = twoHead ? labels?["items"] as? [String] ?? [] : []
    dishes = Set(labels?["dishes"] as? [String] ?? [])
    let table = bundle.url(forResource: "dish_items", withExtension: "json")
      .flatMap { try? Data(contentsOf: $0) }
      .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
      .map { $0.compactMapValues { $0 as? [String] } }
    let dishNames = dishLabels, itemNames = itemLabels
    fusion = twoHead ? table.map { ItemFusion(dishLabels: dishNames, itemLabels: itemNames, dishItems: $0,
                                              alpha: Self.fusionAlpha, beta: Self.fusionBeta) } : nil
  }

  /// Two-head only: dish and item probabilities in label order.
  func probabilities(_ image: CGImage) throws -> (dish: [Double], item: [Double])? {
    guard twoHead else { return nil }
    let request = VNCoreMLRequest(model: model)
    request.imageCropAndScaleOption = .scaleFill
    try VNImageRequestHandler(cgImage: image).perform([request])
    let outputs = (request.results as? [VNCoreMLFeatureValueObservation]) ?? []
    func vector(_ name: String, _ count: Int) -> [Double]? {
      guard let array = outputs.first(where: { $0.featureName == name })?.featureValue.multiArrayValue, array.count >= count else { return nil }
      return (0..<count).map { array[$0].doubleValue }
    }
    guard let dish = vector("dish", dishLabels.count), let item = vector("item", itemLabels.count) else { return nil }
    return (dish, item)
  }

  /// Segmenter class index (1...) -> item label index, by name.
  private lazy var segmenterToItem: [Int: Int] = {
    guard let classes = LocalFoodSegmenter.shared?.classes else { return [:] }
    let index = Dictionary(itemLabels.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
    var out: [Int: Int] = [:]
    for (c, name) in classes.enumerated() where c > 0 { if let i = index[name] { out[c] = i } }
    return out
  }()

  /// Segmenter probabilities over a region (index 0 = class 1) as item-label probabilities.
  private func itemProbabilities(segmenter probs: [Double]) -> [Double] {
    var out = [Double](repeating: 0, count: itemLabels.count)
    for (j, p) in probs.enumerated() { if let i = segmenterToItem[j + 1] { out[i] += p } }
    let total = out.reduce(0, +)
    return total > 0 ? out.map { $0 / total } : out
  }

  private static func top(_ p: [Double], _ labels: [String], _ k: Int = 3) -> [(String, Double)] {
    Array(p.enumerated().sorted { $0.1 > $1.1 }.prefix(k).map { (labels[$0.0], $0.1) })
  }

  /// Two-head: both outputs, each best first. v1: the single softmax as both.
  func classifyAll(_ image: CGImage) throws -> (dish: [(String, Double)], item: [(String, Double)]) {
    let request = VNCoreMLRequest(model: model)
    request.imageCropAndScaleOption = .scaleFill  // Training squashes the crop too.
    try VNImageRequestHandler(cgImage: image).perform([request])
    if !twoHead {
      let all = ((request.results as? [VNClassificationObservation]) ?? []).map { ($0.identifier, Double($0.confidence)) }
      return (all, all)
    }
    let outputs = (request.results as? [VNCoreMLFeatureValueObservation]) ?? []
    func ranked(_ name: String, _ labels: [String]) -> [(String, Double)] {
      guard let array = outputs.first(where: { $0.featureName == name })?.featureValue.multiArrayValue else { return [] }
      let count = min(labels.count, array.count)
      return (0..<count).map { (labels[$0], array[$0].doubleValue) }.sorted { $0.1 > $1.1 }
    }
    return (ranked("dish", dishLabels), ranked("item", itemLabels))
  }

  /// Best 3 item labels for a region crop.
  func classify(_ image: CGImage) throws -> [(String, Double)] {
    Array(try classifyAll(image).item.prefix(3))
  }

  /// `interior`, `ring` and `reach` are rim outlines in the image's normalized coordinates:
  /// food is searched inside `interior`, and followed out to `reach` where it continues past
  /// it (PlateItems.regions); between `ring` and `interior` is taken as bare plate.
  func identify(_ image: CGImage, interior: [SIMD2<Double>], ring: [SIMD2<Double>], reach: [SIMD2<Double>],
                context: CIContext) throws -> LocalFoodScan {
    let analysisSide = 256.0
    let scale = min(1, analysisSide / Double(max(image.width, image.height)))
    let w = max(16, Int((Double(image.width) * scale).rounded())), h = max(16, Int((Double(image.height) * scale).rounded()))
    var rgba = [UInt8](repeating: 0, count: w * h * 4)
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let drawn = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return LocalFoodScan() }
    drawn.interpolationQuality = .medium
    drawn.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    let inside = PlateItems.rasterize(interior, widthPx: w, heightPx: h)
    let bare = zip(inside, PlateItems.rasterize(ring, widthPx: w, heightPx: h)).map { $0 && !$1 }
    let searched = zip(inside, PlateItems.rasterize(reach, widthPx: w, heightPx: h)).map { $0 || $1 }
    var scan = LocalFoodScan()
    scan.gridW = w; scan.gridH = h
    let found: [ItemRegion]
    var unlikePlate: [Double]?
    var segProbs: LocalFoodSegmenter.ClassProbs?
    if let segmenter = LocalFoodSegmenter.shared {
      let out = try segmenter.run(image, widthPx: w, heightPx: h)
      segProbs = out.probs
      scan.fusedWithSegmenter = out.probs != nil
      found = PlateItems.regions(labels: out.labels, widthPx: w, heightPx: h, interior: inside, reach: searched)
      // The segmenter calls some bare plate food (white plates as ice cream or milk).
      unlikePlate = PlateItems.droppingBarePlate(found, image: RGBImage(widthPx: w, heightPx: h, rgba: rgba), ring: bare).unlike
      scan.itemFinder = "segmenter \(segmenter.version)"
    } else {
      found = PlateItems.segment(RGBImage(widthPx: w, heightPx: h, rgba: rgba), interior: inside, ring: bare)
    }

    let full = CIImage(cgImage: image)
    let insideCount = max(1, inside.filter { $0 }.count)

    // Whole plate first: its dish guess steers the item names (ItemFusion).
    // The interior plus any food followed past it, the rest dimmed, as one "item".
    var plateMask = inside
    for region in found { for (i, on) in region.mask.enumerated() where on { plateMask[i] = true } }
    var dishPrior: [Double]?
    if let plate = Self.region(of: plateMask, widthPx: w, heightPx: h), let input = itemCrop(full, region: plate, context: context) {
      let all = try classifyAll(input)
      scan.plateInput = input
      scan.wholePlate = Array(all.item.prefix(3))
      scan.dish = Array(all.dish.filter { twoHead || dishes.contains($0.0) }.prefix(3))
      if let fusion, let p = try probabilities(input) { dishPrior = fusion.prior(dish: p.dish, itemCount: itemLabels.count) }
    }

    var results: [LocalFoodResult] = []
    for (regionIndex, region) in found.enumerated() {
      guard let crop = itemCrop(full, region: region, context: context) else { continue }
      var top: [(String, Double)], own: [(String, Double)]
      if let fusion, let p = try probabilities(crop) {
        own = Self.top(p.item, itemLabels)
        let seg = segProbs.map { itemProbabilities(segmenter: $0.mean(over: region.mask, widthPx: w, heightPx: h)) }
        top = Self.top(fusion.fuse(item: p.item, seg: seg, prior: dishPrior), itemLabels)
      } else {
        own = try classify(crop); top = own
      }
      scan.regions.append(.init(box: region.box, areaFraction: Double(region.areaPx) / Double(insideCount),
                                topK: top, classifierTopK: own, points: region.points, crop: crop,
                                segmenterClass: LocalFoodSegmenter.shared?.className(region.classIndex), mask: region.mask,
                                unlikePlate: unlikePlate?[regionIndex]))
      guard let best = top.first else { continue }
      results.append(LocalFoodResult(label: best.0, category: categories[best.0] ?? "other", confidence: best.1, topK: top, points: region.points,
                                     regions: [scan.regions.count - 1]))
    }
    scan.items = Self.mergeSameLabel(results)
    let minUnlike = PlateItems.Config().minUnlikePlateFraction
    for i in scan.items.indices {
      let fractions = scan.items[i].regions.map { scan.regions[$0].unlikePlate }
      scan.items[i].maybeBarePlate = !fractions.isEmpty && fractions.allSatisfy { ($0 ?? 1) < minUnlike }
    }
    scan.overlay = overlay(full, regions: found, searched: searched, bare: bare, widthPx: w, heightPx: h, context: context)
    return scan
  }

  /// Color clustering often splits one food (light and shaded rice, say) into several
  /// regions; regions that get the same label are one item, keeping 3 well-spread points.
  static func mergeSameLabel(_ results: [LocalFoodResult]) -> [LocalFoodResult] {
    var merged: [LocalFoodResult] = []
    for result in results {
      if let i = merged.firstIndex(where: { $0.label == result.label }) {
        merged[i].points += result.points
        merged[i].regions += result.regions
        merged[i].confidence = max(merged[i].confidence, result.confidence)
      } else {
        merged.append(result)
      }
    }
    return merged.map { item in
      var item = item
      guard item.points.count > 3 else { return item }
      var chosen = [item.points[0]]  // Points of the largest region come first.
      while chosen.count < 3 {
        let next = item.points.max { a, b in
          chosen.map { simd_distance(a, $0) }.min()! < chosen.map { simd_distance(b, $0) }.min()!
        }!
        chosen.append(next)
      }
      item.points = chosen
      return item
    }
  }

  /// A mask as a region, with its bounding box; nil when empty.
  static func region(of mask: [Bool], widthPx w: Int, heightPx h: Int) -> ItemRegion? {
    var x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0
    for y in 0..<h { for x in 0..<w where mask[y * w + x] {
      x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y); area += 1
    } }
    guard area > 0 else { return nil }
    let box = SIMD4(Double(x0) / Double(w), Double(y0) / Double(h), Double(x1 + 1) / Double(w), Double(y1 + 1) / Double(h))
    return ItemRegion(widthPx: w, heightPx: h, mask: mask, areaPx: area, box: box, points: [])
  }

  /// Box padded 12.5% per side, background dimmed to 35% (autolabel.verify.crop).
  private func itemCrop(_ full: CIImage, region: ItemRegion, context: CIContext) -> CGImage? {
    let W = full.extent.width, H = full.extent.height
    let bw = (region.box.z - region.box.x) * W, bh = (region.box.w - region.box.y) * H
    let x0 = max(0, region.box.x * W - 0.125 * bw), x1 = min(W, region.box.z * W + 0.125 * bw)
    let y0 = max(0, region.box.y * H - 0.125 * bh), y1 = min(H, region.box.w * H + 0.125 * bh)
    guard x1 - x0 >= 8, y1 - y0 >= 8 else { return nil }
    // Mask as a gray image. CIImage(bitmapData:) takes rows top first, like the mask, so
    // no flip: flipping here mirrored the mask vertically inside the crop (field scans of
    // 2026-11-28), so the classifier saw dimmed food and bright bare plate.
    var gray = [UInt8](repeating: 0, count: region.widthPx * region.heightPx)
    for i in 0..<(region.widthPx * region.heightPx) where region.mask[i] { gray[i] = 255 }
    let maskImage = CIImage(bitmapData: Data(gray), bytesPerRow: region.widthPx,
                            size: CGSize(width: region.widthPx, height: region.heightPx), format: .L8, colorSpace: nil)
      .transformed(by: CGAffineTransform(scaleX: W / CGFloat(region.widthPx), y: H / CGFloat(region.heightPx)))
    let dim = full.applyingFilter("CIColorMatrix", parameters: [
      "inputRVector": CIVector(x: 0.35, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: 0, y: 0.35, z: 0, w: 0),
      "inputBVector": CIVector(x: 0, y: 0, z: 0.35, w: 0)])
    let blended = full.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: dim, kCIInputMaskImageKey: maskImage])
    // Box is in top-left coordinates; Core Image's y runs up.
    let rect = CGRect(x: x0, y: H - y1, width: x1 - x0, height: y1 - y0)
    return context.createCGImage(blended, from: rect)
  }

  /// The plate photo with each region tinted in palette order (region i = palette i), the
  /// bare-plate sample ring tinted blue and everything outside the searched area darkened.
  private func overlay(_ full: CIImage, regions: [ItemRegion], searched: [Bool], bare: [Bool],
                       widthPx w: Int, heightPx h: Int, context: CIContext) -> CGImage? {
    var rgba = [UInt8](repeating: 0, count: w * h * 4)
    func paint(_ i: Int, _ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat) {
      let o = i * 4  // Rows top first, like the masks (see itemCrop).
      rgba[o] = UInt8(r * a * 255); rgba[o + 1] = UInt8(g * a * 255); rgba[o + 2] = UInt8(b * a * 255); rgba[o + 3] = UInt8(a * 255)
    }
    for i in 0..<(w * h) {
      if bare[i] { paint(i, 0.2, 0.4, 1, 0.3) } else if !searched[i] { paint(i, 0, 0, 0, 0.55) }
    }
    for (index, region) in regions.enumerated() {
      var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
      FoodState.palette[index % FoodState.palette.count].0.getRed(&r, green: &g, blue: &b, alpha: &a)
      for i in 0..<(w * h) where region.mask[i] { paint(i, r, g, b, 0.5) }
    }
    guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    let tint = CIImage(bitmapData: Data(rgba), bytesPerRow: w * 4, size: CGSize(width: w, height: h), format: .RGBA8, colorSpace: space)
      .samplingNearest()
      .transformed(by: CGAffineTransform(scaleX: full.extent.width / CGFloat(w), y: full.extent.height / CGFloat(h)))
    return context.createCGImage(tint.composited(over: full), from: full.extent)
  }
}
