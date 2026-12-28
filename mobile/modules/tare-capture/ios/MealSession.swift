import ARKit
import CoreImage
import simd

// The meal around the plate scan: a scale under the plate, the starting weight once probing is
// done, eating, "All done", a photo of what is left, and the intake (MealScan/MealIntake.swift).
// The plate's own weight is never needed. There is no Bluetooth scale yet, so `SimulatedScale`
// stands in: it follows the probe, simulated bites and the end photo, and is labeled as such.

/// Something that reports the weight on the plate. A Bluetooth scale would push samples through
/// `onSample` as they arrive; the simulated one is ticked from the AR frame loop.
protocol MealScale: AnyObject {
  var name: String { get }
  var simulated: Bool { get }
  var onSample: ((WeightSample) -> Void)? { get set }
  func tick(timeS: Double)
}

/// A pretend scale: a 520 g plate plus the food, ±0.4 g of noise, an unsteady push while the
/// probe is in the food, and buttons for bites, added food and lifting the plate.
final class SimulatedScale: MealScale {
  let name = "Simulated scale"
  let simulated = true
  var onSample: ((WeightSample) -> Void)?
  var plateG = 520.0
  var foodG = 380.0
  var pressing = false
  var lifted = false
  private var lastTickS = -1.0

  func tick(timeS: Double) {
    guard timeS - lastTickS >= 0.1 else { return }
    lastTickS = timeS
    var grams = lifted ? 0 : plateG + foodG
    if pressing && !lifted { grams += 120 + 80 * sin(timeS * 5) }
    onSample?(WeightSample(timeS: timeS, grams: grams + Double.random(in: -0.4...0.4)))
  }

  func act(_ action: String) {
    switch action {
    case "bite": foodG = max(0, foodG - Double.random(in: 10...20))
    case "add": foodG += 50
    case "lift": lifted = true
    case "putBack": lifted = false
    default: break
    }
  }
}

struct MealState {
  enum Phase: String { case off, waitingStart, eating, endPhoto, measuring, done }

  /// A food at the start of the meal: the name the classifier gave (for matching the end photo),
  /// the name shown (after corrections, for nutrition), where it is and how big.
  struct Start {
    var label: String
    var seen: LeftoverMatcher.Seen
    var gramsEstimate: Double
  }

  var phase = Phase.off
  var scale: MealScale?
  var weighing = MealWeighing()
  var lastSample: WeightSample?
  var start: [Start] = []
  var fractionsLeft: [Double]?
  var cleanPlate = false
  var result: IntakeResult?
  var error: String?
  /// Simulated scale: when to take the finishing weight after the end photo changed it.
  var finishAtS: Double?
  var endPhotoJPEG: Data?

  var status: [String: Any] {
    var out: [String: Any] = ["phase": phase.rawValue, "addedG": weighing.addedG, "suggestDone": weighing.suggestDone,
                              "lifted": weighing.events.contains { if case .lifted = $0 { return true }; return false },
                              "scanSpreadG": weighing.watchedSpreadG]
    if let scale {
      var s: [String: Any] = ["name": scale.name, "simulated": scale.simulated]
      if let lastSample { s["grams"] = lastSample.grams }
      if let steady = weighing.steadyG { s["steadyG"] = steady }
      out["scale"] = s
    }
    if let startG = weighing.startG { out["startG"] = startG }
    if let endG = weighing.endG { out["endG"] = endG }
    if let eatenG = weighing.eatenG { out["eatenG"] = eatenG }
    out["events"] = weighing.events.map { event -> [String: Any] in
      switch event {
      case .added(let grams, _): return ["type": "added", "grams": grams]
      case .lifted: return ["type": "lifted"]
      }
    }
    if let error { out["error"] = error }
    if let result {
      out["result"] = [
        "eatenG": result.eatenG, "kcalLow": result.kcalLow, "kcalHigh": result.kcalHigh, "fatG": result.fatG,
        "proteinG": result.proteinG, "carbsG": result.carbsG, "cleanPlate": result.cleanPlate, "unknownG": result.unknownG,
        "items": result.items.map { item -> [String: Any] in
          var row: [String: Any] = ["label": item.label, "eatenG": item.eatenG, "fractionLeft": item.fractionLeft]
          if let lo = item.kcalLow, let hi = item.kcalHigh { row["kcalLow"] = lo; row["kcalHigh"] = hi }
          if let fat = item.fatG { row["fatG"] = fat }
          if let protein = item.proteinG { row["proteinG"] = protein }
          return row
        },
      ] as [String: Any]
    }
    return out
  }
}

extension TareCaptureView {
  /// Called for every AR frame while the plate demo is on: feeds the scale into the meal.
  func mealTick(_ frame: ARFrame) {
    if demo.meal.scale == nil {
      let scale = SimulatedScale()
      scale.onSample = { [weak self] sample in self?.mealSample(sample) }
      demo.meal.scale = scale
    }
    if let sim = demo.meal.scale as? SimulatedScale { sim.pressing = demo.probe.running }
    demo.meal.scale?.tick(timeS: frame.timestamp)
    if let at = demo.meal.finishAtS, frame.timestamp >= at {
      demo.meal.finishAtS = nil
      mealCompute()
    }
  }

  private func mealSample(_ sample: WeightSample) {
    demo.meal.lastSample = sample
    demo.meal.weighing.add(sample, pressed: demo.probe.running, watching: demo.stage == .capturing)
    switch (demo.meal.phase, demo.meal.weighing.phase) {
    case (.waitingStart, .eating):
      demo.meal.phase = .eating
      emit(String(format: "Weighed %.0f g on the scale. Enjoy your meal, then tap All done.", demo.meal.weighing.startG ?? 0))
    case (.eating, .ended):
      // The plate came off the scale: the meal is over, its finishing weight is known.
      demo.meal.phase = .endPhoto
      emit("The plate was lifted off the scale. If anything was left, put it back and take a photo; otherwise choose Plate was clean.")
    default:
      break
    }
  }

  /// Starts the meal: the next steady weight is the starting weight. Runs by itself when probing
  /// finishes; the app also offers it when probing is skipped.
  func mealStart() {
    guard demo.food.phase == .done, demo.meal.phase == .off, let table = demo.table else {
      return emit("Identify the food first.")
    }
    let items = demo.food.items
    let useVolume = !items.isEmpty && items.allSatisfy { $0.measurement?.volumeM3 != nil }
    demo.meal.start = items.map { item in
      let center = item.points.map { table.coordinates2D($0.positionWorld) }.reduce(.zero, +) / Double(max(1, item.points.count))
      let area = item.measurement?.footprint.areaM2 ?? 0
      let volume = item.measurement?.volumeM3
      // Density 1 g/cm³ and, without LiDAR, a 2 cm mean height: only the ratios between foods
      // matter, since the scale sets the total.
      let grams = useVolume ? (volume ?? 0) * 1e6 : area * 0.02 * 1e6
      return MealState.Start(label: item.label, seen: .init(label: item.predicted ?? item.label, center: center, areaM2: area,
                                                            volumeM3: volume), gramsEstimate: grams)
    }
    if let sim = demo.meal.scale as? SimulatedScale, demo.meal.weighing.startG == nil {
      let estimate = demo.meal.start.map(\.gramsEstimate).reduce(0, +)
      sim.foodG = estimate > 20 ? estimate : 380
      sim.foodG -= demo.probe.done > 0 ? 2 : 0     // what the probe carried away
    }
    demo.meal.weighing.beginMeal()
    demo.meal.phase = .waitingStart
    emit("Weighing the plate…")
  }

  func mealDone() {
    guard demo.meal.phase == .eating else { return }
    demo.meal.phase = .endPhoto
    emit("Hold the phone over the plate so all of it is in view, then tap Take photo.")
  }

  /// Photo of what is left, compared with the start.
  func mealPhoto() {
    guard demo.meal.phase == .endPhoto, let rim = demo.fit?.rim, let table = demo.table else { return }
    guard let frame = preview.session.currentFrame, case .normal = frame.camera.trackingState else {
      return emit("Tracking is limited. Hold still over the plate and try again.")
    }
    guard let classifier = LocalFoodClassifier.shared else { return emit("The on-device food model is missing from the app.") }
    let keyframe = Keyframe(frame: frame, id: -2, includeDepth: true)
    let buffer = frame.capturedImage, context = demo.ciContext, generation = demo.generation
    let surfaceHeightM = Numerics.percentile(demo.spots.map(\.surfaceHeightM), 0.5) ?? PipelineConfig.Probe().fallbackSurfaceHeightM
    let start = demo.meal.start
    demo.meal.phase = .measuring
    demo.meal.error = nil
    emit("Looking at what's left…")
    demo.queue.async { [weak self] in
      let outcome: Result<([Double], Data), Error> = Result {
        guard let jpeg = OrbitFrame.jpeg(buffer, context: context) else { throw RimTapException("Could not read the camera image.") }
        let photo = FoodPhoto(keyframe: keyframe, jpeg: jpeg, tiltDeg: 0)
        guard let crop = ImageCrop.around(rim, tablePlane: table, in: keyframe, margin: Self.foodReach + 0.05, rotatedClockwise: true),
              let upright = Self.uprightCrop(jpeg, crop: crop, maxSidePx: 1092) else {
          throw RimTapException("The whole plate needs to be in view. Step back a little and try again.")
        }
        let (scan, _) = try Self.identifyOnDevice(photo: photo, crop: crop, upright: upright, rim: rim, table: table,
                                                  surfaceHeightM: surfaceHeightM, classifier: classifier, context: context)
        // No one reviews the end photo, and a cleared plate is the usual sight: items that look
        // like bare plate are not leftovers (on LiDAR phones flat ones are already dropped).
        let end = scan.items.filter { !$0.maybeBarePlate }.compactMap { item -> LeftoverMatcher.Seen? in
          let points = item.points.compactMap {
            FoodPointLifter.lift(crop.sensorPixel(normalized: $0), keyframe: keyframe, rim: rim, tablePlane: table,
                                 surfaceHeightM: surfaceHeightM, reach: Self.foodReach)
          }
          guard !points.isEmpty else { return nil }
          let center = points.map { table.coordinates2D($0.positionWorld) }.reduce(.zero, +) / Double(points.count)
          return .init(label: item.label, center: center, areaM2: item.measurement?.footprint.areaM2 ?? 0,
                       volumeM3: item.measurement?.volumeM3)
        }
        return (LeftoverMatcher.fractionsLeft(start: start.map(\.seen), end: end), jpeg)
      }
      DispatchQueue.main.async {
        guard let self, generation == self.demo.generation else { return }
        switch outcome {
        case .success(let (fractions, jpeg)):
          self.demo.meal.endPhotoJPEG = jpeg
          self.mealLeftovers(fractions, clean: false)
        case .failure(let error):
          self.demo.meal.phase = .endPhoto
          self.demo.meal.error = "\(error)"
          self.emit("\(error)")
        }
      }
    }
  }

  /// Nothing left: no photo needed.
  func mealClean() {
    guard demo.meal.phase == .endPhoto else { return }
    demo.meal.phase = .measuring
    mealLeftovers(Array(repeating: 0, count: demo.meal.start.count), clean: true)
  }

  private func mealLeftovers(_ fractions: [Double], clean: Bool) {
    demo.meal.fractionsLeft = fractions
    demo.meal.cleanPlate = clean
    if let sim = demo.meal.scale as? SimulatedScale, demo.meal.weighing.phase == .eating {
      // The pretend scale has no real food on it: leave on it what the photo says is left.
      let estimates = demo.meal.start.map(\.gramsEstimate)
      let total = estimates.reduce(0, +)
      let leftShare = total > 0 ? zip(estimates, fractions).map { $0 * $1 }.reduce(0, +) / total : (clean ? 0 : 0.3)
      sim.foodG = min(sim.foodG, (demo.meal.weighing.startG.map { $0 - sim.plateG } ?? sim.foodG) * leftShare + demo.meal.weighing.addedG * leftShare)
      demo.meal.finishAtS = (demo.meal.lastSample?.timeS ?? 0) + 1.6   // let the new weight settle
      emit("Weighing what's left…")
    } else {
      mealCompute()
    }
  }

  private func mealCompute() {
    var meal = demo.meal
    meal.weighing.finish()
    guard let eatenG = meal.weighing.eatenG else {
      meal.phase = .endPhoto
      meal.error = "The scale reading wasn't steady. Make sure nothing is touching the plate and try again."
      demo.meal = meal
      return emit(meal.error!)
    }
    let fractions = meal.fractionsLeft ?? Array(repeating: 0, count: meal.start.count)
    let items = meal.start.enumerated().map { i, s in
      IntakeItem(label: s.label, startGramsEstimate: s.gramsEstimate, fractionLeft: i < fractions.count ? fractions[i] : 0,
                 per100g: FoodNutrition.per100g(s.label))
    }
    let result = IntakeCalculator.compute(items, eatenG: eatenG)
    meal.result = result
    meal.phase = .done
    demo.meal = meal
    if let folder = demo.food.saved {
      FoodScanLog.saveMeal(meal.status, endPhotoJPEG: meal.endPhotoJPEG, folder: folder)
    }
    emit(String(format: "You ate %.0f g: about %.0f–%.0f kcal.", result.eatenG, result.kcalLow, result.kcalHigh))
  }

  /// The headline while a meal is under way (the status refresh would otherwise replace it).
  func mealMessage() -> String? {
    let meal = demo.meal
    switch meal.phase {
    case .off: return nil
    case .waitingStart: return "Weighing the plate… keep hands and utensils off it for a moment."
    case .eating:
      return meal.weighing.suggestDone ? "Finished? Tap All done when you are." : "Enjoy your meal. Tap All done when you've finished."
    case .endPhoto:
      if let error = meal.error { return error }
      return meal.weighing.phase == .ended
        ? "The plate was lifted off the scale. If anything was left, put it back and take a photo; otherwise choose Plate was clean."
        : "Hold the phone over the plate so all of it is in view, then tap Take photo."
    case .measuring: return "Measuring what's left…"
    case .done:
      guard let r = meal.result else { return nil }
      return String(format: "You ate %.0f g: about %.0f–%.0f kcal.", r.eatenG, r.kcalLow, r.kcalHigh)
    }
  }

  func simScale(_ action: String) {
    (demo.meal.scale as? SimulatedScale)?.act(action)
  }
}
