import Foundation
import simd

// After-the-meal intake from a scale under the plate (hardware/utensil/README.md, section D).
// The plate's own weight is never needed: what was eaten is the weight before the meal minus
// the weight after it (plus anything added during the meal). A photo of the plate at the end,
// compared with the start, says which foods the eaten grams came from.

public struct WeightSample: Sendable, Equatable {
  public var timeS: Double
  public var grams: Double
  public init(timeS: Double, grams: Double) { self.timeS = timeS; self.grams = grams }
}

/// Follows the scale through a meal: the starting weight, food added along the way, the plate
/// being lifted off (which ends the meal by itself), and the finishing weight.
public struct MealWeighing: Sendable {
  public struct Config: Sendable {
    /// A reading is steady when it stays within `steadyToleranceG` for `steadyWindowS`.
    public var steadyWindowS = 1.0
    public var steadyToleranceG = 2.0
    /// Below this the plate is off the scale. Source: initial guess (lightest saucers ~100 g).
    public var liftedBelowG = 30.0
    /// A steady rise bigger than this, during the meal, is food added. Source: initial guess.
    public var addedStepG = 15.0
    /// Suggest "All done" after this long without the weight dropping. Source: initial guess.
    public var idlePromptS = 600.0
    public init() {}
  }

  public enum Phase: String, Sendable { case waiting, starting, eating, ended }
  public enum Event: Sendable, Equatable {
    case added(grams: Double, timeS: Double)
    case lifted(timeS: Double)
  }

  public var config: Config
  public private(set) var phase = Phase.waiting
  public private(set) var startG: Double?
  public private(set) var endG: Double?
  public private(set) var addedG = 0.0
  public private(set) var events: [Event] = []
  /// Latest steady reading, and when the weight last went down (a bite).
  public private(set) var steadyG: Double?
  public private(set) var lastDropS: Double?
  /// Steady readings taken while something pressed on the plate (the probe) are skipped.
  public private(set) var ignoredSamples = 0
  /// Biggest spread of steady readings while `watching` (the scan), to catch a disturbed scale.
  public private(set) var watchedSpreadG = 0.0
  private var window: [WeightSample] = []
  private var watchRange: (Double, Double)?
  private var lastTimeS = 0.0

  public init(config: Config = Config()) { self.config = config }

  /// Grams eaten, once the meal has ended.
  public var eatenG: Double? {
    guard let startG, let endG else { return nil }
    return max(0, startG + addedG - endG)
  }

  /// No drop in weight for `idlePromptS` during the meal.
  public var suggestDone: Bool {
    guard phase == .eating, let since = lastDropS ?? startTimeS else { return false }
    return lastTimeS - since >= config.idlePromptS
  }
  private var startTimeS: Double?

  /// The next steady reading becomes the starting weight (after probing, so the probe's push and
  /// whatever it carried away are not counted).
  public mutating func beginMeal() {
    guard phase == .waiting else { return }
    phase = .starting
  }

  /// Ends the meal with the current steady reading, unless lifting the plate already ended it.
  public mutating func finish() {
    guard phase == .eating else { return }
    endG = steadyG
    phase = .ended
  }

  /// `pressed`: something other than food is pushing on the plate (the probe is in the food).
  /// `watching`: the scan is running; steady readings should not move.
  public mutating func add(_ sample: WeightSample, pressed: Bool = false, watching: Bool = false) {
    lastTimeS = sample.timeS
    window.append(sample)
    window.removeAll { sample.timeS - $0.timeS > config.steadyWindowS }
    guard let first = window.first, sample.timeS - first.timeS >= config.steadyWindowS * 0.9 else { return }
    let values = window.map(\.grams)
    guard let lo = values.min(), let hi = values.max(), hi - lo <= config.steadyToleranceG else { return }
    if pressed { ignoredSamples += 1; return }
    let value = values.reduce(0, +) / Double(values.count)
    if watching {
      let range = watchRange.map { (min($0.0, value), max($0.1, value)) } ?? (value, value)
      watchRange = range
      watchedSpreadG = range.1 - range.0
    }
    let previous = steadyG
    steadyG = value
    switch phase {
    case .waiting, .ended:
      break
    case .starting:
      guard value >= config.liftedBelowG else { return }
      startG = value; startTimeS = sample.timeS; phase = .eating
    case .eating:
      guard let previous else { return }
      if value < config.liftedBelowG {
        // Plate off the scale: the meal ended at the last reading with the plate on it.
        events.append(.lifted(timeS: sample.timeS))
        endG = previous; steadyG = previous; phase = .ended
      } else if value - previous > config.addedStepG {
        events.append(.added(grams: value - previous, timeS: sample.timeS))
        addedG += value - previous
      } else if previous - value > config.steadyToleranceG {
        lastDropS = sample.timeS
      }
    }
  }
}

/// One food at the start of the meal, as the camera saw it, and what the end photo shows.
public struct IntakeItem: Sendable {
  public var label: String
  /// The camera's grams at the start (volume or footprint x density). Only the ratios between
  /// items matter: the scale sets the total.
  public var startGramsEstimate: Double
  /// Share left on the plate at the end, 0...1, from the end photo.
  public var fractionLeft: Double
  public var per100g: Per100g?

  public init(label: String, startGramsEstimate: Double, fractionLeft: Double, per100g: Per100g?) {
    self.label = label; self.startGramsEstimate = startGramsEstimate
    self.fractionLeft = fractionLeft; self.per100g = per100g
  }
}

public struct IntakeResult: Sendable {
  public struct Item: Sendable {
    public var label: String
    public var eatenG: Double
    public var fractionLeft: Double
    public var kcalLow: Double?, kcalHigh: Double?
    public var fatG: Double?, proteinG: Double?, carbsG: Double?
  }
  public var items: [Item]
  public var eatenG: Double
  /// Nothing measurable left on the plate.
  public var cleanPlate: Bool
  public var kcalLow: Double { items.compactMap(\.kcalLow).reduce(0, +) }
  public var kcalHigh: Double { items.compactMap(\.kcalHigh).reduce(0, +) }
  public var fatG: Double { items.compactMap(\.fatG).reduce(0, +) }
  public var proteinG: Double { items.compactMap(\.proteinG).reduce(0, +) }
  public var carbsG: Double { items.compactMap(\.carbsG).reduce(0, +) }
  /// Grams of food the app has no nutrition for (unknown names).
  public var unknownG: Double { items.filter { $0.kcalLow == nil }.map(\.eatenG).reduce(0, +) }
}

public enum IntakeCalculator {
  /// Splits the scale's eaten grams across items in proportion to what the camera says each lost
  /// (start estimate x share eaten). The scale fixes the total, so the camera's overall scale and
  /// density errors cancel; a food that is untouched gets nothing, one that is gone gets all of
  /// its share. If the camera sees nothing eaten but the scale does, the split follows the start.
  public static func compute(_ items: [IntakeItem], eatenG: Double, cleanBelow: Double = 0.03) -> IntakeResult {
    let eatenShare = items.map { max(0, $0.startGramsEstimate) * (1 - min(1, max(0, $0.fractionLeft))) }
    let starts = items.map { max(0, $0.startGramsEstimate) }
    let weights = eatenShare.reduce(0, +) > 1e-6 ? eatenShare : starts
    let total = weights.reduce(0, +)
    let out = items.enumerated().map { i, item -> IntakeResult.Item in
      let grams = total > 1e-9 ? eatenG * weights[i] / total : eatenG / Double(max(1, items.count))
      let n = item.per100g, k = grams / 100
      return .init(label: item.label, eatenG: grams, fractionLeft: item.fractionLeft,
                   kcalLow: n.map { $0.kcalLow * k }, kcalHigh: n.map { $0.kcalHigh * k },
                   fatG: n.map { $0.fatG * k }, proteinG: n.map { $0.proteinG * k }, carbsG: n.map { $0.carbsG * k })
    }
    return IntakeResult(items: out, eatenG: eatenG, cleanPlate: items.allSatisfy { $0.fractionLeft < cleanBelow })
  }
}

/// Matches the foods in the end photo to those at the start and says how much of each is left.
public enum LeftoverMatcher {
  public struct Seen: Sendable {
    public var label: String
    /// Middle of the food on the plate, in table-plane meters.
    public var center: SIMD2<Double>
    public var areaM2: Double
    /// LiDAR volume when both photos have it.
    public var volumeM3: Double?
    public init(label: String, center: SIMD2<Double>, areaM2: Double, volumeM3: Double? = nil) {
      self.label = label; self.center = center; self.areaM2 = areaM2; self.volumeM3 = volumeM3
    }
  }

  /// For each start food: end foods with the same name count toward it; an end food with another
  /// name counts toward the nearest start food within `maxShiftM` (partly eaten food is often
  /// renamed). Volume ratio when both have volume, else area ratio, capped at 1.
  public static func fractionsLeft(start: [Seen], end: [Seen], maxShiftM: Double = 0.04) -> [Double] {
    var area = Array(repeating: 0.0, count: start.count)
    var volume = Array(repeating: 0.0, count: start.count)
    var volumeKnown = Array(repeating: true, count: start.count)
    for food in end {
      let sameName = start.indices.filter { start[$0].label == food.label }
      let candidates = sameName.isEmpty ? start.indices.filter { simd_distance(start[$0].center, food.center) <= maxShiftM } : sameName
      guard let i = candidates.min(by: { simd_distance(start[$0].center, food.center) < simd_distance(start[$1].center, food.center) }) else { continue }
      area[i] += food.areaM2
      if let v = food.volumeM3 { volume[i] += v } else { volumeKnown[i] = false }
    }
    return start.indices.map { i in
      let s = start[i]
      if area[i] == 0 { return 0 }
      if volumeKnown[i], let v0 = s.volumeM3, v0 > 0 { return min(1, volume[i] / v0) }
      return s.areaM2 > 0 ? min(1, area[i] / s.areaM2) : 0
    }
  }
}
