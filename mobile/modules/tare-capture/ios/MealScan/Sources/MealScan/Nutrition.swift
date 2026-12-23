import Foundation

/// Nutrition per 100 g of one food, for the markers shown before eating. Until the probe measures
/// the food, this is the range across the usual preparations of the identified food
/// (ml/foodclass/nutrition_table.py builds the table from Nutrition5k's USDA-derived data).
/// Per 100 g needs no weight: how much is on the plate is only known after the meal, from the scale.
public struct Per100g: Equatable, Sendable {
  public var kcalLow: Double
  public var kcalHigh: Double
  public var fatG: Double
  public var proteinG: Double
  public var carbsG: Double
  /// The table has no real equivalent; the nearest food stands in.
  public var proxy = false
  /// One database value with an assumed +-10%, rather than a spread across preparations.
  public var assumedRange = false

  public init(kcalLow: Double, kcalHigh: Double, fatG: Double, proteinG: Double, carbsG: Double,
              proxy: Bool = false, assumedRange: Bool = false) {
    self.kcalLow = kcalLow; self.kcalHigh = kcalHigh; self.fatG = fatG; self.proteinG = proteinG
    self.carbsG = carbsG; self.proxy = proxy; self.assumedRange = assumedRange
  }

  /// "165–328 kcal" (one number when the ends round to the same value).
  public var kcalText: String {
    let lo = Int(kcalLow.rounded()), hi = Int(kcalHigh.rounded())
    return lo == hi ? "\(lo) kcal" : "\(lo)–\(hi) kcal"
  }

  /// "165–328 kcal, 10 g fat, 24 g protein per 100 g".
  public var markerText: String {
    "\(kcalText), \(Self.grams(fatG)) fat, \(Self.grams(proteinG)) protein per 100 g"
  }

  /// The marker in two short lines for the AR label, which would be too wide as one:
  /// "165–328 kcal per 100 g" and "10 g fat, 24 g protein".
  public var markerLines: [String] {
    ["\(kcalText) per 100 g", "\(Self.grams(fatG)) fat, \(Self.grams(proteinG)) protein"]
  }

  /// Whole grams, or one decimal under 1 g ("0.3 g").
  static func grams(_ g: Double) -> String {
    g < 0.95 ? String(format: "%.1f g", max(0, g)) : "\(Int(g.rounded())) g"
  }

  public var json: [String: Any] {
    var out: [String: Any] = ["kcalLow": kcalLow, "kcalHigh": kcalHigh, "fatG": fatG, "proteinG": proteinG,
                              "carbsG": carbsG, "text": markerText]
    if proxy { out["proxy"] = true }
    if assumedRange { out["assumedRange"] = true }
    return out
  }
}

/// Classifier item labels and Nutrition5k ingredient names -> per-100 g values.
public struct NutritionTable: Sendable {
  public let items: [String: Per100g]
  public let ingredients: [String: Per100g]

  public init(items: [String: Per100g], ingredients: [String: Per100g] = [:]) {
    self.items = items; self.ingredients = ingredients
  }

  /// The JSON written by ml/foodclass/nutrition_table.py.
  public init(json: Data) throws {
    guard let root = try JSONSerialization.jsonObject(with: json) as? [String: Any] else {
      throw CocoaError(.coderReadCorrupt)
    }
    func parse(_ key: String) -> [String: Per100g] {
      let rows = root[key] as? [String: [String: Any]] ?? [:]
      return rows.compactMapValues { r in
        guard let lo = r["kcalLow"] as? Double, let hi = r["kcalHigh"] as? Double else { return nil }
        return Per100g(kcalLow: lo, kcalHigh: hi, fatG: r["fatG"] as? Double ?? 0, proteinG: r["proteinG"] as? Double ?? 0,
                       carbsG: r["carbsG"] as? Double ?? 0, proxy: r["proxy"] as? Bool ?? false,
                       assumedRange: r["assumedRange"] as? Bool ?? false)
      }
    }
    self.init(items: parse("items"), ingredients: parse("ingredients"))
  }

  /// Exact classifier label, then exact ingredient name, then the same with a plural "s" added or
  /// removed, then the entry sharing the most words with the name (at least half of the longer
  /// name's words), so a typed "grilled salmon" finds salmon. Nil when nothing is close.
  public func lookup(_ label: String) -> Per100g? {
    let name = label.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    guard !name.isEmpty else { return nil }
    for candidate in [name, name + "s", name.hasSuffix("s") ? String(name.dropLast()) : name, name + "es"] {
      if let hit = items[candidate] ?? ingredients[candidate] { return hit }
    }
    func words(_ s: String) -> Set<String> {
      Set(s.split(whereSeparator: { !$0.isLetter }).map { w in
        let w = String(w)
        return w.count > 3 && w.hasSuffix("s") ? String(w.dropLast()) : w
      })
    }
    let mine = words(name)
    var best: (score: Double, key: String, value: Per100g)?
    for (key, value) in items.map({ ($0.key, $0.value) }) + ingredients.map({ ($0.key, $0.value) }) {
      let theirs = words(key)
      let shared = mine.intersection(theirs).count
      guard shared > 0 else { continue }
      let score = Double(shared) / Double(max(mine.count, theirs.count))
      // Ties go to the shorter, more general name, then alphabetically, so results are stable.
      if score >= 0.5, best == nil || score > best!.score
          || (score == best!.score && (key.count, key) < (best!.key.count, best!.key)) {
        best = (score, key, value)
      }
    }
    return best?.value
  }
}
