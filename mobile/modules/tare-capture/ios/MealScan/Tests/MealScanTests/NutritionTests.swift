import Foundation
import XCTest
@testable import MealScan

final class NutritionTests: XCTestCase {
  let chicken = Per100g(kcalLow: 148, kcalHigh: 295, fatG: 10.4, proteinG: 23.9, carbsG: 0)

  func testMarkerText() {
    XCTAssertEqual(chicken.markerText, "148–295 kcal, 10 g fat, 24 g protein per 100 g")
    XCTAssertEqual(chicken.markerLines, ["148–295 kcal per 100 g", "10 g fat, 24 g protein"])
    let lettuce = Per100g(kcalLow: 15, kcalHigh: 15.4, fatG: 0.3, proteinG: 1.8, carbsG: 4)
    XCTAssertEqual(lettuce.markerText, "15 kcal, 0.3 g fat, 2 g protein per 100 g")
  }

  func testLookup() {
    let salmon = Per100g(kcalLow: 144, kcalHigh: 176, fatG: 8, proteinG: 22, carbsG: 0, assumedRange: true)
    let table = NutritionTable(items: ["chicken": chicken, "french fries": Per100g(kcalLow: 281, kcalHigh: 343, fatG: 15, proteinG: 3.4, carbsG: 41)],
                               ingredients: ["salmon": salmon, "eggs": Per100g(kcalLow: 128, kcalHigh: 157, fatG: 10, proteinG: 12, carbsG: 1)])
    XCTAssertEqual(table.lookup("chicken"), chicken)
    XCTAssertEqual(table.lookup(" Chicken "), chicken)
    XCTAssertEqual(table.lookup("egg")?.proteinG, 12)                    // plural
    XCTAssertEqual(table.lookup("grilled salmon"), salmon)                // typed correction, shared word
    XCTAssertEqual(table.lookup("fries")?.kcalLow, 281)
    XCTAssertNil(table.lookup("pierogi"))
    XCTAssertNil(table.lookup(""))
  }

  /// The bundled table covers every label the classifier can give an item.
  func testBundledTableCoversClassifierLabels() throws {
    let assets = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
      .appendingPathComponent("../../../Assets").standardizedFileURL
    let table = try NutritionTable(json: Data(contentsOf: assets.appendingPathComponent("nutrition_per100g.json")))
    let labels = try JSONSerialization.jsonObject(with: Data(contentsOf: assets.appendingPathComponent("FoodClassifier.labels.json"))) as! [String: Any]
    let items = labels["items"] as! [String]
    XCTAssertFalse(items.isEmpty)
    for label in items {
      let n = try XCTUnwrap(table.items[label], label)
      XCTAssertLessThanOrEqual(n.kcalLow, n.kcalHigh, label)
      XCTAssertGreaterThanOrEqual(n.fatG, 0, label)
      XCTAssertLessThan(n.kcalHigh, 950, label)                              // nothing denser than oil
      // Energy from the macros should land inside the range give or take fibre and rounding.
      let fromMacros = 9 * n.fatG + 4 * (n.proteinG + n.carbsG)
      XCTAssertLessThan(fromMacros, n.kcalHigh * 1.6 + 20, label)
    }
    XCTAssertNotNil(table.lookup("salmon"))
  }
}
