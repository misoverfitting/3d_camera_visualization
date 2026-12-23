import XCTest
@testable import MealScan

final class MealIntakeTests: XCTestCase {
  /// Feeds `grams` at 10 Hz for `seconds`.
  func feed(_ w: inout MealWeighing, _ grams: Double, seconds: Double, from t: inout Double, pressed: Bool = false, watching: Bool = false) {
    let end = t + seconds
    while t < end { w.add(WeightSample(timeS: t, grams: grams + 0.3 * sin(t * 7)), pressed: pressed, watching: watching); t += 0.1 }
  }

  func testWholeMealWithoutKnowingThePlate() {
    var w = MealWeighing(), t = 0.0
    feed(&w, 900, seconds: 3, from: &t, watching: true)          // plate 500 + food 400, scanning
    XCTAssertLessThan(w.watchedSpreadG, 1)
    w.beginMeal()
    feed(&w, 1100, seconds: 2, from: &t, pressed: true)            // probe pushing: ignored
    XCTAssertNil(w.startG)
    feed(&w, 898, seconds: 2, from: &t)                            // probe carried 2 g away
    XCTAssertEqual(w.startG ?? 0, 898, accuracy: 0.5)
    XCTAssertEqual(w.phase, .eating)
    for bite in 1...10 { feed(&w, 898 - Double(bite) * 30, seconds: 2, from: &t) }
    feed(&w, 650, seconds: 2, from: &t)                            // seconds added: +52 g
    XCTAssertEqual(w.addedG, 52, accuracy: 1)
    feed(&w, 600, seconds: 2, from: &t)
    w.finish()
    XCTAssertEqual(w.eatenG ?? 0, 898 + 52 - 600, accuracy: 1)
  }

  func testLiftingThePlateEndsTheMeal() {
    var w = MealWeighing(), t = 0.0
    w.beginMeal()
    feed(&w, 800, seconds: 2, from: &t)
    feed(&w, 640, seconds: 2, from: &t)
    feed(&w, 400, seconds: 0.3, from: &t)                          // being lifted: never steady
    feed(&w, 0, seconds: 2, from: &t)
    XCTAssertEqual(w.phase, .ended)
    XCTAssertEqual(w.endG ?? 0, 640, accuracy: 0.5)
    XCTAssertEqual(w.eatenG ?? 0, 160, accuracy: 1)
    XCTAssertTrue(w.events.contains { if case .lifted = $0 { return true }; return false })
  }

  func testSuggestsDoneWhenNothingChanges() {
    var w = MealWeighing(), t = 0.0
    w.beginMeal()
    feed(&w, 800, seconds: 2, from: &t)
    feed(&w, 780, seconds: 2, from: &t)
    XCTAssertFalse(w.suggestDone)
    feed(&w, 780, seconds: 601, from: &t)
    XCTAssertTrue(w.suggestDone)
  }

  func testAllOfOneNoneOfTheOther() {
    let n = Per100g(kcalLow: 100, kcalHigh: 200, fatG: 10, proteinG: 20, carbsG: 5)
    // The camera's starting grams are off (it thinks 300 and 300), but only A disappeared.
    let r = IntakeCalculator.compute([IntakeItem(label: "A", startGramsEstimate: 300, fractionLeft: 0, per100g: n),
                                      IntakeItem(label: "B", startGramsEstimate: 300, fractionLeft: 1, per100g: n)], eatenG: 180)
    XCTAssertEqual(r.items[0].eatenG, 180, accuracy: 1e-9)
    XCTAssertEqual(r.items[1].eatenG, 0, accuracy: 1e-9)
    XCTAssertEqual(r.kcalLow, 180, accuracy: 1e-9)
    XCTAssertEqual(r.kcalHigh, 360, accuracy: 1e-9)
    XCTAssertEqual(r.proteinG, 36, accuracy: 1e-9)
    XCTAssertFalse(r.cleanPlate)
  }

  func testPartialSplitAndUnknownFood() {
    let r = IntakeCalculator.compute([IntakeItem(label: "rice", startGramsEstimate: 200, fractionLeft: 0.5, per100g: nil),
                                      IntakeItem(label: "steak", startGramsEstimate: 200, fractionLeft: 0, per100g: nil)], eatenG: 270)
    XCTAssertEqual(r.items[0].eatenG, 90, accuracy: 1e-9)        // 100 : 200 of the 270 g
    XCTAssertEqual(r.items[1].eatenG, 180, accuracy: 1e-9)
    XCTAssertEqual(r.unknownG, 270, accuracy: 1e-9)
    // Camera sees nothing gone but the scale does: split by what was served.
    let s = IntakeCalculator.compute([IntakeItem(label: "a", startGramsEstimate: 100, fractionLeft: 1, per100g: nil),
                                      IntakeItem(label: "b", startGramsEstimate: 300, fractionLeft: 1, per100g: nil)], eatenG: 40)
    XCTAssertEqual(s.items[0].eatenG, 10, accuracy: 1e-9)
    XCTAssertTrue(IntakeCalculator.compute([IntakeItem(label: "a", startGramsEstimate: 100, fractionLeft: 0, per100g: nil)], eatenG: 90).cleanPlate)
  }

  func testLeftoverMatching() {
    let start = [LeftoverMatcher.Seen(label: "rice", center: SIMD2(0, 0), areaM2: 0.010),
                 LeftoverMatcher.Seen(label: "steak", center: SIMD2(0.08, 0), areaM2: 0.008, volumeM3: 2e-4),
                 LeftoverMatcher.Seen(label: "beans", center: SIMD2(-0.08, 0), areaM2: 0.004)]
    let end = [LeftoverMatcher.Seen(label: "rice", center: SIMD2(0.01, 0), areaM2: 0.004),
               LeftoverMatcher.Seen(label: "chicken", center: SIMD2(0.07, 0.01), areaM2: 0.003, volumeM3: 5e-5)]  // steak, renamed
    let left = LeftoverMatcher.fractionsLeft(start: start, end: end)
    XCTAssertEqual(left[0], 0.4, accuracy: 1e-9)
    XCTAssertEqual(left[1], 0.25, accuracy: 1e-9)                   // volume ratio
    XCTAssertEqual(left[2], 0)                                      // gone
  }
}
