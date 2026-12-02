import XCTest
@testable import MealScan

final class ItemFusionTests: XCTestCase {
  /// Same inputs as ml/foodclass/fusion.py gives [0.30468, 0.29235, 0.26115, 0.14182].
  func testMatchesPython() {
    let fusion = ItemFusion(dishLabels: ["x", "y", "z", "w"], itemLabels: ["a", "b", "c", "d"],
                            dishItems: ["x": ["a", "c"], "y": ["b"], "z": ["d"], "w": ["a"]], alpha: 1, beta: 0.3)
    let prior = fusion.prior(dish: [0.5, 0.3, 0.15, 0.05], itemCount: 4)
    XCTAssertEqual(prior, [0.5, 0.3, 0.5, 0.15], accuracy: 1e-9)
    let fused = fusion.fuse(item: [0.1, 0.4, 0.3, 0.2], seg: [0.7, 0.1, 0.1, 0.1], prior: prior)
    XCTAssertEqual(fused, [0.3046790, 0.2923467, 0.2611534, 0.1418208], accuracy: 1e-6)
  }

  func testOffWithoutInputs() {
    let fusion = ItemFusion(dishLabels: ["x"], itemLabels: ["a", "b"], dishItems: ["x": ["a"]], alpha: 1, beta: 0.3)
    XCTAssertEqual(fusion.fuse(item: [0.25, 0.75], seg: nil, prior: nil), [0.25, 0.75], accuracy: 1e-12)
  }
}

private func XCTAssertEqual(_ a: [Double], _ b: [Double], accuracy: Double, file: StaticString = #filePath, line: UInt = #line) {
  XCTAssertEqual(a.count, b.count, file: file, line: line)
  for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line) }
}
