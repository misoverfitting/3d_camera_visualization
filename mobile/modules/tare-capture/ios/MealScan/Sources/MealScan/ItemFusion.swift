import Foundation

/// Names an item from more than its crop (ml/foodclass/fusion.py, same arithmetic):
///
///     fused ∝ ((1 - beta) * p_item + beta * p_seg) * (1 + alpha * prior)
///     prior[item] = Σ over the top 3 dishes d of p_dish[d] * [item usually on d]
///
/// - p_item: the classifier's item head on the region crop;
/// - p_seg: the segmenter's class probabilities averaged over the region, mapped to items;
/// - prior: from the dish head on the whole plate and dish_items.json (hand-written).
///
/// Field scans of 2026-12-01: the dish head said "beef tartare" at 89% while the items came
/// out "mango, potato, steak", and the segmenter said "bread" where the classifier said
/// "chicken" for a sandwich.
public struct ItemFusion: Sendable {
  public var alpha: Double
  public var beta: Double
  public var topDishes = 3
  /// dishIndex -> item indices usually on it.
  let table: [[Int]]

  public init(dishLabels: [String], itemLabels: [String], dishItems: [String: [String]], alpha: Double, beta: Double) {
    let index = Dictionary(itemLabels.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
    table = dishLabels.map { (dishItems[$0] ?? []).compactMap { index[$0] } }
    self.alpha = alpha; self.beta = beta
  }

  /// `dish`: the dish head's probabilities in label order.
  public func prior(dish: [Double], itemCount: Int) -> [Double] {
    var out = [Double](repeating: 0, count: itemCount)
    let cut = dish.sorted(by: >).prefix(topDishes).last ?? 0
    for (d, p) in dish.enumerated() where p >= cut && p > 0 && d < table.count {
      for i in table[d] where i < itemCount { out[i] += p }
    }
    return out
  }

  /// Fused, normalized item probabilities.
  public func fuse(item: [Double], seg: [Double]?, prior: [Double]?) -> [Double] {
    var p = item
    if let seg, beta > 0, seg.count == item.count {
      for i in p.indices { p[i] = (1 - beta) * item[i] + beta * seg[i] }
    }
    if let prior, alpha > 0, prior.count == item.count {
      for i in p.indices { p[i] *= 1 + alpha * prior[i] }
    }
    let total = p.reduce(0, +)
    return total > 0 ? p.map { $0 / total } : item
  }
}
