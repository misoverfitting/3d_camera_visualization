/// Every pipeline tunable (tare_impl.md §13). Each value cites its source: a
/// section of tare_impl.md, an eval run ID, or "initial guess". Replace guesses
/// with eval-backed values and update the citation.
public struct PipelineConfig: Sendable {
  public struct Keyframes: Sendable {
    /// Max angle between keyframe A's view direction and straight down. Source: §6.1.
    public var maxOverheadTiltDeg = 30.0
    /// Min camera travel between keyframes A and B. Source: §6.1.
    public var minBaselineM = 0.10
    /// Min sharpness (variance of Laplacian on 8-bit luma). Source: initial guess; calibrate per device.
    public var minSharpness = 60.0

    public init() {}
  }

  public struct Rim: Sendable {
    /// Rim height search range for the triangulator's initialization. Source: initial guess (deep bowls ~10 cm).
    public var maxRimHeightM = 0.15
    /// Initialization grid step. Source: initial guess.
    public var heightSearchStepM = 0.005
    /// Levenberg-Marquardt iteration cap. Source: initial guess.
    public var maxIterations = 100
    /// Min keypoints with nonzero weight per view. Source: initial guess.
    public var minKeypointsPerView = 6
    /// RMS reprojection residual at which confidence halves. Source: initial guess.
    public var confidenceHalfResidualPx = 1.5
    /// Visible rim fraction below which confidence drops. Source: §11 ("visible arc < 60%").
    public var minVisibleFraction = 0.6
    /// RANSAC inlier distance for single-view circle fitting. Source: initial guess.
    public var ransacInlierM = 0.004
    public var ransacIterations = 200

    public init() {}
  }

  public struct Lidar: Sendable {
    /// ARConfidenceLevel raw value required for depth samples (2 = high). Source: initial guess.
    public var minConfidence: UInt8 = 2
    /// Depth pixels removed inside mask edges, avoiding mixed/flying pixels. Source: initial guess.
    public var maskErosionPx = 1
    /// Height above the table that counts as part of the dish. Source: initial guess; LiDAR noise ~ few mm.
    public var elevatedThresholdM = 0.004
    /// Angular bins for the ground-truth rim boundary. Source: initial guess.
    public var rimBoundaryBins = 72
    /// Width of the annulus inside the rim used for rim height. Source: initial guess.
    public var rimAnnulusM = 0.012
    /// Upper height percentile for "top surface" (robust to spikes). Source: initial guess.
    public var topSurfacePercentile = 0.9
    /// Lower percentile for the visible interior surface in profiles. Source: initial guess.
    public var profilePercentile = 0.1
    /// Radial bins in container profiles. Source: initial guess.
    public var profileBins = 12
    /// Per-sample depth noise used in uncertainties. Source: initial guess; measure on the golden set.
    public var depthNoiseM = 0.003

    public init() {}
  }

  /// Keyframes sampled while the user orbits the dish (demo capture flow).
  public struct Orbit: Sendable {
    /// Max keyframes kept; each costs ~0.7 MB at the fitting resolution. Source: initial guess.
    public var maxKeyframes = 32
    /// Min angle between view directions (seen from the dish) of accepted keyframes. Source: initial guess.
    public var minAngleDeg = 8.0
    /// Min camera elevation above the table, seen from the dish. Source: initial guess.
    public var minElevationDeg = 15.0
    /// Motion-blur guards from consecutive ARKit poses. Source: initial guess.
    public var maxAngularSpeedDegS = 45.0
    public var maxSpeedMS = 0.35
    /// Camera distance to the dish. Source: initial guess (arm's length).
    public var minDistanceM = 0.15
    public var maxDistanceM = 1.0
    /// The dish must project inside this centered fraction of the image. Source: initial guess.
    public var maxCenterOffsetFraction = 0.8
    /// Completion targets. Source: initial guess; validate against physical-device rim fits.
    public var targetCoverage = 0.6
    public var minCellsPerBand = 4
    public var minRimSupport = 0.3
    /// Coverage grid over the hemisphere: azimuth bins x elevation bands (degrees). Source: initial guess.
    public var azimuthBins = 12
    public var elevationBandsDeg: [Double] = [15, 45, 90]

    public init() {}
  }

  /// Automatic rim fitting from image edges across an orbit. Stands in for the learned
  /// RimDetector (§6.4) and, like the triangulator, never reads depth.
  public struct EdgeRim: Sendable {
    /// Minimum in-plane camera travel before estimating rim height. Source: initial
    /// conservative gate against high/radius ambiguity; validate on phone captures.
    public var minBaselineM = 0.08
    /// Center search half-width around the seed (a tap on the dish). Source: initial guess.
    public var centerSearchM = 0.06
    /// Rim radius range: saucer to large platter. Source: initial guess.
    public var minRadiusM = 0.05
    public var maxRadiusM = 0.18
    /// Rim height search range and step. Source: initial guess (deep bowls ~8 cm).
    public var maxHeightM = 0.08
    public var heightStepM = 0.004
    /// Vote histogram bin in the rim plane. Source: initial guess (~1 px at 480 px over 40 cm).
    public var binM = 0.002
    /// Coarse search steps. Source: initial guess.
    public var coarseCenterStepM = 0.006
    public var coarseRadiusStepM = 0.004
    /// Gaussian blur before gradients, in fitting-image pixels. Source: initial guess.
    public var blurSigmaPx = 1.2
    /// Fraction of a view's pixels kept as edge votes (strongest gradients). Source: initial guess.
    public var edgeFraction = 0.06
    /// The rim is the outermost ring scoring at least this fraction of the best ring. Source: initial guess.
    public var outermostScoreFraction = 0.55
    /// Ring samples per view when scoring. Source: initial guess.
    public var ringSamples = 96
    /// Refinement is limited to this window around the coarse estimate. Source: initial guess.
    public var refineWindowM = 0.01
    /// Min views for a fit. Source: initial guess.
    public var minViews = 4
    /// Also fit non-round outlines (square, rectangular and oval dishes) as superellipses.
    /// Source: a square plate with upturned sides failed the circle fit (field, 2026-12-18).
    public var fitNonRound = true
    /// The non-round outline replaces the circle only when its edge support is higher by
    /// this much, so round plates keep the circle. Source: initial guess.
    public var nonRoundSupportMargin = 0.04
    /// Free the fitted circle or superellipse into any shape (EdgeRimFreeform.swift): radii
    /// and rim heights at `freeformNodes` angles, refined in passes of narrowing range.
    /// Source: pub baskets, boards and straight-sided square plates (2026-12-23).
    public var fitFreeform = true
    public var freeformNodes = 72
    public struct FreeformPass: Sendable {
      public var rangeM: Double, stepM: Double, heightRangeM: Double, heightStepM: Double
      /// Score added per millimetre outward, so of two edges the outer one (the rim, not the
      /// plate's well) wins; and the smoothing cost for this pass if not the usual one.
      public var outwardBiasPerMm: Double, radiusSmoothing: Double?
      public init(rangeM: Double, stepM: Double, heightRangeM: Double, heightStepM: Double,
                  outwardBiasPerMm: Double = 0, radiusSmoothing: Double? = nil) {
        self.rangeM = rangeM; self.stepM = stepM; self.heightRangeM = heightRangeM; self.heightStepM = heightStepM
        self.outwardBiasPerMm = outwardBiasPerMm; self.radiusSmoothing = radiusSmoothing
      }
    }
    /// The widest pass reaches 4 cm: a plate's well is about a fifth of the way in from the rim.
    public var freeformPasses = [
      FreeformPass(rangeM: 0.04, stepM: 0.002, heightRangeM: 0.006, heightStepM: 0.003, outwardBiasPerMm: 0.003, radiusSmoothing: 0.004),
      FreeformPass(rangeM: 0.012, stepM: 0.0015, heightRangeM: 0.006, heightStepM: 0.003),
      FreeformPass(rangeM: 0.004, stepM: 0.0005, heightRangeM: 0.004, heightStepM: 0.002),
      FreeformPass(rangeM: 0.0015, stepM: 0.00025, heightRangeM: 0.002, heightStepM: 0.001),
    ]
    /// The widest pass repeats (up to this many times) while some node still moves by half
    /// its range or more. Source: a rounded triangle started 7 cm off from its superellipse.
    public var freeformWidestPassRepeats = 4
    /// How far the free-form outline may move from the fitted one, and its rim height.
    /// Source: initial guess; wider let it wander onto cups and the table edge (field scan).
    public var freeformMaxDeviationM = 0.08
    public var freeformMaxHeightChangeM = 0.01
    /// No part of a free-form rim lies lower than this above the table, so it cannot settle on
    /// table-level edges. Source: plate and board rims are 1 cm or more; margin for thin trays.
    public var freeformMinRimHeightM = 0.006
    /// Dishes are convex or nearly so: a free-form outline whose area is less than this
    /// fraction of its convex hull's has followed clutter, and the fitted outline is kept.
    /// Source: on the field scan of 2026-12-18 the outline wandered round cups (solidity
    /// 0.91); a rounded triangle with slightly hollow sides is 0.97.
    public var freeformMinSolidity = 0.95
    /// Cost per millimetre that neighboring nodes move differently, against an edge score of
    /// 0 to 1 per node. Source: initial guess.
    public var freeformRadiusSmoothing = 0.01
    public var freeformHeightSmoothing = 0.02
    /// The free-form outline replaces the fitted one only when its edge support is higher by
    /// this much and its outline moved by at least this much somewhere. Round and oval dishes
    /// stay with the circle or superellipse: on real round dishes (Ilya's seven, Morgan's bowl
    /// of 2026-12-28) the free-form outline moved 1-7 mm, mostly noise such as a 6 mm dent with
    /// a 9 mm bump in the rim height, and it hid the LiDAR check, which needs a round rim.
    /// Dishes that need it move far more (simulated rounded triangle 68 mm, egg 26 mm).
    public var freeformSupportMargin = 0.02
    public var freeformMinChangeM = 0.012
    /// Coarse outline search: center step, half-length step, rotation step, the length:width
    /// ratios tried (1 = square), and the corner exponent tried. Refinement frees all of them.
    /// Source: initial guess, sized to keep the search near the circle vote's cost.
    public var outlineCenterStepM = 0.01
    public var outlineSizeStepM = 0.006
    public var outlineRotationStepRad = 10 * Double.pi / 180
    public var outlineAspects = [1.0, 0.8, 0.6]
    public var outlineCoarseExponent = 6.0
    /// Vote peaks (over size) refined against the images, and the weakest peak score kept,
    /// as a fraction of the best. Source: initial guess.
    public var outlineCandidates = 3
    public var outlineCandidateScoreFraction = 0.4
    /// The rim is the largest refined outline whose edge support is at least this fraction
    /// of the best one's. Source: initial guess.
    public var outlineOutermostSupportFraction = 0.85
    /// Side scan: how far each half-size may move from the vote, and the largest rise of
    /// raised sides above the ends. Source: initial guess (curved-up sides of a few cm).
    public var outlineSideScanM = 0.03
    public var outlineMaxRiseM = 0.04
    /// In a side scan, the outermost size whose support is at least this fraction of the
    /// scan's best wins. Tighter than between candidates: a looser one lets a side drift
    /// outward with a compensating rise. Source: synthetic plates, 2026-12-18.
    public var outlineSideScanSupportFraction = 0.93
    /// Outline samples per template in the coarse vote. Source: initial guess.
    public var outlineSamples = 40
    /// Distance inside and outside the outline sampled for its ridge score. Source: initial guess.
    public var outlineRidgeOffsetM = 0.008
    /// Extra [1 2 1] blur passes on the coarse outline histogram, so a coarse grid still
    /// lands on the thin rim line. Source: initial guess.
    public var outlineSmoothingPasses = 2

    public init() {}
  }

  /// Spectrometer probe spots on a ring inside the rim (demo).
  public struct Probe: Sendable {
    /// Inset from the rim: about one inch. Source: product request (2026-10-28).
    public var insetM = 0.0254
    public var count = 8
    /// Surface height used when no 3D points exist near a spot (typical plate floor). Source: initial guess.
    public var fallbackSurfaceHeightM = 0.008
    /// Horizontal radius for collecting surface points around a spot. Source: initial guess.
    public var surfaceSearchRadiusM = 0.012
    /// Height percentile of those points taken as the surface: low, so food edges and
    /// depth spikes above the plate do not lift the spot. Source: initial guess.
    public var surfacePercentile = 0.3

    public init() {}
  }

  /// Where the table really is, from the orbit photos (TableHeightCheck.swift).
  public struct TableCheck: Sendable {
    /// Heights tried either side of the tracked table plane, and the step. Source: on Ilya's
    /// non-LiDAR scans (2026-12-22) the tracked plane was 5-19 mm off.
    public var rangeM = 0.04
    public var stepM = 0.002
    /// Table points sampled in a ring around the dish, from `innerGapM` to `outerGapM`
    /// beyond the rim. Source: initial guess; clear of the dish's foot and shadow.
    public var points = 4000
    public var innerGapM = 0.03
    public var outerGapM = 0.16
    /// A point counts only where at least this many photos see it at every height tried.
    public var minViews = 5
    public var minPoints = 300
    /// The best height must score at most this fraction of the median score over the range,
    /// and not lie at either end of it; otherwise the table has too little texture to tell.
    /// Source: Ilya's scans, whose clearest-to-faintest minima are 0.72 to 0.94.
    public var maxMinimumFraction = 0.97
    /// The ring is scored in this many sectors with an equal vote each; at least
    /// `minAgreeingSectors` must have their own best height within `sectorAgreementM` of the
    /// answer. Source: Ilya's scans have 4-6 of 8 within 6 mm; Morgan's cluttered empty bowl 3.
    public var sectors = 8
    public var minSectorPoints = 40
    public var minAgreeingSectors = 3
    public var sectorAgreementM = 0.008
    public init() {}
  }

  public var keyframes = Keyframes()
  public var rim = Rim()
  public var lidar = Lidar()
  public var orbit = Orbit()
  public var edgeRim = EdgeRim()
  public var probe = Probe()
  public var tableCheck = TableCheck()

  public init() {}
}
