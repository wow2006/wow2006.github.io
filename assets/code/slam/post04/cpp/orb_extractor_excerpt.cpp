// Excerpts from src/features/orb_extractor.cpp of our C++ repo (orb_slam2_learning), shortened with "// ...".
// Not a complete file: it does not compile on its own.

// #region budgets
std::vector<int> splitFeaturesOverLevels(int nFeatures, double scaleFactor, int nLevels) {
  const double ratio = 1.0 / scaleFactor;
  // Sum of a geometric series: first * (1 - ratio^n) / (1 - ratio) = nFeatures.
  double share = static_cast<double>(nFeatures) * (1.0 - ratio) / (1.0 - std::pow(ratio, nLevels));
  // ... level k gets lround(share), then share *= ratio; the last level takes what is left.
}
// #endregion budgets

// OrbExtractor::extract(), inside the loop over the pyramid levels.

// #region detect
const std::vector<cv::KeyPoint> corners = detectFastPerCell(image, fastParams);
levelKeypoints = distributeQuadtree(corners, region, levelBudgets[level]);
// #endregion detect

// #region describe
// Orientation uses the sharp image; the descriptor uses the blurred one.
assignOrientations(image, levelKeypoints);
levelDescriptors.push_back(computeDescriptors(blurForDescriptors(image), levelKeypoints));
// #endregion describe

// #region to_level0
// Convert to level-0 coordinates and tag with the level.
kp.octave = level;
kp.size = kPatchSize * scale;   // 31 px at level 0
kp.pt *= scale;
// #endregion to_level0
