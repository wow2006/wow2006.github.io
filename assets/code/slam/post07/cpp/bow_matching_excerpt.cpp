// Excerpt from src/features/bow_matching.cpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region walk
// searchByBoW: both direct indexes are ordered maps (node -> descriptor indices), so we walk them together and compare
// only the descriptors that sit under the same node.
auto nodeA = sideA.features.begin();
auto nodeB = sideB.features.begin();
while (nodeA != sideA.features.end() && nodeB != sideB.features.end()) {
  if (nodeA->first < nodeB->first) {
    nodeA = sideA.features.lower_bound(nodeB->first);
    continue;
  }
  if (nodeB->first < nodeA->first) {
    nodeB = sideB.features.lower_bound(nodeA->first);
    continue;
  }
  matchNode(sideA, sideB, nodeA->second, nodeB->second, params, matches);
  ++nodeA;
  ++nodeB;
}
// #endregion walk

// #region node
// matchNode: best and second best Hamming distance of A's descriptor among the B descriptors of the same node.
    if (bestIndex == kNone || best > params.maxDescriptorDistance) {   // TH_LOW = 50
      continue;
    }
    if (static_cast<float>(best) >= params.nnRatio * static_cast<float>(second)) {   // ratio test
      continue;
    }
    matches.push_back({.first = indexA, .second = bestIndex, .distance = best});
// #endregion node
