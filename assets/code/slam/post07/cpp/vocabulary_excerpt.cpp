// Excerpts from src/bow/vocabulary.cpp of our C++ repo (orb_slam2_learning), shortened (NOLINT comments removed, and the
// array that records the ancestor node for the direct index left out of `lookup`). Not a complete file: it does not compile on its own.

// #region lookup
// One descriptor goes down the tree: at every inner node, to the child with the smallest Hamming distance
// (ties: the first child in file order). A leaf (a node with a word id) ends the walk.
NodeId node = 0;
while (nodeWordIds[node] == kNotAWord) {
  NodeId best = childIds[childStarts[node]];
  int bestDistance = std::numeric_limits<int>::max();
  for (NodeId i = childStarts[node]; i < childStarts[node + 1]; ++i) {
    const NodeId child = childIds[i];
    const int distance =
        descriptorDistance(descriptor, nodeDescriptors.data() + (static_cast<std::size_t>(child) * kDescriptorBytes));
    if (distance < bestDistance) {
      bestDistance = distance;
      best = child;
    }
  }
  node = best;
}
// #endregion lookup

// #region transform
Vocabulary::Transformed Vocabulary::transform(std::span<const std::uint8_t> descriptors, int levelsUp) const {
  Transformed result;
  const std::size_t count = descriptors.size() / kDescriptorBytes;
  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const WordHit hit = lookup(descriptors.data() + (i * kDescriptorBytes), levelsUp);
    if (hit.weight <= 0.0) {
      continue;  // a word without weight (e.g. TF-IDF of a word in every image) is left out, as DBoW2
    }
    result.bow[hit.word] += hit.weight;                          // tf x idf: one idf per occurrence
    sum += hit.weight;
    result.features[hit.ancestor].push_back(static_cast<std::uint32_t>(i));   // the direct index
  }
  if (sum > 0.0) {
    for (auto& entry : result.bow) {
      entry.second /= sum;                                       // L1 norm 1
    }
  }
  return result;
}
// #endregion transform

// #region score
double Vocabulary::score(const BowVector& lhs, const BowVector& rhs) {
  // For L1-normalized vectors: 1 - 0.5 * sum |lhs - rhs| = 0.5 * sum over the common words of
  // (|lhs| + |rhs| - |lhs - rhs|), because the words that are in only one vector contribute |lhs| (or |rhs|) to both.
  double score = 0.0;
  auto itLhs = lhs.begin();
  auto itRhs = rhs.begin();
  while (itLhs != lhs.end() && itRhs != rhs.end()) {
    if (itLhs->first == itRhs->first) {
      score += std::abs(itLhs->second) + std::abs(itRhs->second) - std::abs(itLhs->second - itRhs->second);
      ++itLhs;
      ++itRhs;
    } else if (itLhs->first < itRhs->first) {
      ++itLhs;
    } else {
      ++itRhs;
    }
  }
  return kHalf * score;
}
// #endregion score
