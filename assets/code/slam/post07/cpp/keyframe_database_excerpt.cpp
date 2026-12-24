// Excerpts from src/map/keyframe_database.cpp and .hpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region types
using BowVector = std::map<WordId, double>;                      // core/bow_types.hpp: word -> TF-IDF weight, sums to 1
using FeatureVector = std::map<NodeId, std::vector<std::uint32_t>>;  // the direct index: node -> descriptor indices

std::unordered_map<WordId, std::vector<KeyFrameId>> index;       // the inverted file: word -> keyframes that contain it
// #endregion types

// #region add
void KeyFrameDatabase::add(KeyFrameId keyFrame, const BowVector& bow) {
  erase(keyFrame);
  std::vector<WordId>& words = wordsOf[keyFrame];
  words.reserve(bow.size());
  for (const auto& entry : bow) {
    index[entry.first].push_back(keyFrame);
    words.push_back(entry.first);
  }
}
// #endregion add

// #region detect
// From KeyFrameDatabase::detect: steps 1 and 2 (the groups of steps 3 and 4 come in posts 09 and 10).
// 1. Shared words per keyframe.
std::map<KeyFrameId, int> commonWords;
for (const auto& entry : bow) {
  for (const KeyFrameId id : keyFramesWithWord(entry.first)) {
    if (!excluded.contains(id) && map.keyFrame(id) != nullptr) {
      ++commonWords[id];
    }
  }
}
int maxCommon = 0;
for (const auto& entry : commonWords) {
  maxCommon = std::max(maxCommon, entry.second);
}
const int minCommon = static_cast<int>(params.commonWordsRatio * static_cast<double>(maxCommon));

// 2. Score the keyframes that share enough words.
std::map<KeyFrameId, double> scores;
for (const auto& [id, count] : commonWords) {
  if (count <= minCommon) {
    continue;
  }
  const double score = Vocabulary::score(bow, map.keyFrame(id)->bow);
  if (score >= minScore) {
    scores.emplace(id, score);
  }
}
// #endregion detect
