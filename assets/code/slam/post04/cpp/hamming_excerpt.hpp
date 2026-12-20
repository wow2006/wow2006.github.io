// Excerpt from src/features/hamming.hpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region hamming
for (int i = 0; i < kDescriptorBytes; i += sizeof(std::uint64_t)) {
  // memcpy into two uint64_t words, then:
  distance += std::popcount(wordA ^ wordB);
}
// #endregion hamming
