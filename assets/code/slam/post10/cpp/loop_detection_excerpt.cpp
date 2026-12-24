// Excerpts of our loop closing (src/loop/loop_closing.hpp), unchanged except for the region markers.
// #region thresholds
inline constexpr int kMinKeyFramesBetweenLoops = 10;
inline constexpr float kLoopNnRatio = 0.75F;
inline constexpr int kLoopMinBowMatches = 20;
inline constexpr int kLoopRansacChunk = 5;
inline constexpr float kLoopSim3Radius = 7.5F;
inline constexpr int kLoopMaxDescriptorDistance = 100;  // the original's TH_HIGH for SearchBySim3
inline constexpr int kLoopMinRefinedInliers = 20;
inline constexpr float kLoopProjectionRadius = 10.0F;
inline constexpr int kLoopMinTotalMatches = 40;
inline constexpr float kLoopFusionRadius = 4.0F;
// #endregion thresholds
