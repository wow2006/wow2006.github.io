// Excerpt from src/mapping/culling.cpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region points
// selectCullableMapPoints: the recent points that fail a rule. `age` = keyframes created after the point.
  for (const PointCullingCandidate& candidate : candidates) {
    const bool lowRatio =
        candidate.visible > 0 && static_cast<double>(candidate.found) < params.minFoundRatio * candidate.visible;   // 0.25
    const bool fewObservations = candidate.age >= params.minAgeForObservationCheck &&                               // 2
                                 candidate.weightedObservations <= params.maxWeightedObservations;                  // 3
    if (lowRatio || fewObservations) {
      out.push_back(candidate.point);
    }
  }
// #endregion points

// #region keyframes
// observedByOthers: do at least 3 other keyframes see this point at the same or a finer level (octave <= level + 1)?
  int count = 0;
  for (const MapObservation& obs : point.observations) {
    if (obs.keyFrame == self) {
      continue;
    }
    const KeyFrame* other = map.keyFrame(obs.keyFrame);
    // ...
    if (other->keypoints.at(obs.keypoint).octave <= octave + params.scaleLevelSlack &&   // slack = 1, as in the code
        ++count >= params.minOtherObservers) {                                             // 3
      return true;
    }
  }

// isKeyFrameRedundant: more than 90 % of the checked points (stereo: the close ones) are seen by the others.
  for (std::size_t i = 0; i < target->points.size(); ++i) {
    if (!isCheckedPoint(*target, i)) {
      continue;
    }
    // ...
    ++checked;
    if (observedByOthers(map, *point, keyFrame, target->keypoints.at(i).octave, params)) {
      ++redundant;
    }
  }
  return static_cast<double>(redundant) > params.redundantRatio * checked;   // 0.9
// #endregion keyframes
