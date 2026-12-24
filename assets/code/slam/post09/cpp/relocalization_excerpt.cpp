// Excerpts from src/map/keyframe_database.cpp, src/tracking/tracker.cpp and tracker.hpp of our C++ repo (orb_slam2_learning),
// shortened. Not a complete file: it does not compile on its own.

// #region candidates
// KeyFrameDatabase::detect (the part shared by relocalization and loop closing): the keyframes that share MORE than
// commonWordsRatio (0.8) of the largest number of shared words are scored, each with its covisible neighbours
// forms a group, and the groups close to the best one give one keyframe each.
const int minCommon = static_cast<int>(params.commonWordsRatio * static_cast<double>(maxCommon));
for (const auto& [id, count] : commonWords) {
  if (count <= minCommon) {
    continue;
  }
  const double score = Vocabulary::score(bow, map.keyFrame(id)->bow);
  if (score >= minScore) {
    scores.emplace(id, score);
  }
}
// ... groups: accumulated score of a keyframe and its `groupSize` (10) best covisible neighbours that were scored ...
const double minAccumulated = params.retainRatio * bestAccumulated;  // retainRatio = 0.75
for (const Group& group : groups) {
  if (group.accumulated > minAccumulated && std::ranges::find(out, group.best) == out.end()) {
    out.push_back(group.best);
  }
}
// #endregion candidates

// #region pnp
// relocalizeAgainst, step 2: the pose from the 3D-2D matches. OpenCV's RANSAC with its AP3P solver (three points and a
// fourth to pick the solution), not the original's EPnP with its own loop.
if (!cv::solvePnPRansac(objectPoints, imagePoints, intrinsics, cv::noArray(), rvec, tvec, false,
                        reloc.ransacIterations,          // 300
                        reloc.ransacReprojectionError,   // 4.0 px
                        reloc.ransacConfidence,          // 0.99
                        pnpInliers, cv::SOLVEPNP_AP3P) ||
    pnpInliers.size() < static_cast<std::size_t>(reloc.minPnpInliers)) {   // 10
  return false;
}
// #endregion pnp

// #region thresholds
// relocalizeAgainst, steps 3 and 4: refine with the inliers, then the 10 / 30 / 50 logic of the original.
tcw = refineMatches(frame, candidate, tcw, good, params);          // pose optimization, keeps the inliers
if (good.size() < static_cast<std::size_t>(reloc.minPnpInliers)) {  // under 10: next candidate
  return false;
}
if (good.size() < static_cast<std::size_t>(reloc.minInliers)) {     // under 50: search the keyframe's other points
  addGuidedMatches(frame, candidate, tcw, reloc.guidedRadius, reloc.guidedDescriptorDistance, params, good);   // 10 px, 100 bits
  if (good.size() >= static_cast<std::size_t>(reloc.minInliers)) {
    tcw = refineMatches(frame, candidate, tcw, good, params);
    if (good.size() > static_cast<std::size_t>(reloc.narrowSearchMinInliers) &&   // 30
        good.size() < static_cast<std::size_t>(reloc.minInliers)) {
      addGuidedMatches(frame, candidate, tcw, reloc.narrowRadius, reloc.narrowDescriptorDistance, params, good);  // 3 px, 64 bits
      tcw = refineMatches(frame, candidate, tcw, good, params);
    }
  }
}
if (good.size() < static_cast<std::size_t>(reloc.minInliers)) {     // the frame is relocalized at 50 inliers
  return false;
}
// #endregion thresholds

// #region lost
// Tracker::trackExisting: relocalization is the last resort of a frame whose motion model search and last-pose search failed.
if (!attempt.success && canRelocalize()) {
  relocalization = relocalizeFrame(frame);
  if (relocalization.attempt.success) {
    attempt = std::move(relocalization.attempt);
    referenceKeyFrame = relocalization.keyFrame;
  }
}
// ... then trackLocalMap on the pose found, as for any other frame ...

// Tracker::handleLost: with a vocabulary the map is kept while the tracker is lost, unless it is tiny
// (the original's rule: lost with 5 keyframes or fewer resets the system).
const bool keepMap = canRelocalize() && sharedMap.read([](const Map& map) {
  return map.keyFrames().size() > detail::kKeepMapKeyFrames;      // 5
});
// #endregion lost
