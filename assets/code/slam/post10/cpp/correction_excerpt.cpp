// Excerpts of our loop correction (src/loop/loop_closing.cpp, src/optim/essential_graph.cpp, src/optim/global_ba.cpp),
// unchanged except for the region markers.
// #region plan
Correction planCorrection(const Map& map, KeyFrameId currentId, const Sophus::SE3d& scw) {
  Correction plan;
  const KeyFrame* currentFrame = map.keyFrame(currentId);
  if (currentFrame == nullptr) {
    return plan;
  }
  const Sophus::SE3d twcCurrent = currentFrame->tcw.inverse();
  std::vector<const KeyFrame*> frames;
  for (const KeyFrameId id : neighborhood(map, currentId)) {
    const KeyFrame* keyFrame = map.keyFrame(id);
    if (keyFrame == nullptr) {
      continue;
    }
    plan.connected.push_back(id);
    frames.push_back(keyFrame);
    plan.before.push_back(keyFrame->tcw);
    // The neighbor keeps its pose relative to the current keyframe: Tic = Tiw * Twc.
    plan.after.push_back(id == currentId ? scw : (keyFrame->tcw * twcCurrent) * scw);
    std::vector<KeyFrameId> previous;
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      previous.push_back(edge.keyFrame);
    }
    plan.previousNeighbors.push_back(std::move(previous));
  }
  map.keyFrames().forEach(
      [&plan](KeyFrameId id, const KeyFrame& keyFrame) { plan.nonCorrected.emplace(id, keyFrame.tcw); });
  std::set<MapPointId> moved;
  for (std::size_t k = 0; k < plan.connected.size(); ++k) {
    const Sophus::SE3d twcCorrected = plan.after[k].inverse();
    for (const MapPointId pointId : frames[k]->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || !moved.insert(pointId).second) {
        continue;
      }
      // Into the camera with the old pose, back to the world with the corrected pose.
      plan.pointMoves.push_back(
          {.point = pointId, .position = twcCorrected * (plan.before[k] * point->positionW), .by = plan.connected[k]});
    }
  }
  return plan;
}
// #endregion plan

// #region global_ba
LocalBaResult globalBundleAdjustment(const LocalBaProblem& problem, const PinholeStereo& cam,
                                     const GlobalBaParams& params, std::stop_token stopToken) {
  LocalBaProblem all = problem;
  for (std::size_t i = 0; i < all.keyFrames.size(); ++i) {
    all.keyFrames.at(i).fixed = (i == 0);
  }
  LocalBaParams localParams;
  localParams.iterationsRobust = params.iterations;
  localParams.iterationsFinal = params.refineInliers ? params.iterations : 0;
  localParams.chi2Stereo = params.chi2Stereo;
  localParams.chi2Mono = params.chi2Mono;
  localParams.huberDeltaStereo = std::sqrt(params.chi2Stereo);
  localParams.huberDeltaMono = std::sqrt(params.chi2Mono);
  localParams.numThreads = params.numThreads;
  localParams.sparseSchur = true;
  localParams.robustFirstRound = params.robust;
  return localBundleAdjustment(all, cam, localParams, std::move(stopToken));
}
// #endregion global_ba
