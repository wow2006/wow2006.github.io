// Excerpt from src/mapping/local_mapping.cpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region stages
// processKeyFrame: what LocalMapping::Run does for one keyframe. Every stage has its own switch (LocalMappingParams), and
// every stage reads the map under a shared lock, computes with no lock held, then applies under an exclusive lock.
  // 1. Process the new keyframe.
  if (params.processNewKeyFrame) {
    stats.pointsRefreshed = map.write([&](Map& live) {
      const int refreshed = processNewKeyFrame(live, keyFrame);
      checkInvariants(live);
      return refreshed;
    });
  }

  // 2. Recent map point culling.
  if (params.cullPoints) {
    const std::vector<PointCullingCandidate> young =
        map.read([&](const Map& view) { return collectPointCullingCandidates(view, keyFrame, params.pointCulling); });
    const std::vector<MapPointId> doomed = selectCullableMapPoints(young, params.pointCulling);
    if (!doomed.empty()) {
      stats.pointsCulled = map.write([&](Map& live) { return cullMapPoints(live, doomed); });
    }
  }

  // 3. New points by triangulation with the covisible neighbors.
  if (params.triangulate) {
    stats.pointsTriangulated = triangulateStage(map, keyFrame, params);
  }

  // 4. Fusion of duplicate points with the neighbors (SearchInNeighbors). Skipped while keyframes wait (the token also
  // fires for a backlog), as in the original.
  if (params.fuse && !stopToken.stop_requested()) {
    const FusionStats applied = fuseStage(map, keyFrame, params);
    stats.pointsMerged = applied.pointsMerged;
    stats.observationsFused = applied.observationsAdded;
  }

  // 5. Local bundle adjustment: the only long stage, so the only one that can be cancelled.
  if (params.localBa && !stopToken.stop_requested()) {
    localBaStage(map, keyFrame, params, stopToken, stats);
  }

  // 6. Keyframe culling (skipped while keyframes wait, like BA).
  if (params.cullKeyFrames && !stopToken.stop_requested()) {
    stats.keyFramesCulled = cullKeyFramesStage(map, keyFrame, params);
  }
// #endregion stages
