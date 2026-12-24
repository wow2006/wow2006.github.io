// Excerpt from src/mapping/local_ba_adapter.cpp and src/optim/local_ba.cpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region problem
// buildLocalBaInput (local_ba_adapter.cpp): local keyframes = the new one and its covisible neighbors; local points =
// everything they see; a keyframe outside the local set that sees a local point joins the problem with a FIXED pose.
  builder.addKeyFrame(current, *currentKeyFrame, true);
  for (const CovisibilityEdge& edge : currentKeyFrame->covisibility) {
    // ... (the neighbor, if it exists and is not in yet)
      builder.addKeyFrame(edge.keyFrame, *neighbor, true);
  }
  builder.addLocalPoints(builder.input.keyFrames.size());
// and in addKeyFrame:
    input.problem.keyFrames.push_back({.tcw = keyFrame.tcw, .fixed = !local || keyFrame.serial == oldest});
// #endregion problem

// #region residual
// ReprojectionCost (local_ba.cpp): sqrt(invSigma2) * (measurement - projection); a stereo observation has a third row.
    const Eigen::Matrix<T, 3, 1> pointCam = (rotation * pointW) + translation;
    if (pointCam.z() <= T(kMinDepth)) {
      return false;                       // behind the camera: an invalid step for Ceres
    }
    const T invZ = T(1.0) / pointCam.z();
    const T pixelU = (T(cam->fx) * pointCam.x() * invZ) + T(cam->cx);
    const T pixelV = (T(cam->fy) * pointCam.y() * invZ) + T(cam->cy);
    const double weight = std::sqrt(obs->invSigma2);
    residualVec(0) = T(weight) * (T(obs->uv.x()) - pixelU);
    residualVec(1) = T(weight) * (T(obs->uv.y()) - pixelV);
    if constexpr (Stereo) {
      residualVec(2) = T(weight) * (T(obs->uRight) - (pixelU - (T(cam->bf) * invZ)));
    }
// #endregion residual

// #region rounds
// Solver::run: round 1, Huber, all observations; classify; round 2, plain least squares on the inliers.
    classify(/*startState=*/true);
    if (optimize(params.robustFirstRound, params.iterationsRobust)) {      // 5 iterations
      classify(/*startState=*/false);                                        // chi-square gate: 5.991 mono, 7.815 stereo
      optimize(/*robust=*/false, params.iterationsFinal);                  // 10 iterations
    }
    return finish();                                                         // outliers = every observation over the gate
// #endregion rounds

// #region schur
// Solver::optimize: the points are eliminated first (group 0), the keyframes form the reduced system (group 1).
        ordering->AddElementToGroup(pose, 1);
        // ...
        ordering->AddElementToGroup(point, 0);
    // ...
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.linear_solver_ordering = ordering;
    options.max_num_iterations = maxIterations;
// #endregion schur
