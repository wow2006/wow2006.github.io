// Excerpt from src/mapping/triangulation.cpp of our C++ repo (orb_slam2_learning), shortened.
// Not a complete file: it does not compile on its own.

// #region neighbors
// triangulateNewPoints: for each of the best covisible neighbors of the new keyframe.
  for (const KeyFrameId neighborId : map.bestCovisibleKeyFrames(current, params.numNeighbors)) {
    // ...
    // Stereo: a neighbor closer than one stereo baseline gives too little parallax.
    if ((second->cameraCenter() - centerA).norm() < minBaseline) {
      continue;
    }
    for (const auto& [keypointA, keypointB] : matchEpipolar(*first, *second, firstUsed, params)) {
      const std::optional<Eigen::Vector3d> pointW = triangulatePair(*first, keypointA, *second, keypointB, params);
      if (!pointW.has_value()) {
        continue;
      }
      firstUsed.at(keypointA) = true;   // a keypoint of the new keyframe gets at most one point
      // ... candidates.push_back(...)
    }
  }
// #endregion neighbors

// #region epipolar
// lyingOnLine: the keypoint of the second keyframe must be on the epipolar line of the first, within its sigma.
  const double signedDistance =
      (line.coefficients.x() * pixelX) + (line.coefficients.y() * pixelY) + line.coefficients.z();
  if ((signedDistance * signedDistance) > params.epipolarChi2 * scale * scale * line.norm2) {   // 3.84 sigma^2
    return false;
  }
  if (geometry.epipole.has_value() && !anyStereo) {
    // Near the epipole the epipolar line says nothing about the depth.
    const double radius = params.epipoleRadius * scale;
    // ... (distance to the epipole)
    if (((deltaX * deltaX) + (deltaY * deltaY)) < radius * radius) {
      return false;
    }
  }
  return true;
// #endregion epipolar

// #region parallax
// triangulatePair: two rays if their angle is wide enough, else the stereo depth.
  const double cosRays = rayA.dot(rayB) / (rayA.norm() * rayB.norm());
  // Without a stereo keypoint, "cosRays + 1" never beats the rays (cosRays < cosStereo always holds).
  double cosStereo = cosRays + 1.0;
  if (stereoA) {
    cosStereo = std::min(cosStereo, stereoParallaxCos(first, keypointA));
  }
  if (stereoB) {
    cosStereo = std::min(cosStereo, stereoParallaxCos(second, keypointB));
  }

  std::optional<Eigen::Vector3d> pointW;
  if (cosRays < cosStereo && cosRays > kMinRayAngleCos && (stereoA || stereoB || cosRays < params.maxCosParallax)) {
    pointW = triangulateLinear(first, kpA.pt, second, kpB.pt);
  } else if (stereoA) {
    pointW = first.tcw.inverse() * first.camera.unproject(/* pixel of A, stereo depth of A */);
  } else if (stereoB) {
    pointW = second.tcw.inverse() * second.camera.unproject(/* pixel of B, stereo depth of B */);
  }
// #endregion parallax

// #region checks
// Then: positive depth and reprojection error in both keyframes, and the scale consistency.
  if (!pointW.has_value() || !reprojectsWell(first, *pointW, keypointA, params) ||
      !reprojectsWell(second, *pointW, keypointB, params)) {
    return std::nullopt;
  }
  const double distanceA = (*pointW - first.cameraCenter()).norm();
  const double distanceB = (*pointW - second.cameraCenter()).norm();
  // ... (scaleStep = the scale factor between two pyramid levels)
  const double ratioFactor = params.ratioFactor * scaleStep;               // 1.5 * 1.2
  const double ratioDistance = distanceB / distanceA;
  const double ratioScale = levelScale(first, kpA.octave) / levelScale(second, kpB.octave);
  if ((ratioDistance * ratioFactor) < ratioScale || ratioDistance > (ratioScale * ratioFactor)) {
    return std::nullopt;
  }
// #endregion checks
