// Excerpts of our Sim3 solver (src/loop/sim3_solver.cpp), unchanged except for the region markers.
// #region budget
Sim3Solver::Sim3Solver(std::vector<Sim3Correspondence> correspondences, Sim3Intrinsics intrinsics,
                       Sim3SolverParams params)
    : data(std::move(correspondences)), cam(intrinsics), opts(params), rng(params.seed), budget(1) {
  const auto n = static_cast<double>(data.size());
  if (data.size() >= kSampleSize && opts.minInliers > 0) {
    const double epsilon = std::min(1.0, static_cast<double>(opts.minInliers) / n);
    const double denom = std::log(1.0 - (epsilon * epsilon * epsilon));
    const double needed = denom < 0.0 ? std::ceil(std::log(1.0 - opts.probability) / denom) : 1.0;
    budget = std::clamp(static_cast<int>(std::min(needed, 1e9)), 1, std::max(1, opts.maxIterations));
  }
}
// #endregion budget

// #region horn
Sophus::Sim3d Sim3Solver::alignHorn(const std::vector<Eigen::Vector3d>& pointsA,
                                    const std::vector<Eigen::Vector3d>& pointsB, bool fixScale) {
  const Eigen::Vector3d ca = centroid(pointsA);
  const Eigen::Vector3d cb = centroid(pointsB);
  Eigen::Matrix3d s = Eigen::Matrix3d::Zero();  // s(i, j) = sum a_i * b_j
  double sumA = 0.0;
  double sumB = 0.0;
  for (std::size_t i = 0; i < pointsA.size(); ++i) {
    const Eigen::Vector3d pa = pointsA[i] - ca;
    const Eigen::Vector3d pb = pointsB[i] - cb;
    s += pa * pb.transpose();
    sumA += pa.squaredNorm();
    sumB += pb.squaredNorm();
  }
  Eigen::Matrix4d n;
  n << s(0, 0) + s(1, 1) + s(2, 2), s(1, 2) - s(2, 1), s(2, 0) - s(0, 2), s(0, 1) - s(1, 0),  //
      s(1, 2) - s(2, 1), s(0, 0) - s(1, 1) - s(2, 2), s(0, 1) + s(1, 0), s(2, 0) + s(0, 2),   //
      s(2, 0) - s(0, 2), s(0, 1) + s(1, 0), -s(0, 0) + s(1, 1) - s(2, 2), s(1, 2) + s(2, 1),  //
      s(0, 1) - s(1, 0), s(2, 0) + s(0, 2), s(1, 2) + s(2, 1), -s(0, 0) - s(1, 1) + s(2, 2);
  const Eigen::Vector4d q = largestEigenvector(n);
  const Eigen::Quaterniond rot(q(0), q(1), q(2), q(3));  // (w, x, y, z)
  const Eigen::Quaterniond unit = rot.normalized();
  const double scale = (fixScale || sumA <= 0.0) ? 1.0 : std::sqrt(sumB / sumA);
  const Eigen::Vector3d t = cb - (scale * (unit * ca));
  return Sophus::Sim3d(Sophus::RxSO3d(scale, unit), t);
}
// #endregion horn

// #region iterate
std::expected<Sim3Result, Sim3Failure> Sim3Solver::iterate(int numIterations) {
  const auto n = data.size();
  if (n < kSampleSize) {
    return std::unexpected(Sim3Failure::tooFewCorrespondences);
  }
  if (std::cmp_less(n, opts.minInliers)) {
    return std::unexpected(Sim3Failure::exhausted);
  }
  Sim3Result best;
  std::vector<bool> flags;
  std::vector<std::size_t> pool(n);
  std::vector<Eigen::Vector3d> sampleA(kSampleSize);
  std::vector<Eigen::Vector3d> sampleB(kSampleSize);
  for (int it = 0; it < numIterations && done < budget; ++it) {
    ++done;
    // Partial Fisher-Yates with raw mt19937 output (the distributions are not portable across standard libraries).
    std::iota(pool.begin(), pool.end(), std::size_t{0});
    for (std::size_t k = 0; k < kSampleSize; ++k) {
      const std::size_t pick = k + (rng() % (n - k));
      std::swap(pool[k], pool[pick]);
      sampleA[k] = data[pool[k]].p2;
      sampleB[k] = data[pool[k]].p1;
    }
    const Sophus::Sim3d t12 = alignHorn(sampleA, sampleB, opts.fixScale);
    const int inliers = countInliers(t12, flags);
    if (inliers <= bestInliers) {
      continue;
    }
    bestInliers = inliers;
    best.t12 = t12;
    best.inliers = flags;
    best.numInliers = inliers;
    if (inliers <= opts.minInliers) {  // the original accepts more than `minInliers`, not exactly that many
      continue;
    }
    // Refine on all inliers of the winning hypothesis; keep it only if it does not lose inliers.
    std::vector<Eigen::Vector3d> a;
    std::vector<Eigen::Vector3d> b;
    for (std::size_t i = 0; i < n; ++i) {
      if (best.inliers[i]) {
        a.push_back(data[i].p2);
        b.push_back(data[i].p1);
      }
    }
    const Sophus::Sim3d refined = alignHorn(a, b, opts.fixScale);
    const int refinedInliers = countInliers(refined, flags);
    if (refinedInliers >= best.numInliers) {
      best.t12 = refined;
      best.inliers = flags;
      best.numInliers = refinedInliers;
    }
    return best;
  }
  return std::unexpected(done >= budget ? Sim3Failure::exhausted : Sim3Failure::notConverged);
}

}  // namespace orb::loop
// #endregion iterate
