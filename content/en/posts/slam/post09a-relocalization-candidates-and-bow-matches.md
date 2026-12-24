---
title: "Post 09a: Relocalization, Candidates and Bag-of-Words Matches"
date: 2026-12-16T15:50:00+03:00
weight: 27
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - relocalization
  - place-recognition
  - bag-of-words
  - orb-slam2
  - python
  - cpp
---

[Post 08](../post08a-local-mapping-new-keyframe-and-culling/) gave us a map that grows and stays clean. Tracking can still lose the camera: a fast turn, motion blur, a hand in front of the lens, a white wall with nothing on it. When that happens the tracker has no pose to start from, and everything in posts 06 and 08 needs a starting pose. **Relocalization** is the way back: take one new frame, and find where the camera is *in the existing map*, with no guess. It uses the bag of words of [post 07](../post07a-bag-of-words-vocabulary-tree/) to propose keyframes, then geometry to decide. This is part a of five: how tracking is declared lost, how the database proposes candidates, and how keypoints are matched to a candidate. [Part b](../post09b-relocalization-pnp-and-epnp/) and [part c](../post09c-relocalization-ransac/) find the pose from the matches (PnP and RANSAC), [part d](../post09d-relocalization-optimization-and-the-50-inlier-rule/) checks it and measures it, and [part e](../post09e-relocalization-places-not-in-the-map-and-the-whole-system/) tests places that are not in the map and the whole system.

## What We Will Learn

* When ORB-SLAM2 declares the tracking lost, and what it does from then on.
* The query of `DetectRelocalizationCandidates`: shared words, the 0.8 limit, scores, covisible groups, the 0.75 limit.
* How `SearchByBoW` matches the keypoints of a candidate to the new frame, with the numbers of the original.
* How we make lost frames on purpose on EuRoC, and how we judge the answers.
* What we measured for the candidates and for the matches, and where this first half fails.

---

## 1. When Is the Tracking Lost?

The tracker of [post 06](../post06a-tracking-motion-model-and-search/) tries three things on every frame, and gives up on a step when its numbers are too low (all of them from `Tracking.cc`):

1. **The motion model.** Search by projection around the predicted pose, with a window of 7 px; if fewer than 20 points are found, with a window of 14 px. Under 20 again: the step fails. After the pose optimization, fewer than 10 points that have observations in the map: it fails.
2. **The reference keyframe.** If the motion model fails (or there is no velocity yet), the points of the reference keyframe are matched by bag of words (`SearchByBoW`, ratio 0.7). Fewer than 15 matches: it fails. Fewer than 10 points after the optimization: it fails.
3. **The local map.** With a pose from step 1 or 2, `TrackLocalMap` projects the whole local map and optimizes again. Fewer than **30** inliers: tracking failed. (Within one second of a relocalization, `mMaxFrames` frames, the limit is 50.)

If all of this fails, the state is `LOST`. From then on, **every new frame goes to `Relocalization()` and nothing else**: no velocity, no local map, no keyframes. The map stops growing and nothing in it changes until some frame is relocalized. There is one exception: if the system is lost while the map has 5 keyframes or fewer, it resets and starts a new map, since there is nothing to come back to.

Relocalization compares the new frame with the **keyframes of the map**, so it can only answer "where am I in the map I have". If the camera is somewhere the map has never seen, there is nothing to find, and the right answer is "I do not know". Part e and post 10 come back to this.

## 2. Making Lost Frames on Purpose

Our Python tracker of post 08 does not declare itself lost, and our C++ one never did on V1_01_easy (0 relocalizations), so we make the situation. The mapper of post 08 runs over frames 11 to 1430 of V1_01_easy (1,420 frames at 10 per second, the cache of post 07; the final map has 106 keyframes and 7,756 points). Every 10 frames from frame 150 we imagine that tracking was lost *at that frame*: the map is frozen as it is. After a gap of **G** frames the camera is somewhere else, and the frame that arrives is the query. G is 10 (1 s), 30 (3 s) or 90 (9 s), so there are 368 attempts: 126, 124 and 118.

{{< code file="slam/post09/reloc_events.py" region="retry" title="If the first try fails, the lost tracker tries the next frame, and the next (300 at most)" >}}

How do we judge an answer? Two references, neither of them needs the relocalizer to be right:

* The ground truth says **which keyframes of the map are near the query**: within 1 m and with optical axes within 60 degrees, as in [post 07c](../post07c-bag-of-words-database-and-places/). Then a failure with a keyframe near is a miss of the method, and a failure without one is the expected answer.
* The pose the tracker really had at that frame in the run without a gap, which lives in the same map, and the ground-truth position after the same alignment as the ATE ([post 00b](../post00b-orb-slam2-tour-euroc-and-error/)). We call a pose **correct** if it is within 10 cm and 5 degrees of the tracker's pose.

## 3. Step 1: the Keyframes That Might Be Right

`KeyFrameDatabase::DetectRelocalizationCandidates` is the query of post 07c with one more step, because a place is seen by several keyframes. We read it in the original, in four steps:

1. **Shared words.** For every word of the query, take the keyframes that contain it (the inverted file) and count the words each keyframe shares with the query.
2. **The 0.8 limit.** Only keyframes with *more than* 0.8 times the largest count get a score (the L1 score of [post 07b](../post07b-bag-of-words-tf-idf-and-score/)).
3. **Groups.** Every scored keyframe, with its 10 best covisible neighbours ([post 08a](../post08a-local-mapping-new-keyframe-and-culling/)) that were scored too, forms a group. The group has an **accumulated score**, the sum of the scores of its members, and a best member.
4. **The 0.75 limit.** The groups with an accumulated score above 0.75 times the best one each give their best member as a candidate.

A place seen by five keyframes with scores of 0.02 each is better evidence than one keyframe with 0.04: the group sums up what the neighbours say.

{{< code file="slam/post09/reloc_common.py" region="candidates" title="DetectRelocalizationCandidates in Python" >}}

<img src="/images/slam/post09/candidates.png" alt="Three bar charts for one query. Left: for 27 keyframes, the number of words shared with the query, between 3 and 19, with a dashed line at 15.2, 0.8 times the largest count; three keyframes (numbers 9, 11 and 12) are above it or near it. Middle: the scores of the three scored keyframes, between 0.012 and 0.014. Right: the accumulated score of the groups, one bar at keyframe 11 with 0.041, above the dashed line at 0.031" class="center">

*One query: the frame 30 frames after a loss at frame 530, against the 27 keyframes of the map at that time. Left: words shared with the query and the 0.8 limit. Middle: the scores of the keyframes that pass it (about 0.013: ORBvoc scores are small). Right: the groups; only the one around keyframe 11 passes 0.75 times the best.*

What the 368 attempts show:

* **The 0.8 limit is what keeps the work small.** The median map has 39 keyframes, and in the median attempt *all* 39 share at least one word with the query (ORBvoc has common words), but a median of **2** is scored. Most queries (334 of 368) end with exactly **one candidate**; 26 have two, and the largest number is 5.
* **The candidate is often near.** For the attempts where the ground truth has a keyframe near the query, a candidate is near in 96 of 118 (gap 10), 51 of 78 (gap 30) and 42 of 60 (gap 90), which is 81 %, 65 % and 70 %. The longer the gap, the further the camera has gone and the fewer of its views are in the map.

Two details of the original that we saw while reading it:

* The order of the candidates is not by score: it is the order in which the keyframes were first met going through the words of the query. Our Python copies that order; our C++ sorts them best first.
* In the group step, the original adds the score of every neighbour that shares *a* word with the query, not only of the scored ones. A neighbour below the 0.8 limit has no score of this query, and its `mRelocScore` is not initialized in the constructor (`KeyFrame.cc` sets `mnRelocQuery` and `mnRelocWords`, not `mRelocScore`), so it adds what an earlier query left there. We add only scored neighbours, as our C++ does. We did not measure what it changes.

## 4. Step 2: Match the Keypoints of Each Candidate

A candidate is an image. To find a pose we need, for the keypoints of the new frame, the **3D points** they see, and the 3D points live in the keyframes: each keypoint of a keyframe may have a map point. So we match the keypoints of the candidate that have a map point to the keypoints of the new frame. That is `ORBmatcher::SearchByBoW(KeyFrame*, Frame&, ...)`, the matcher of [post 07d](../post07d-bag-of-words-direct-index-and-limits/) with the settings of relocalization:

* only the **keypoints of the keyframe that have a map point** (and a good one) are candidates;
* the descriptors are compared only **under the same vocabulary node** (the direct index, 4 levels above the words);
* the closest descriptor must be within **50 bits** (`TH_LOW`) and closer than **0.75 times** the second closest, among the keypoints of the frame that are not taken yet;
* the **orientation histogram** of [post 06a](../post06a-tracking-motion-model-and-search/): the three fullest bins of the angle difference are kept, the other matches go.

The caller `ORBmatcher matcher(0.75, true)` passes the 0.75: the tracker's reference-keyframe step uses 0.7, loop closing 0.75. A candidate with **fewer than 15 matches is dropped**. The rest go to PnP, in parts b and c.

{{< code file="slam/post09/reloc_common.py" region="search_by_bow" title="SearchByBoW(keyframe, frame) in Python" >}}

<img src="/images/slam/post09/bow_matches.png" alt="Two grey-level images of the same corner of a room side by side, the left one a keyframe, the right one the lost frame three seconds later and about one metre away. The left image shows a wooden wall, a mattress leaning on it and a colourful mat on the floor; the right one shows the same wall and mattress from further right. Thirty green lines join keypoints of the two images, seven red lines are wrong matches, and many orange dots mark points found later in the right image" class="center">

*Keyframe 11 (left) and the frame that arrives after the gap (right). SearchByBoW found 37 matches. Green: kept by the pose of part c (30). Red: dropped (7). Orange dots: the 119 points that part d finds by projection once the pose is known.*

<small>Images: EuRoC MAV dataset, sequence V1_01_easy, cam0, timestamps 1403715292962142976 (left) and 1403715330362142976 (right). M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified; matches drawn.</small>

What the numbers say:

* **The matching is the bottleneck.** Of the 127 attempts that fail, **106** fail here: *every* candidate has fewer than 15 matches (and 16 more fail in RANSAC, 5 in the final optimization; part d has the table). The winning candidates have a median of 44 matches. The candidate may be the right place, seen from another side or blurred, and the ratio test throws the matches away.
* **A single wrong match on the figure does not matter.** Seven of 37 are wrong, and the geometry of part c takes them out. That is how we read the 15 (the source gives no reason): it is not a quality test, it is the least number of points for which a RANSAC makes sense.

## 5. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/map/keyframe_database.cpp and src/tracking/tracker.cpp. -->

The database query is `KeyFrameDatabase::detect`, shared with the loop query of post 10. Relocalization passes `bestFirst` and a score limit of 0 (the loop passes a limit from the keyframe's neighbours):

{{< code file="slam/post09/cpp/relocalization_excerpt.cpp" region="candidates" title="Candidates (keyframe_database.cpp)" >}}

Where it sits in the tracker: relocalization is tried, on the same frame, when the motion model and the last-pose search both failed. The original declares the state `LOST` first and relocalizes from the next frame; ours loses no frame. Without a vocabulary there is no relocalization; with one, the map is kept while lost, unless it has 5 keyframes or fewer, as in the original:

{{< code file="slam/post09/cpp/relocalization_excerpt.cpp" region="lost" title="Relocalization in the tracker (tracker.cpp)" >}}

The matcher is the `searchByBoW` of post 07d, with `nnRatio = 0.75` and at least 15 matches (`kMinBowMatches`).

## 6. Common Bugs

* **Taking the best-scoring keyframe only.** The group step exists because the best keyframe alone is often the wrong one of a neighbourhood; its neighbours vote.
* **Matching all frame keypoints to all keyframe keypoints.** The original compares only under the same node (post 07d). Brute force compares every pair of descriptors.

## Key Takeaways

* Tracking is lost when the motion model, the reference keyframe and the local map (30 inliers) all fail. From then on every frame goes to `Relocalization()` and the map is frozen, unless the system is lost with 5 keyframes or fewer: then it resets.
* The query: more than 0.8 of the largest number of shared words, an L1 score, a group per keyframe with its 10 best covisible neighbours, groups above 0.75 of the best. On our map: 39 keyframes, 2 scored, one candidate in 334 of 368 attempts.
* `SearchByBoW` matches the keypoints with a map point under the same node: at most 50 bits, ratio 0.75, orientation histogram; fewer than 15 matches drops the candidate. This is where 106 of our 127 failures happen.
* The candidate is only an image; the next step turns the matches into a pose.

{{< quiz >}}
- q: 'A query shares 40 words with its best keyframe in the database. Which keyframes get a BoW score?'
  options:
    - 'Those that share 32 or more words with the query.'
    - 'Those that share more than 32 words (0.8 times 40).'
    - 'All keyframes that share at least one word.'
  answer: 1
  explain: 'The code is mnRelocWords > minCommonWords with minCommonWords = (int)(0.8 * 40) = 32: strictly more than.'
- q: 'Why does the query add the scores of covisible neighbours in a group?'
  options:
    - 'To make the scores comparable with those of loop closing.'
    - 'A place is seen by several keyframes. A group with many good neighbours is stronger evidence than one keyframe with a good score, and its best member is a better candidate.'
    - 'To remove keyframes that have no map points.'
  answer: 1
  explain: 'The accumulated score decides which groups pass the 0.75 limit; the best member of each group is the candidate.'
- q: 'On our 368 attempts, where do most failures happen?'
  options:
    - 'In RANSAC: the poses are inaccurate.'
    - 'In SearchByBoW: every candidate has fewer than 15 matches (106 of 127 failures).'
    - 'In the database query: no keyframe shares a word.'
  answer: 1
  explain: 'Every keyframe shares a word with ORBvoc, and 334 attempts have a candidate; the matches between the candidate and the new view are too few.'
{{< /quiz >}}

**Previous:** [Post 08f: Local Mapping, Keyframe Culling and the Whole Run](../post08f-local-mapping-keyframe-culling-and-the-whole-run/)

**Next:** [Post 09b: Relocalization, PnP and EPnP](../post09b-relocalization-pnp-and-epnp/)
