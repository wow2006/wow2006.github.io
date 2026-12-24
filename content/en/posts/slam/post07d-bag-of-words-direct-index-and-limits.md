---
title: "Post 07d: Bag of Words, the Direct Index and What It Cannot Do"
date: 2026-12-16T14:40:00+03:00
weight: 33
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - place-recognition
  - bag-of-words
  - orb-slam2
  - python
  - cpp
---

[Post 07c](../post07c-bag-of-words-database-and-places/) found a candidate near the query for 90 % of the revisits. A candidate is only an image: relocalization and loop closing need to know which keypoint of the new frame is which keypoint (and so which 3D point) of the candidate. So the second use of the words is to **match keypoints fast**: the **direct index** and `SearchByBoW`. Then we list what the score cannot do, with the failures we measured.

## What We Will Learn

* What the **direct index** is, and how matching only the descriptors under the same node of the tree cuts the comparisons to about 1 %.
* How we check a match without a ground truth of matches: the **epipolar line** from the ground-truth poses.
* What the level of the node trades: comparisons against missed matches, with real numbers.
* Where bag of words fails: a near miss, a wrong place, a candidate that cannot be matched, and a score that cannot be thresholded. A candidate is not an answer; geometry verifies it (posts 09 and 10).

---

## 1. The Direct Index: Match Only Inside a Node

Matching a candidate with the new image by brute force is the 1.4 million comparisons of post 07a. But we already know something: descriptors that are the same point are close, and close descriptors go down the same branches of the vocabulary tree. If two descriptors are in different subtrees near the root, they are far apart, and it is useless to compare them.

The **direct index** (DBoW2 calls it a *feature vector*) keeps, for each image, a map from a **node** of the tree to the indices of the descriptors that went through it. Not the leaf (the word, which is too fine: section 2 will show it misses most matches) and not the root, but the node a few levels above the leaves. ORB-SLAM2's `KeyFrame::ComputeBoW` calls `transform` with `levelsup = 4`; with \(L = 6\) levels, that is the node at depth 2 of the tree, one of at most 100. `ORBmatcher::SearchByBoW` then walks both direct indexes together, and for every node they have in common, compares only the descriptors under it: the best and the second best Hamming distance, a limit (`TH_LOW`, 50) and a ratio test, then the orientation histogram of post 06a2. It only uses keypoints of the candidate that have a map point, since the point of the match is to get 2D-3D pairs.

{{< code file="slam/post07/direct_index.py" region="search" title="Brute force and SearchByBoW (without the orientation check)" >}}

Our Python version lacks the orientation check and the restriction to keypoints with a map point (our test frames have no map). It uses the limit 50 and the ratio 0.75 of relocalization and loop closing; `TrackReferenceKeyFrame` uses 0.7.

### How do we know a match is right?

We have no list of true matches, but we have the ground-truth pose of each frame, and a camera that moved between two frames gives an **epipolar line** (post 03a) in the second image for every keypoint of the first. A right match must lie on its line. This is a necessary test, not a sufficient one: a wrong match can lie on the line by chance (a few percent of the time), and matches on a repeated pattern can slide along it.

{{< code file="slam/post07/direct_index.py" region="epipolar" title="Distance of a match to its epipolar line, from the ground-truth poses" >}}

We accept a match within **5 px** of its line. We first tried 2 px, but good matches fell outside it for frames a second apart: the ground-truth poses are not that exact (we did not find out whether the camera-to-body calibration or the timing of the poses is to blame). 5 px is generous and still rejects almost every wrong match.

## 2. What the Level of the Node Costs

We take 200 pairs of frames 1 s apart, and 200 pairs that are a **revisit** (the same place, 10 s or more apart, as in post 07c), and match each pair by brute force and with the direct index at different levels above the words. The table is for ORBvoc (\(L = 6\)); "found" is the share of the brute-force matches that lie on the epipolar line which the direct index finds too.

| Levels up from the words | Nodes used by one frame | Comparisons (% of brute force) | Good matches found, 1 s apart | Good matches found, revisit |
|---|---|---|---|---|
| 0 (the word itself) | 1,172 | 0.0 | 13 % | 9 % |
| 1 | 1,132 | 0.0 | 18 % | 13 % |
| 2 | 1,026 | 0.0 | 26 % | 21 % |
| 3 | 605 | 0.1 to 0.2 | 39 % | 34 % |
| **4 (ORB-SLAM2)** | **99** | **1.2** | **56 %** | **52 %** |
| 5 | 10 | 10.4 to 10.5 | 77 % | 75 % |

(Brute force needs 1,440,000 comparisons; the table lists medians over the 200 pairs.) Higher nodes are bigger, so there are more comparisons and more matches. Level 4 is ORB-SLAM2's compromise: 1.2 % of the comparisons for a little more than half of the good matches. What we get for them:

```text
  1 s apart: brute force, 1440000 comparisons, matches median 174, on the epipolar line median 92 (67 %); pairs with 15 or more on the line: 90 %
    levels up 4: comparisons   1.2 % of brute force, matches median  132, on the line   63 (63 %), finds 56 % of the brute-force matches on the line 15 or more on the line in 89 % of the pairs [frame uses 99 nodes]
  revisit: brute force, 1440000 comparisons, matches median 112, on the epipolar line median 22 (43 %); pairs with 15 or more on the line: 54 %
    levels up 4: comparisons   1.2 % of brute force, matches median   88, on the line   17 (41 %), finds 52 % of the brute-force matches on the line 15 or more on the line in 53 % of the pairs [frame uses 100 nodes]
```

<img src="/images/slam/post07/direct_index.png" alt="Left: a plot against the number of levels up the tree, from 0 to 5, of the share of good brute-force matches found (rising from 16 to 80 percent for pairs one second apart, and from 11 to 77 for revisits) and of the comparisons on a log axis (rising from about 0.002 to 10 percent). A vertical dotted line marks level 4. Right: two frames one second apart with the matches of the direct index drawn as points, green when they lie on the epipolar line and red when they do not" class="center">

*Left: the cost and the recall of the direct index against the level, for ORBvoc (the data of the table). Right: the 114 matches of one pair of frames 1 s apart (a pair with the median number of good matches), found in 1.1 % of the comparisons of brute force; the 63 green ones are within 5 px of the epipolar line.*

<small>Images: EuRoC MAV dataset, sequence V1_01_easy, cam0, timestamps 1403715336662142976 and 1403715337662142976. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified; matches drawn.</small>

What we read from it:

* **The direct index finds matches that are about as good as brute force for 1 % of the comparisons.** For frames 1 s apart: 63 matches on the epipolar line against 92, 89 % of the pairs with at least 15 of them (brute force: 90 %). It finds only 56 % of the *same* matches, but it finds others, probably because the ratio test among fewer candidates is less strict, so the total is close.
* **For a revisit the numbers are poor, with brute force too.** The median pair has 22 matches on the epipolar line by brute force and 17 with the direct index; at least 15 on the line in 54 % and 53 % of the pairs. The views differ (up to 0.5 m and 40 degrees apart, and taken 10 s or more apart, with changes in lighting and motion blur), and the ratio test throws out many. This matters in the next section.
* The matches off the line are 37 % (1 s) and 59 % (revisit) of the direct-index matches: many matches of a revisit are wrong. The RANSAC of posts 09 and 10 exists for that.

## 3. What Bag of Words Cannot Do

Bag of words answers "which old image looks like this one?", with the weaknesses that follow from how it works. Here is what we saw on V1_01_easy with ORBvoc and the threshold 0.024 (the one that gave a precision of 0.9 in post 07c):

```text
score >= 0.024: 288 queries accepted; the candidate is near the query for 236, not near for 52 (1 to 2 m: 49, over 2 m: 3)
right place (median score of the right answers): query 1360, best candidate 930, score 0.029, 43 s older, 0.84 m and 23 deg from the query
near miss (highest score of the not-near ones): query 1006, best candidate 410, score 0.047, 60 s older, 1.01 m and 5 deg from the query
wrong place (highest score of those over 2 m away): query 1330, best candidate 400, score 0.027, 93 s older, 4.86 m and 49 deg from the query
```

<img src="/images/slam/post07/failure_cases.png" alt="Three rows, each with a query image on the left and the best candidate on the right. Row one, right place: the same corner of a room with padded walls and a checkerboard, seen from slightly different positions. Row two, near miss: a white wall with a radiator and a shelf, seen from about one metre apart, with the second image closer to the wall. Row three, wrong place: a close-up of a mattress with horizontal stripes, against a white wall with a radiator" class="center">

*Three queries of V1_01_easy against the older frames, with ORBvoc. Top: a right answer with a typical score (0.84 m and 23 degrees apart, but plainly the same corner). Middle: the highest score among the answers that are not near: the same wall seen 1 m apart, a good candidate that our cut calls wrong. Bottom: the highest score among the answers more than 2 m away: a close-up of a mattress matched with the white wall; its score (0.027) is barely above the threshold.*

<small>Images: EuRoC MAV dataset, sequence V1_01_easy, cam0, timestamps 1403715410362142976, 1403715367362142976 (top), 1403715374962142976, 1403715315362142976 (middle), 1403715407362142976 and 1403715314362142976 (bottom). M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified.</small>

What the score can and cannot do:

* **It gives candidates, not answers.** Of the 288 accepted queries, 236 have a candidate near the query, and 52 do not. But "near" is a very weak promise: only 54 % of the revisit pairs have 15 or more good matches by brute force, and 53 % with the direct index. ORB-SLAM2's relocalization discards a candidate with fewer than 15 matches from `SearchByBoW`, and then runs RANSAC with a PnP solver; loop closing does the same with a similarity transformation (posts 09 and 10). **The score proposes; geometry decides.**
* **It does not know the distance.** The middle row is a good recognition of the same wall that the cut calls a miss: 49 of the 52 not-near answers are between 1 and 2 m from the query. The score says "I have seen this view", not "from here". Only geometry says from where.
* **It can be wrong, with a low margin.** The wrong place (bottom) has a score of 0.027, a hair above the threshold of 0.024 and close to the right answer of the top row (0.029). There is no clean gap between right and wrong scores; the ranges of post 07b overlap. Three of the 288 accepted answers are more than 2 m away.
* **It needs the same view.** The same position in another direction scores like a different place (0.006 against 0.007, post 07b).
* **Plain views are the weak point.** The dark band around frame 400 in the score matrix of post 07c is the plain white wall of the middle row: little texture, so few distinctive words. A plain wall matches itself and little else, and a mattress close-up ends up matched with a wall.
* **We did not measure** changes of light, moving objects or other sequences. Repeated textures (a tiled floor, a row of identical windows) are the classic cause of wrong candidates, and EuRoC has little of them.

That is why the next posts are built as they are. **Relocalization** (post 09): the database proposes keyframes, `SearchByBoW` matches keypoints, PnP with RANSAC accepts or rejects. **Loop closing** (post 10): a relative threshold, a candidate seen by consecutive keyframes, and a similarity transformation with RANSAC.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/features/bow_matching.cpp; searchByBoW lives in src/features, not src/bow. -->

`searchByBoW` is in `src/features/bow_matching.hpp` and `.cpp` (the matcher module, not `src/bow`): one function for the keyframe-to-frame search of relocalization and the keyframe-to-keyframe search of loop closing, with a `valid` flag per keypoint that says which keypoints have a map point. Both direct indexes are ordered maps, so it walks them together and jumps with `lower_bound`, as the original does:

{{< code file="slam/post07/cpp/bow_matching_excerpt.cpp" region="walk" title="Walk both direct indexes (bow_matching.cpp)" >}}

Inside a node it applies the distance limit (`maxDescriptorDistance`, 50) and the ratio test (`nnRatio`). Then the function makes the matches one-to-one (the original marks keypoints as taken while it runs; ours sorts afterwards, so rare ties can differ) and runs the same orientation-histogram filter as the search by projection. The default `nnRatio` of the parameter struct is 0.6; the relocalization in our tracker passes 0.75, as the original does (project notes). Our gtests check it on synthetic known matches; "agrees with projection matches on real frames" is still open in the roadmap.

## 5. Common Bugs

* **Comparing all descriptors "because it is only 1,000".** One pair is 1.4 million distances, and a relocalization has several candidates.
* **A node level that does not match the tree.** `levelsup = 4` assumes 6 levels. With a tree of 4 levels (our own), use 2; in general the node is at depth \(L - 4\), and with a shallower tree there is only one node.
* **Trusting the candidate.** A candidate that passes the score is not a place. Always verify it with matches and geometry before changing the map.

## Key Takeaways

* The **direct index** stores, for every image, the descriptors under each node 4 levels above the words (at most 100 nodes in ORB-SLAM2). `SearchByBoW` compares only descriptors under the same node: 1.2 % of the comparisons of brute force.
* On EuRoC with ORBvoc it finds 63 matches on the epipolar line against 92 for brute force (frames 1 s apart); for a revisit 17 against 22, and only about half of the pairs have 15 or more. The words themselves find 9 to 13 %.
* The score proposes candidates and gives no position: the best candidate is near for 236 of 288 accepted queries, 49 of the others show the same wall from 1 to 2 m, and 3 are really elsewhere.
* Verifying a candidate is the job of relocalization (post 09, PnP and RANSAC) and loop closing (post 10, a similarity transformation). Before them, post 08 (coming soon) builds the map the candidates point to.

{{< quiz >}}
- q: 'ORB-SLAM2 stores the direct index with the node 4 levels above the leaves (L = 6). Why not the leaves themselves, the words?'
  options:
    - 'Leaves would need more memory but give the same matches.'
    - 'Descriptors of the same point are often in different words (11 to 17 % in the same word on our data), so almost all matches would be missed; a node higher up in the tree is large enough to contain both.'
    - 'Because the leaves do not store descriptors.'
  answer: 1
  explain: 'At level 0 the direct index found 9 to 13 % of the good brute-force matches; at level 4, 52 to 56 %, for 1.2 % of the comparisons.'
- q: 'For about half of the true revisits, our direct-index matching gives fewer than 15 matches near the epipolar line. What does ORB-SLAM2 do with such a candidate in relocalization?'
  options:
    - 'It still runs PnP with whatever matches it has.'
    - 'It discards it: SearchByBoW must give at least 15 matches before the PnP solver is set up.'
    - 'It lowers the vocabulary size.'
  answer: 1
  explain: 'Tracking::Relocalization marks a candidate keyframe as discarded when nmatches < 15. A candidate that is near can still fail at this stage.'
- q: 'The best candidate of a query is a frame 1 m away with the same view, and the score is high. Is it a mistake of the bag of words?'
  options:
    - 'Yes: the bag of words must return only frames within 0.5 m.'
    - 'No: the score compares views, not positions. It is a good candidate; the distance is for the geometry to find.'
    - 'Yes: the vocabulary has too few words.'
  answer: 1
  explain: 'Bag of words has no notion of metric distance. That is why the evaluation has a grey zone, and why geometry verifies and positions every candidate.'
{{< /quiz >}}

**Previous:** [Post 07c: Bag of Words, the Database and Recognising Places](../post07c-bag-of-words-database-and-places/)

**Next:** Post 08: Local Mapping (coming soon)
