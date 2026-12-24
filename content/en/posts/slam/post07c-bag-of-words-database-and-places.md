---
title: "Post 07c: Bag of Words, the Database and Recognising Places"
date: 2026-12-16T14:30:00+03:00
weight: 20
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

[Post 07b](../post07b-bag-of-words-tf-idf-and-score/) gave us one number for two images. A map has hundreds or thousands of keyframes, and we cannot score the new image against all of them, not even with a cheap score. This post builds the structure that finds the best candidates without looking at most of the database, the **inverted file** of ORB-SLAM2's `KeyFrameDatabase`. Then we measure the whole chain on EuRoC: query every frame of V1_01_easy against the older ones, and count how often the best candidate really is the same place.

## What We Will Learn

* How an **inverted file** (word to images) and a filter on the number of shared words let a query touch only a few images.
* How to say, with ground-truth poses, whether a candidate is "right".
* How often the best candidate is right, for vocabularies of 100 to 971,814 words, and what precision and recall we get when we accept only high scores.
* Why a good vocabulary for your scene can beat a general one, and why the score threshold depends on the vocabulary.

---

## 1. The Inverted File

Think of the index at the back of a book: for each word, the pages where it appears. To find the pages about whales you do not read the book; you open the index at "whale". An **inverted file** is that index. For each word of the vocabulary, it stores the list of images that contain it.

A query with a new image goes like this:

1. For every word of the new image, take the list of the images that contain it. Count, for each image, how many words it shares with the query.
2. Keep only the images that share **more than 0.8 times the largest count**. Images that share far fewer words than the best one cannot score well, so we do not compute their score at all.
3. Compute the L1 score (post 07b) for the images that are left, and sort.

ORB-SLAM2's `KeyFrameDatabase` does exactly this: a vector with one list of keyframes per word (`mvInvertedFile`, as long as the vocabulary), and the factor 0.8 in `DetectLoopCandidates` and `DetectRelocalizationCandidates`.

{{< code file="slam/post07/bow.py" region="database" title="The inverted file and the query" >}}

How much work does it save? In our test, the database grows up to 134 images (we explain it in section 2). Here are the queries that see 120 or more images in it (145 queries, the median of each count):

```text
=== all L4: 9991 words ===
  inverted file, queries against 120+ images (145 queries): 127 images share a word, 65 share enough and are scored (median); 9634 words in the file, median list length 12
=== all L5: 97836 words ===
  inverted file, queries against 120+ images (145 queries): 127 images share a word, 10 share enough and are scored (median); 47459 words in the file, median list length 2
=== ORBvoc: 971814 words ===
  inverted file, queries against 120+ images (145 queries): 127 images share a word, 4 share enough and are scored (median); 103617 words in the file, median list length 1
```

With ORBvoc, every image of the database shares at least one word with the query (127 of 127), but the 0.8 filter leaves **4** to score. The longer the words, the shorter the lists: with a million words, the median list has one image, so reading the lists costs about as many steps as the query has words (about 1,165), however many images are in the database. With 100 words, the lists are as long as the database. The database is small here; its value grows with the map.

## 2. The Experiment: Recognising Places in V1_01_easy

We query every frame of V1_01_easy against the older frames, as a SLAM system would. The test frames are every second frame (10 per second), 1,435 of them with a ground-truth pose. The database holds every 10th frame (one per second; our C++ tracker with local mapping made 117 keyframes in the 145 s of this sequence, one per 1.2 s, according to the project notes), and only frames at least 10 s older than the query: the camera is always near what it saw a second ago, which is not a recognition.

### What counts as the same place

We need a ground truth for a "right" answer. We use the poses (post 00b): two frames are the **same place** if they are less than 0.5 m apart and their optical axes are less than 40 degrees apart. Frames that are **near** are within 1 m and 60 degrees. The difference matters, because the score does not know where the cut is:

{{< code file="slam/post07/place_common.py" region="truth" title="Same place, and near" >}}

A query is a **revisit** if some database frame is in the same place, and a **no-revisit** if none is even near. The queries in between are left out of the counts (402 of 1,435); we say so again where it matters. A candidate is **right** if it is near the query.

{{< code file="slam/post07/place_common.py" region="loop" title="Query every frame against the older frames" >}}

We tried it first with a stricter rule: a candidate is right only if it is in the same place (0.5 m). The highest-scoring "errors" were then frames 0.50, 0.54, 0.59 m from the query with the angle within 1 degree: the same view, counted as wrong by the cut. That is why the grey zone exists.

### The result

```text
queries: 239 with a revisit, 794 without, 402 in between (left out)
```

| Vocabulary | Words | Best candidate is near | One of the best 3 is near | Best recall at precision 0.9 (score threshold) |
|---|---|---|---|---|
| tree, 2 levels | 100 | 50 % | 74 % | none reaches 0.9 |
| tree, 3 levels | 1,000 | 79 % | 91 % | 0.07 (0.520) |
| tree, 4 levels | 9,991 | 90 % | 94 % | 0.72 (0.167) |
| tree, 5 levels | 97,836 | 95 % | 98 % | 0.82 (0.058) |
| tree, 4 levels, trained on V2_01 and V2_02 only | 9,998 | 86 % | 95 % | 0.66 (0.176) |
| ORBvoc | 971,814 | 90 % | 96 % | 0.62 (0.024) |

The first two numeric columns count the 239 revisit queries. The last column accepts the best candidate of a query only if its score is above a threshold, and counts precision over the 239 revisits and 794 no-revisits (the queries in between are left out): it is the best recall at which at least 90 % of the accepted queries are right.

<img src="/images/slam/post07/place_recognition.png" alt="Three panels. Left: a matrix of the score between every two frames of V1_01_easy, with a bright diagonal and some bright blobs off the diagonal. Middle: the ground truth, the same place in black, with a thick diagonal and a few blobs at the same positions as the bright ones on the left. Right: precision against recall curves for five vocabularies; the curve of the vocabulary with 1,000 words is far below the others, and the curves of 9,991 and 97,836 words stay near 1 until a recall of 0.7 to 0.8" class="center">

*Left: the L1 score between every two frames (our tree with 4 levels). The diagonal is a frame against its neighbours; the dark bands are frames that match everything poorly, such as the plain white wall of post 07d. Middle: the ground truth, the same place in black. The off-diagonal blobs are the revisits. Right: precision and recall when we accept the best candidate above a threshold, for each vocabulary.*

What we read from it, honestly:

* **A bigger vocabulary finds the place more often:** the best candidate is near the query for 50 %, 79 %, 90 % and 95 % of the revisits as the words go from 100 to 97,836, and one of the best three is near for up to 98 %. It is the effect of post 07b (ratio 1.07 to 2.2), now as a hit rate.
* **ORBvoc reaches 90 %, not the best number here.** The tree with 97,836 words does better (95 %, and a recall of 0.82 at precision 0.9, against 0.62). We should not read that as "ours is better than DBoW2's": ORBvoc was trained once on other images and works on any scene, while our trees saw V1_02 and V1_03, which are filmed in the room we test in. Trained only on V2_01 and V2_02, filmed in the second room, our 4-level tree falls from 90 % to 86 % and from a recall of 0.72 to 0.66. That room is not a scene the tree has never seen: it shares some scenery with V1_01 (post 09e relocalizes 48 of 228 V2_01 frames against a V1_01 map). So this measures a vocabulary that saw part of the scene, and a truly new scene may cost more; we did not test one. A vocabulary that has seen your kind of scene is a small advantage.
* **The score threshold depends on the vocabulary.** A precision of 0.9 needs a score above 0.167 for the tree with 9,991 words, 0.058 with 97,836, and **0.024 for ORBvoc**. The threshold cannot be copied from one vocabulary to another, and not from one scene to another either. ORB-SLAM2 does not use a fixed one in loop closing: it takes the lowest score of the new keyframe against its neighbours in the covisibility graph as the minimum (post 10).
* **Accept more, and precision falls fast.** For ORBvoc, a recall of 0.62 costs 10 % wrong, a recall of 0.43 gives 5 % wrong (precision 0.95, threshold 0.030), and 0.21 gives no wrong at all (threshold 0.048). In loop closing a wrong loop is far worse than a missed one, so the thresholds are strict, and each candidate is verified by geometry (post 10).
* **A hit is not a good match.** "Near" allows 1 m and 60 degrees. Whether two frames at that distance can be matched at all is the topic of post 07d.

{{< sidenote >}}One sequence, one run, no repeats. The 239 revisit queries are not independent: consecutive frames in the same revisit give nearly the same result. The "queries in between" are excluded from the counts, which favours every vocabulary a little. Read the table as orders of magnitude.{{< /sidenote >}}

## 3. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/map/keyframe_database.hpp and .cpp; the database is in src/map, not src/bow. -->

The inverted file is `KeyFrameDatabase` in `src/map/keyframe_database.hpp` and `.cpp`. It lives in the `map` module (the `Map` owns it, so it is protected by the map's mutex and is updated when a keyframe is erased), not in `src/bow`, which only has the vocabulary. The index is a hash map from word to the keyframes that contain it; `BowVector` and `FeatureVector` are the plain types of the bag-of-words module:

{{< code file="slam/post07/cpp/keyframe_database_excerpt.cpp" region="types" title="The types (bow_types.hpp, keyframe_database.hpp)" >}}

{{< code file="slam/post07/cpp/keyframe_database_excerpt.cpp" region="add" title="Adding a keyframe (keyframe_database.cpp)" >}}

The query has the two steps of our Python (the 0.8 filter and the score). Our C++ follows the original in what comes next: each scored keyframe is grouped with its best covisible neighbours, groups are ranked by the sum of their scores, and only groups above 0.75 of the best are kept. That grouping needs the covisibility graph of a real map, so we leave it to posts 09 and 10, where the same query serves relocalization and loop closing.

{{< code file="slam/post07/cpp/keyframe_database_excerpt.cpp" region="detect" title="Steps 1 and 2 of the query (keyframe_database.cpp)" >}}

The C++ repo has nine tests of `KeyFrameDatabase` and, for the use in post 09, a real run: on V1_01_easy with the vocabulary, after dropping 30 frames, relocalization recovers at the first real frame (project notes, one run). We did not run the C++ database on the evaluation of this post.

## 4. Common Bugs

* **Querying the last seconds.** The frames of the last second always share most words with the query. Exclude them (we use 10 s); ORB-SLAM2 excludes the keyframes connected to the query in the covisibility graph.
* **A "same place" test that is too strict.** A frame 0.55 m from the query is the same view. If the ground truth cut is sharp, the best candidates look wrong. Leave a grey zone.
* **Scoring the whole database.** It works for 100 keyframes and not for 10,000. Count shared words first, filter, then score.
* **A fixed score threshold copied from a paper or another vocabulary.** The numbers above differ by a factor of 7 between vocabularies.
* **Not removing a keyframe from the lists** when the map culls it. The database then returns a keyframe that is gone.

## Key Takeaways

* The **inverted file** maps each word to the images that contain it. A query counts shared words, keeps the images above 0.8 times the best count, and scores only those: 4 of 127 images for ORBvoc on our database.
* On V1_01_easy, the best candidate of a query is near the query for 90 % of the revisits with ORBvoc or a 9,991-word tree, and 95 % with a 97,836-word tree trained partly in the same room; vocabularies of 100 and 1,000 words reach 50 % and 79 %.
* Accepting only high scores trades recall for precision: with ORBvoc, a recall of 0.62 at a precision of 0.9, 0.43 at 0.95. The threshold that does it (0.024) is specific to the vocabulary, which is why ORB-SLAM2 uses relative thresholds.
* A candidate is only "near". Whether it can be matched with the new image, key point by key point, is the topic of [post 07d](../post07d-bag-of-words-direct-index-and-limits/).

{{< quiz >}}
- q: 'A query image shares at least one word with all 127 images of the database. Why does the database score only 4 of them with ORBvoc?'
  options:
    - 'Because the other images are too old.'
    - 'It keeps only the images that share more than 0.8 times the largest shared-word count; the others cannot score high, so their score is never computed.'
    - 'Because the inverted file is limited to 4 results.'
  answer: 1
  explain: 'This pre-filter is what makes a query cheap in a large database: counting shared words reads only the lists of the query words, and scoring happens only for the survivors.'
- q: 'We first marked a candidate right only if it was within 0.5 m of the query, and the best "errors" were at 0.50 to 0.59 m with the same view. What did we change, and why?'
  options:
    - 'We lowered the vocabulary size.'
    - 'We left a grey zone: a candidate within 1 m and 60 degrees counts as right, and queries with candidates only in the grey zone are left out of the counts. A hard cut makes the same view at 0.55 m look like an error.'
    - 'We removed those frames from the test.'
  answer: 1
  explain: 'The score sees a view, not a metric distance. A sharp cut in the ground truth turns small differences into errors, which would distort every number of the table.'
- q: 'To get a precision of 0.9, the score threshold is 0.024 for ORBvoc and 0.167 for our 9,991-word tree. What does that tell us?'
  options:
    - 'That ORBvoc is worse.'
    - 'That a fixed threshold cannot be copied between vocabularies (or scenes): the scale of the score depends on the number of words and the data.'
    - 'That the ground truth is wrong for ORBvoc.'
  answer: 1
  explain: 'A larger vocabulary shares fewer words by chance, so all scores are smaller. ORB-SLAM2 therefore compares the score with the scores of the query against its own neighbours, not with a constant.'
{{< /quiz >}}

**Previous:** [Post 07b: Bag of Words, tf-idf and the Score](../post07b-bag-of-words-tf-idf-and-score/)

**Next:** [Post 07d: Bag of Words, the Direct Index and What It Cannot Do](../post07d-bag-of-words-direct-index-and-limits/)
