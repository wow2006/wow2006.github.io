---
title: "Post 07b: Bag of Words, tf-idf and the Score"
date: 2026-12-16T14:20:00+03:00
weight: 18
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

In [post 07a](../post07a-bag-of-words-vocabulary-tree/) we built a vocabulary: a tree that turns a 256-bit ORB descriptor into one of up to a million visual words, with \(k \times L\) comparisons. An image is now a bag of words. This post turns the bag into **one vector** and compares two vectors with one number, the **score**. Then we look at what that number is on a real EuRoC sequence, for vocabularies of 100 to 971,814 words.

## What We Will Learn

* How **tf-idf** weights make rare words count more, and why the vector is divided by its sum.
* Why DBoW2's **L1 score**, \(1 - \frac{1}{2}\|v - w\|_1\), is the overlap of two histograms, and why only the words that two images share matter.
* What the score is on real frames: consecutive frames, a revisit 10 s or more later, a different place, and the same position seen in another direction.
* How the size of the vocabulary changes the numbers.

---

## 1. From Descriptors to One Vector: tf-idf

To describe an image, push each of its descriptors down the tree to a word, and count. But counting alone has a flaw: some words are in almost every image (a plain edge, a blurry blob), and they say little. A word that is rare in the training images says a lot when it appears. The classic fix, from text search, is **tf-idf**:

* **tf** (term frequency): how many descriptors of this image fall into the word. More occurrences, more weight.
* **idf** (inverse document frequency): \(\ln(N / N_w)\), where \(N\) is the number of training images and \(N_w\) the number of them that contain the word. A word in every training image has idf 0; a word in one image in a thousand has \(\ln 1000 = 6.9\).

The weight of a word in an image is tf × idf. In DBoW2 each descriptor adds the idf of its word to that word, which is the same thing. Finally, the weights are divided by their sum, so that they add up to 1 (**L1 norm** 1). The result is a **bag-of-words vector**. It is **sparse**: an image has about 1,000 different words out of 971,814, so we keep only the words that are present, as sorted pairs (word, weight).

{{< code file="slam/post07/bow.py" region="weights" title="idf from the training images, and the vector of one image" >}}

The idf of the words of our small vocabulary goes from 0.00 to 6.74 (median 2.44); in ORBvoc, from 0.00 to 9.70 (median 8.09). With ORBvoc, our frames have 1,188 descriptors and a median of 1,165 *different* words: almost every word is seen once, so in practice the weights are the idf of the words present. With our vocabulary of 9,991 words, it is 1,022 different words. The function also returns the **direct index**, which post 07d uses; ignore it for now.

## 2. The Score: How Much Do the Histograms Overlap?

Two images are similar if their vectors are close. DBoW2 offers several scores; ORB-SLAM2 uses the **L1 score**:

\[
s(v, w) = 1 - \tfrac{1}{2}\,\|v - w\|_1 = 1 - \tfrac{1}{2}\sum_i |v_i - w_i| .
\]

Because \(v\) and \(w\) are non-negative and each sums to 1, this simplifies. For each word, \(|v_i - w_i| = v_i + w_i - 2\min(v_i, w_i)\), so \(\|v - w\|_1 = 2 - 2\sum_i \min(v_i, w_i)\) and

\[
s(v, w) = \sum_i \min(v_i, w_i).
\]

The score is the **overlap of the two histograms**: draw both bar charts on top of each other and add up the part that is under both. It is 1 for identical vectors and 0 for two images with no word in common. It also means that only the words present in **both** images matter, and the DBoW2 code sums only over them.

<img src="/images/slam/post07/score_overlap.png" alt="Top: three grey-scale images, frame A, frame B of the same place seen 32 seconds earlier, and frame C of another place. Bottom: two bar charts over 100 words with the histogram of A in blue and B (left) or C (right) in orange, and the overlap in black. The scores are 0.795 for A against B and 0.753 for A against C" class="center">

*The score as an overlap, with a tiny vocabulary (our tree with 2 levels, 100 words) so that the bars can be read. Left: frame A against frame B, taken 32 s earlier, 0.22 m away, with the same view. Right: A against a frame C in another place. The black part is the score. With 100 words the two scores are close: most of the overlap is by chance. A larger vocabulary pulls them apart (section 3).*

<small>Images: EuRoC MAV dataset, sequence V1_01_easy, cam0, timestamps 1403715379862142976 (A), 1403715348362142976 (B) and 1403715408462142976 (C). M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified.</small>

{{< code file="slam/post07/bow.py" region="score" title="The L1 score as an overlap, and from the definition" >}}

{{< sidenote >}}DBoW2's code writes it as `score += fabs(vi - wi) - fabs(vi) - fabs(wi)` over the common words and returns `-score / 2`. That is \(\sum (|v_i| + |w_i| - |v_i - w_i|)/2 = \sum \min(v_i, w_i)\): the same number. The comment in the source cites Nistér (2006) for \(\|v - w\|_1 = 2 + \sum(|v_i - w_i| - |v_i| - |w_i|)\), valid when both vectors have norm 1. Our Python checks the two forms against each other.{{< /sidenote >}}

## 3. What the Score Looks Like on a Real Sequence

We compute the vector of every frame of V1_01_easy (every second frame: 10 per second, 1,435 frames with a ground-truth pose) and score pairs of frames. The ground truth only says what a pair is. The **same place** is two frames at least 10 s apart, less than 0.5 m apart, with optical axes less than 40 degrees apart. **A different place** is more than 1.5 m apart. **Looking elsewhere** is within 0.5 m but more than 90 degrees apart.

```text
=== ORBvoc: 971814 words ===
different words per frame: median 1165 of 1188 descriptors
score of a pair of frames: median (5th to 95th percentile)
  next frame (0.1 s)                   0.091  (0.055 to 0.169)  [1434 pairs]
  1 s later                            0.030  (0.013 to 0.074)  [1425 pairs]
  5 s later                            0.008  (0.004 to 0.017)  [1385 pairs]
  same place, 10 s or more apart       0.020  (0.005 to 0.059)  [4000 pairs]
  different place                      0.007  (0.003 to 0.012)  [3000 pairs]
  same position, looking elsewhere     0.006  (0.003 to 0.010)  [4000 pairs]
```

What we read from it:

* **Scores are small.** Even two consecutive frames (0.1 s) score only 0.09. This is the fuzziness of post 07a: about a sixth of the correctly matched points share a word, not all. It is also why the number cannot be read as a percentage.
* **The score falls with time:** 0.091, 0.030, 0.008 for 0.1 s, 1 s and 5 s. After 5 s the camera has moved on, and the score is at the level of a different place (0.007).
* **A revisit scores higher than a different place, but the ranges overlap.** Median 0.020 against 0.007, yet the 5th percentile of a revisit (0.005) is below the median of a different place. A single pair of frames cannot decide; post 07c looks at ranks, the best of a whole database.
* **The same position, looking elsewhere, scores like a different place** (0.006). Bag of words recognises what is *in view*, not where the camera is. That is a limit, and also the point: matching the view is what makes the image useful for geometry afterwards.

Does the size of the vocabulary matter? The same measure, for the vocabularies we trained on V1_02, V1_03, V2_01 and V2_02 with 2, 3, 4 and 5 levels, and for ORBvoc (medians):

| Vocabulary | Words | Same place | Different place | Ratio |
|---|---|---|---|---|
| tree, 2 levels | 100 | 0.766 | 0.716 | 1.07 |
| tree, 3 levels | 1,000 | 0.472 | 0.413 | 1.14 |
| tree, 4 levels | 9,991 | 0.160 | 0.111 | 1.44 |
| tree, 5 levels | 97,836 | 0.058 | 0.026 | 2.2 |
| ORBvoc (6 levels) | 971,814 | 0.020 | 0.007 | 2.9 |

A larger vocabulary makes the scores smaller, because fewer words are shared by chance, and makes the *ratio* between the same place and a different place larger. With 100 words nearly everything overlaps; with a million, only descriptors that are really alike share a word. The price is a bigger tree, and a vocabulary that must be trained on a lot of data.

{{< sidenote >}}These are numbers from one sequence (1,435 frames), one extractor (our Python port of post 04) and vocabularies trained on four other sequences, two of which are in the same room as the test (the other two are in a second room that shares some of its scenery). They show how the effects behave. They are not a benchmark of DBoW2.{{< /sidenote >}}

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/bow/vocabulary.cpp. -->

`Vocabulary::transform` turns all descriptors of an image into a `BowVector`, a `std::map` from word to weight (ordered, so the score is deterministic). Like DBoW2, it skips words with weight 0, adds one idf per descriptor, and divides by the sum at the end. It fills the direct index too (post 07d).

{{< code file="slam/post07/cpp/vocabulary_excerpt.cpp" region="transform" title="Descriptors to a BowVector (vocabulary.cpp)" >}}

And the score, in the overlap form of section 2. The comment in the code gives the same derivation:

{{< code file="slam/post07/cpp/vocabulary_excerpt.cpp" region="score" title="The L1 score (vocabulary.cpp)" >}}

The C++ tests check that the score of a vector with itself is 1, also for the real `ORBvoc.txt`. We have not compared the C++ and the Python vector of a real frame number by number.

## 5. Common Bugs

* **No L1 normalization.** Then the score is not in [0, 1], and an image with many descriptors beats one with few. Divide the weights by their sum.
* **Comparing scores of different vocabularies.** 0.02 is a strong match for ORBvoc and nothing for a vocabulary of 100 words. A threshold only makes sense for one vocabulary and one scene.
* **Unsorted sparse vectors.** The score walks both vectors by word id. With unsorted ids, common words are missed.
* **Keeping words that are in every image.** Their idf is 0, so they add nothing, and DBoW2 drops them.
* **Reading the score as a probability.** 0.09 for two consecutive frames is not "9 % sure". It only orders images.

## Key Takeaways

* **tf-idf** gives a word in an image the weight (count) × ln(N / N_w), so rare words count more; dividing by the sum gives a sparse vector of L1 norm 1.
* DBoW2's **L1 score** \(1 - \frac{1}{2}\|v - w\|_1\) equals \(\sum_i \min(v_i, w_i)\): the overlap of two histograms. Only shared words count. It is 1 for the same histogram and 0 for no shared word.
* On EuRoC with ORBvoc, scores are small (0.091 for consecutive frames, 0.030 after 1 s), a revisit scores 0.020 against 0.007 for a different place with overlapping ranges, and the same position seen in another direction scores like another place.
* A larger vocabulary separates the same place from a different one better: the ratio goes from 1.07 (100 words) to 2.9 (971,814 words). Next, in [post 07c](../post07c-bag-of-words-database-and-places/): finding the best image in a database, and how often it is right.

{{< quiz >}}
- q: 'Two L1-normalized bag-of-words vectors have no word in common. What is their DBoW2 L1 score, and why?'
  options:
    - '0.5, because that is the middle of the range.'
    - '1, because both vectors sum to 1.'
    - '0: the score is the sum of min(v_i, w_i) over the words, and for words that are in only one vector the minimum is 0.'
  answer: 2
  explain: 'The score 1 - 0.5 |v - w|_1 equals the overlap of the two histograms. Without a shared word there is no overlap.'
- q: 'A word appears in every training image. What is its idf, and what happens to it in the vector of an image?'
  options:
    - 'idf = ln(N / N) = 0, so its weight is 0; DBoW2 leaves such words out of the vector.'
    - 'idf = 1, so it counts like any other word.'
    - 'idf is very large, because the word is so common.'
  answer: 0
  explain: 'idf = ln(N / N_w) is large for rare words and 0 for a word that is in all N images.'
- q: 'The score of two consecutive frames with ORBvoc is about 0.09. Why is that not a sign that something is wrong?'
  options:
    - 'It is a bug in the score; consecutive frames should score 1.'
    - 'Words are fuzzy: only a fraction of the matched points share a word between two frames, and with a million words the overlap is small. Only the ordering of scores is meaningful, and the same place still scores higher than a different one.'
    - 'Because tf-idf lowers all scores by a constant factor.'
  answer: 1
  explain: 'A score of 1 would need the same histogram. With a million words and noisy descriptors, even consecutive frames overlap by about a tenth, and a different place by less than a hundredth.'
{{< /quiz >}}

**Previous:** [Post 07a: Bag of Words, Visual Words and the Vocabulary Tree](../post07a-bag-of-words-vocabulary-tree/)

**Next:** [Post 07c: Bag of Words, the Database and Recognising Places](../post07c-bag-of-words-database-and-places/)
