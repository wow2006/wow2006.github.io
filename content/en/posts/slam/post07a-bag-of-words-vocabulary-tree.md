---
title: "Post 07a: Bag of Words, Visual Words and the Vocabulary Tree"
date: 2026-12-16T14:10:00+03:00
weight: 30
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

In posts 04 to 06 we looked at what is in the current frame and how it moved from the last one. That is enough to follow the camera for a few seconds, but it forgets everything else. Tracking from the last frame drifted 38.9 mm over 60 steps in [post 06c](../post06c-tracking-ground-truth-and-keyframes/), and nothing in it can notice that the camera is back at a place it saw a minute ago.

ORB-SLAM2 needs that ability in two situations. When tracking is **lost** (motion blur, a hand in front of the lens), it must find where it is on the map: **relocalization**, post 09. When the camera **comes back** to a place it has already mapped, it must notice, so that the drift can be removed: **loop closing**, post 10. Both start with the same question: among thousands of old images, which ones show what I see now?

ORB-SLAM2 answers it with a **bag of words**, a technique from text search, in four posts: 07a (this one) builds the vocabulary of visual words; [07b](../post07b-bag-of-words-tf-idf-and-score/) turns the words of an image into one vector and scores two vectors; 07c searches a database with it, measured on EuRoC; 07d matches keypoints with it, and lists what it cannot do.

## What We Will Learn

* Why we cannot compare images descriptor by descriptor, and what a **visual word** is.
* How **k-means** works for binary descriptors: the centre of a cluster is a bitwise majority vote.
* How a **vocabulary tree** with branching factor \(k\) and \(L\) levels gives \(k^L\) words for \(k \times L\) comparisons. ORB-SLAM2 ships one with \(k = 10\), \(L = 6\) and 971,814 words.
* A real measurement: a correctly matched point falls in the same word in two views only 17 % of the time.

---

## 1. Why Place Recognition Needs a Fingerprint

An image gives us about 1,200 ORB descriptors (post 04b), each 256 bits. To compare two images directly, we would match their descriptors: for each of the 1,188 descriptors of one frame (the average in our test sequence), find the closest among the 1,188 of the other. That is 1,188 × 1,188 ≈ 1.4 million Hamming distances for **one pair**. A map with 1,000 keyframes would need 1.4 billion for one query.

What we want instead is a **fingerprint**: a small description of a whole image, such that two images of the same place have similar fingerprints, and such that finding the most similar fingerprints in a big collection is fast. Text search engines do this with documents, and we borrow their idea.

## 2. The Idea: Visual Words

Describe a book not by its sentences, but by a count of its words: "ship" 12 times, "whale" 40 times, "the" 3,000 times. Two books about whaling have similar counts, and a book about cooking has very different ones. You never read a sentence, and the order of the words does not matter, so this is called a **bag of words**.

An image has no words, but it has descriptors, and descriptors that look alike are, in a sense, the same word. We make this precise: a **visual word** is a region of descriptor space, represented by one descriptor, its centre. A descriptor belongs to the word with the closest centre (in Hamming distance). The list of all centres is the **vocabulary**. An image is then described by how many of its descriptors fall into each word: a histogram.

<img src="/images/slam/post07/word_patches.png" alt="Six rows of fourteen small grey image patches. Each row is one visual word. The patches of a row share a local structure: a diagonal dark-to-light edge in the first row, a dark corner at the top left in the second, a vertical dark band in the third, and so on, but they come from different objects" class="center">

*Image patches around keypoints whose descriptors fall into the same word, six words of the vocabulary we train in section 3 (one row each, 14 random patches per word). A patch is turned by the keypoint angle, as the descriptor sees it. The patches of a word share a kind of local structure (an edge at the same angle, a corner of the same brightness), not an object.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0, every 30th frame. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified, patches cropped, rotated and scaled.</small>

The words are not "chair" or "door"; they are cells of descriptor space that the training data happened to fill. Where do the centres come from?

## 3. Training a Vocabulary

### K-means for bits

The centres come from **clustering**: take many descriptors, and group them so that descriptors in a group are close to each other. The classic method is **k-means**: pick \(k\) centres, give each descriptor to its closest centre, move each centre to the mean of its descriptors, and repeat until nothing changes.

For binary descriptors we change two things. The distance is the **Hamming distance** (post 04b). And the "mean" of a group of bit strings is not a bit string, so we use a **bitwise majority vote**: bit \(i\) of the centre is 1 if at least half of the members have bit \(i\) set. Take three 4-bit descriptors 1100, 1010 and 1001: the first bit is 1 in all three, each other bit in one of three, so the centre is 1000, at Hamming distance 1 from each member, the smallest total distance possible.

The first centre is a random descriptor; each next one is drawn at random with a probability that grows with its distance to the centres chosen so far (**k-means++** seeding), so the starting centres are spread out.{{< sidenote >}}K-means++ draws with probability proportional to the *squared* distance, and the comment in DBoW2's `initiateClustersKMpp` says so, but its code uses the distance itself, and our Python follows the code. DBoW2 also repeats the loop until no descriptor changes group; ours stops after at most 10 rounds.{{< /sidenote >}}

{{< code file="slam/post07/bow.py" region="cluster" title="K-means for binary descriptors" >}}

### A tree, because a million centres are too many

We want about a million words, so that words are specific. One k-means with a million centres is too slow to train, and would cost a million Hamming distances per descriptor to use. So the vocabulary is a **tree**: cluster all the training descriptors into \(k\) groups; then cluster each group into \(k\) groups; and so on for \(L\) levels. The leaves are the words: up to \(k^L\). To find the word of a descriptor, start at the root and go down: at each level, compare with the \(k\) centres of the current node and take the closest child. That is only \(k \times L\) comparisons.

<img src="/images/slam/post07/vocab_tree.png" alt="A tree with a root, three children, nine grandchildren and 27 leaves. One path from the root to a leaf is highlighted in orange, with the text that at every level the descriptor is compared with 3 centres" class="center">

*A tiny tree, \(k = 3\) and \(L = 3\): 27 words, but a descriptor needs only \(3 \times 3 = 9\) comparisons to find its word. For \(k = 10\) and \(L = 6\) it is 60 comparisons instead of a million.*

{{< code file="slam/post07/bow.py" region="train" title="Training the tree: k clusters, then k inside each" >}}

{{< code file="slam/post07/bow.py" region="descend" title="A descriptor goes down the tree" >}}

### Our own small vocabulary

`train_vocabulary.py` trains one on the ORB descriptors (extractor of post 04) of every 10th frame of V1_02_medium, V1_03_difficult, V2_01_easy and V2_02_medium. We test on V1_01_easy, which is not in the training set. (V1_02 and V1_03 are filmed in the same room as V1_01; V2_01 and V2_02 in a second room that shares some of its scenery. Post 07c comes back to that.)

```text
training set: 849 images, 1002166 descriptors (1180 per image)
  level 1: 1002166 descriptors into 10 clusters
vocabulary: k = 10, 4 levels -> 9991 words (10000 possible), 11100 nodes, trained in 17 s
descriptors per word: median 85, max 822, words never used: 12
idf weight of a word: min 0.00, median 2.44, max 6.74; words with weight 0: 12
different words per training image: median 989
```

With \(k = 10\) and \(L = 4\) we get 9,991 words (a few groups were too small to split into 10). The idf weights come in post 07b. We also trained trees of 2, 3 and 5 levels (100, 1,000 and 97,836 words) to see what the size changes.

### The vocabulary of ORB-SLAM2

ORB-SLAM2 does not train; it loads `ORBvoc.txt`, a vocabulary trained offline. The ORB-SLAM paper says it "is created offline with the ORB descriptors extracted from a large set of images", general enough for different environments. The file has a header line `k L scoring weighting`, then one line per node: the parent, a leaf flag, the 32 descriptor bytes and a weight. `orbvoc_stats.py` reads it into the same `Vocabulary` class:

```text
header: k = 10, L = 6, scoring = 0 (0 = L1 norm), weighting = 0 (0 = tf-idf); loaded in 6 s
1082072 nodes (without the root), 971814 words (leaves); k^L = 1000000
leaves per depth: {4: 1, 5: 819, 6: 970994}
children per inner node: min 2, max 10
idf weight of a word: min 0.00, median 8.09, max 9.70; words with weight 0: 90608; weight of inner nodes: 0.00
```

The header `10 6 0 0` is \(k = 10\), \(L = 6\), and two DBoW2 enum values that post 07b explains: `ScoringType` 0 is `L1_NORM` and `WeightingType` 0 is `TF_IDF`. The tree has 971,814 words, not 10⁶, because a cluster with few members gives fewer than \(k\) children. 90,608 words (9 %) have weight 0, and the transform skips such words, as DBoW2 does. We did not check why the file has them; our own vocabulary has the same for words that no training image reached.

### Words are fuzzy

Is the same physical point put in the same word in two views? We take the matches that pass the ratio test and lie near the epipolar line computed from the ground-truth poses (post 07d shows the matching and the check) for frames 0.1 s and 1 s apart, and ask at which depth of the tree the two descriptors are still in the same node.

```text
=== ORBvoc: k = 10, 6 levels ===
  0.1 s apart, 45165 good matches: still in the same node at depth 1: 82 %, 2: 62 %, 3: 46 %, 4: 32 %, 5: 23 %, 6: 17 %
  1.0 s apart, 10358 good matches: still in the same node at depth 1: 78 %, 2: 56 %, 3: 38 %, 4: 25 %, 5: 16 %, 6: 11 %
```

Depth 6 is the word. Even between **consecutive frames**, a point that is correctly matched lands in the same word only 17 % of the time, and 11 % after one second. Its descriptor changes a little with noise and viewpoint (post 04b), and a descriptor near the border of a cell falls on the other side. So two views of one place do not share most of their words; they share *more* words than two different places. That is all the next posts use.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/bow/vocabulary.cpp. -->

Our C++ `Vocabulary` (`src/bow/vocabulary.hpp` and `vocabulary.cpp`) **loads** a vocabulary; it does not train one. It reads the text format of `ORBvoc.txt` and a binary copy of the same content, made by the tool `vocab_convert`. For the real file it reads 971,814 words, as our Python does. The project notes record about 1.75 s to load the text file and 0.14 s the binary one (a debug build, so a rough figure). Training is done once, offline, by DBoW2; the training code of this post exists only in Python.

The descent of one descriptor is the loop of section 3, on arrays: the children of a node are a contiguous range of `childIds`, and the first child wins a tie.

{{< code file="slam/post07/cpp/vocabulary_excerpt.cpp" region="lookup" title="One descriptor goes down the tree (vocabulary.cpp)" >}}

The C++ tests check, with a tiny tree, that the text and the binary format give the same vocabulary, and, with the real `ORBvoc.txt`, the numbers above (1,082,073 nodes with the root, 971,814 words). We have not compared the words of a real frame between the C++ and the Python code.

## 5. Common Bugs

* **The mean instead of the majority.** The average of bits is a fraction, not a bit. Round it (that is the majority vote), or the centres are not descriptors and the Hamming distance to them means nothing.
* **Training on the test data.** A vocabulary trained on the sequence we test makes the results look better than they are. Train on other sequences, and say how close they are.

## Key Takeaways

* Comparing two images descriptor by descriptor costs about 1.4 million Hamming distances. A **bag of words** replaces it by the histogram of the **visual words** of the image; a word is a cell of descriptor space with one descriptor as its centre.
* **K-means for bits** uses the Hamming distance and the bitwise majority vote as the centre. A **vocabulary tree** (\(k\) children, \(L\) levels) gives up to \(k^L\) words for \(k \times L\) comparisons: 60 instead of a million for ORB-SLAM2's `ORBvoc.txt` (\(k = 10\), \(L = 6\), 971,814 words).
* Words are fuzzy: a correctly matched point shares its word between two consecutive frames only 17 % of the time (62 % at depth 2). The fingerprint works through the many words of an image, not any single one. Next: [post 07b](../post07b-bag-of-words-tf-idf-and-score/), weights and the score.

{{< quiz >}}
- q: 'Why is the "mean" of a group of binary descriptors computed as a bitwise majority vote in the vocabulary training?'
  options:
    - 'Because the average of bits is a fraction, not a bit string. The majority (1 if at least half of the members have the bit) gives a descriptor, and it is the closest to the members in total Hamming distance.'
    - 'Because it is faster than the normal mean, and gives exactly the same result.'
    - 'Because the Hamming distance is only defined for majority descriptors.'
  answer: 0
  explain: 'A cluster centre must be a descriptor of the same kind, so that we can compute a Hamming distance to it. Rounding each bit of the average gives the bitwise majority.'
- q: 'A vocabulary tree has k = 10 and L = 6. About how many Hamming distances does one descriptor need to find its word, and how many words can there be?'
  options:
    - '60 comparisons, up to 1,000,000 words.'
    - '1,000,000 comparisons, 60 words.'
    - '10 comparisons, 6 words.'
  answer: 0
  explain: 'At each of the 6 levels, the descriptor is compared with the 10 children of the current node. The leaves are the words: up to 10^6. ORBvoc has 971,814, because some clusters had few members.'
- q: 'On EuRoC, a point correctly matched between two consecutive frames is in the same word of ORBvoc only 17 % of the time. What does that mean for the bag-of-words fingerprint?'
  options:
    - 'The fingerprint cannot work.'
    - 'No single word is reliable, but an image has about a thousand words, so two views of the same place still share more words than two different places.'
    - 'The vocabulary must be retrained for every sequence.'
  answer: 1
  explain: 'The score of the next post adds up the overlap of many words. Individual words are noisy; the sum is not.'
{{< /quiz >}}

**Previous:** [Post 06c: Tracking Against Ground Truth, Keyframes and the Local Map](../post06c-tracking-ground-truth-and-keyframes/)

**Next:** [Post 07b: Bag of Words, tf-idf and the Score](../post07b-bag-of-words-tf-idf-and-score/)
