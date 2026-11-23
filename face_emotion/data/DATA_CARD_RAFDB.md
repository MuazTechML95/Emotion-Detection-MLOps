# Data card — RAF-DB (face emotion dataset, included in this package)

## What it is

RAF-DB: Real-world Affective Faces Database
(Li & Deng, CVPR 2017). Internet face photos with
crowd-sourced emotion labels (about 40 annotators
per image). This package contains the basic
single-label part only:

- 15,339 colour images, 100x100, aligned face crops
- Official split: 12,271 train + 3,068 test
- 7 emotions, one label per image

Folder layout (matches face_emotion/train_face.py):

```
rafdb/
├── train/{angry,disgust,fear,happy,sad,surprise,neutral}/
└── test/{angry,disgust,fear,happy,sad,surprise,neutral}/
```

## Label counts (verified in this package, 2026-11-22)

| Emotion  | Train | Test | Total |
|----------|------:|-----:|------:|
| surprise | 1,290 |  329 | 1,619 |
| fear     |   281 |   74 |   355 |
| disgust  |   717 |  160 |   877 |
| happy    | 4,772 |1,185 | 5,957 |
| sad      | 1,982 |  478 | 2,460 |
| angry    |   705 |  162 |   867 |
| neutral  | 2,524 |  680 | 3,204 |
| **Total**|12,271 |3,068 |15,339 |

These counts match the published RAF-DB partition
exactly. Note the imbalance: happy is the largest
class, fear the smallest by far (355 images). Expect
the trained model to be weakest on fear and disgust.

## Original RAF-DB label coding (for reference)

1 surprise, 2 fear, 3 disgust, 4 happiness, 5 sadness,
6 anger, 7 neutral. The folders here use emotion names,
and train_face.py maps them to the project label order
(0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise,
6 neutral).

## Source and licence note

Canonical source: Kaggle "raf-db-dataset" by shuvoalok
(https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset),
downloaded here via its public Hugging Face mirror
(elipaluma/RAF-DB_Kaggle) on 2026-11-22 and verified
against the published counts above.
RAF-DB is released for research/education use by its
authors; this project uses it for a student project.
Do not redistribute it commercially.
