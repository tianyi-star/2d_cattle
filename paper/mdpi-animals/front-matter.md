# Front matter for the Animals manuscript

Source: `manuscript.tex`. Word counts were taken after stripping LaTeX markup.

## Simple Summary

Farmers who keep beef cattle in large groups need to know which animal is which if they want to follow growth and health without catching the herd. Markings on the back can be photographed from a small uncrewed aircraft. This study uses photographs of ninety-six male beef cattle that other researchers have already placed in a public archive. It sets out three computer methods that learn those markings, and it keeps each animal entirely inside the teaching group or entirely inside the test group. The accuracy numbers used here are the ones in the project's public results table. The third method, on the cleaned back photographs, has the highest accuracy. The table does not include pictures of the mistakes.

Word count: 119. No citations. No unexplained abbreviations.

## Abstract

Recognising one beef animal in an aerial photograph would reduce the handling needed to follow growth and health. Coat pattern on the back is a cue that can be collected by an uncrewed aircraft, but animals, light and occlusion change from frame to frame, and near-duplicate frames can make a test look easier than it is. This study specifies a comparison of three embedding networks on the public aerial photographs of 96 male Simmental cattle archived on Zenodo. The networks share one additive angular-margin loss, and no animal is placed in more than one of the training, validation and test sets. Accuracy is the Accuracy column of results/metrics.md. On the masked crop it is 0.847, 0.862 and 0.995 for the convolutional trunk, the pruned vision transformer and the residual network. On the box crop it is 0.806, 0.828 and 0.835. The directory contains no precision, F1 score, confusion matrix, precision–recall curve or statistical test.

Word count: 156 (limit 200).

## Keywords

cattle individual recognition; computer vision; deep learning; UAV; smart livestock; metric learning; ArcFace

Count: 7.
