# Front matter for the MDPI submission form

Exported from `manuscript.tex` by `build_docx.py`. Paste each block into the matching field of the submission system.

## Title

Deep Learning-Based Individual Recognition of Beef Cattle from UAV Images for Smart Livestock Monitoring

## Simple Summary (164 words)

Farmers who keep large beef herds need to know which animal is which, so that growth, feeding and health can be followed for every individual. Ear tags and manual checks require handling and labour. A small drone can photograph the herd from above, and the colour pattern on each animal's back is a natural identifier. In this study, we used photographs of 96 Simmental beef cattle that were published openly by other researchers. A computer program first found each animal in the image and, in one version, removed the background around its back. Three artificial-intelligence models then learned to recognise individuals. To make the test fair, the animals used for testing were never seen during training. Removing the background helped all three models, and the best model recognised the test animals in nearly all cases. Because only one herd and a small number of test animals were studied, the method must still be tested on other farms before it can be used in practice.

## Abstract (194 words)

Individual identification of beef cattle without handling would support growth and health monitoring in large herds. Images from uncrewed aerial vehicles (UAVs) show the dorsal coat pattern, but variable illumination, occlusion and the visual similarity of herd mates make recognition difficult. This study evaluated deep learning pipelines for UAV-based individual recognition on a public Zenodo archive of 96 Simmental beef cattle. A YOLO detector localised each animal, and the crop was either masked with the Segment Anything Model (SAM) or kept as a plain bounding box. Three embedding networks, namely a compact convolutional network (YOLO-ReID), a pruned Vision Transformer and a ResNet-50 that follows Wang et al., were trained with the same ArcFace loss under an identity-disjoint split of 64, 16 and 16 animals. With SAM-masked crops, accuracy was 0.847, 0.862 and 0.995, respectively; with box crops, it was 0.806, 0.828 and 0.835. SAM masking improved all four reported metrics for every network, and the largest accuracy gain (0.160) was observed for ResNet-50. These results come from one herd, one data split and 16 test animals, so they indicate feasibility rather than field readiness. Validation on other farms and on-board deployment tests are required.

## Keywords

cattle individual recognition; UAV; deep learning; smart livestock; precision livestock farming; metric learning; ArcFace; Segment Anything Model; Vision Transformer
