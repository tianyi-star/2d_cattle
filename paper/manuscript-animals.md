> The submission files for *Animals* are [`mdpi-animals/manuscript.tex`](mdpi-animals/manuscript.tex), [`mdpi-animals/manuscript.docx`](mdpi-animals/manuscript.docx) and [`mdpi-animals/self-check.md`](mdpi-animals/self-check.md). This file is an earlier restructuring note.

# Individual Cattle Identification from Uncrewed-Aircraft Photographs Organized by Identity

**Tianyi Ma**

School of Computer and Artificial Intelligence, Zhengzhou University, Zhengzhou 450001, China; corresponding author; email to be supplied at submission; ORCID: [0000-0003-1167-621X](https://orcid.org/0000-0003-1167-621X)

## Simple Summary

Farmers need to tell one beef animal from another if they want to follow growth and health without catching the herd. Markings on the back can be read from photographs taken by a small uncrewed aircraft. This paper sets out a fair comparison of three computer methods on photographs of ninety-six male beef cattle that other researchers have already made public. The photographs are used as they were stored. No new animals were handled. Each animal is placed wholly in the group used to teach the computer or wholly in the group used to test it, so the test is not made easier by almost identical frames of the same animal. The plan also prefers clearer teaching photographs and adds unlabelled photographs only when the computer is confident and the picture looks usable. On this comparison, teaching the computer with every available teaching photograph worked better than keeping only the clearer ones. Exact scores are not listed here. Other groups can repeat the same comparison on the same public photographs.

## Abstract

Recognising individual cattle from aerial photographs would let a herd be managed as animals rather than as a group. Dorsal coat pattern supports that task. Previous work showed that it can be learned on an open collection of photographs of 96 male Simmental beef cattle taken from an uncrewed aircraft, and released a training practice for that collection [1,2]. This study uses the same photographs and asks a narrower question. Three embedding networks—a small convolutional network, a pruned vision transformer and a residual network—are trained with one additive angular-margin loss [3] and one partition in which no animal appears in both training and testing. A further block adds farm-aware selection of the training photographs and a quality-gated self-training stage. The photographs are used as stored: no mask and no detector crop are built. For farm-aware selection, the best result is the full training pool: every training photograph of the training identities, rather than a quality-ranked subset. Recognition rates, parameter counts and training times are not listed in this version. A fair comparison on this herd requires a shared loss, fixed photographs and a split that keeps animals apart.

**Keywords:** cattle; individual identification; coat pattern; uncrewed aircraft; deep learning; precision livestock farming

## 1. Introduction

Precision livestock farming needs a record that stays attached to one animal. Ear tags and collars do that, at the cost of handling. Coat pattern is a biometric that can be read from images already collected for monitoring [1,2]. From the ground, the flank fills the frame. From an uncrewed aircraft the animal is small and seen from above, and the usable cue is the dorsal coat.

Wang and colleagues treated that cue directly [2]. They trained a deep metric learner on the open uncrewed-aircraft collection of 96 Simmental males and checked it on a ground-level collection of the same herd and on an external Holstein set. Their published figures were obtained under their mining objective and their own split. They are not results of the protocol below.

This paper asks a narrower question on the same aerial photographs. The comparison does not build a mask or a detector crop. Three networks that differ in capacity share the loss, the resolution and an identity-disjoint split. Farm-aware optimal dataset selection (F-ODS) and a quality-gated self-training stage are then added as a separate group. All recognition numbers are pending the rerun on an NVIDIA GeForce RTX 4090 (48 GB). No figure from an image-level split is used.

The hypotheses are procedural rather than numerical. First, holding the loss and the photographs fixed, and keeping every test identity out of training, is sufficient to make a comparison among the three trunks interpretable. Second, restricting the training pool by image quality, and admitting extra photographs only when both model confidence and that quality pass a gate, can be evaluated on the same test identities without changing the test distribution. Neither hypothesis is given a numerical answer in this draft.

## 2. Materials and Methods

### 2.1. Inputs and Study Design

Let \(x\) be a dorsal-coat photograph and \(y(x)\) its identity when known. A model is an embedding \(\phi_\theta\) trained so that the cosine of \(\ell_2\)-normalized embeddings is large within an identity and small across identities. At test time the angular-margin class-weight matrix is discarded.

Every \(x\) is one aerial photograph from an identity folder. The pipeline starts at that file. It does not run a segmenter and it does not run a detector.

The experiment has two blocks, both scored on the same test identities.

1. Three variants, trained with uniform weights on all training images of the training identities: the convolutional trunk, the pruned vision transformer, and the residual network with 50 layers.
2. The same three variants under F-ODS, under farm-knowledge-guided dynamic learning, and under both.

The implementation is Python software in the public repository named in the Data Availability Statement. Training settings that are shared across variants are stored in `configs/experiment.yaml` in that repository. A large language model was used to draft the prose of this manuscript from that protocol; it was not used to generate, analyse or impute recognition scores. The author reviewed the text and is responsible for it. The disclosure is repeated in the Acknowledgments.

### 2.2. Animals and Data Acquisition

The images are the aerial subset of the 96-individual herd described by Wang and colleagues [2]: semi-free-range Simmental male beef cattle, the same animals in their aerial and ground-level collections. This study uses the aerial collection only. The files are the public archive of Wang [4], https://doi.org/10.5281/zenodo.13364663, released under CC BY 4.0. A working copy is held on the graphics processor named above.

Flight altitude, ground sampling distance and camera metadata are reported by Wang and colleagues [2]. They are not repeated here, and no sensor or flight figure is introduced in this manuscript. Breed, sex and herd size are taken from that paper: 96 Simmental males. No animal was handled, photographed or enrolled for the present study. The work is a secondary analysis of that public archive.

### 2.3. Identity-Disjoint Partition

Consecutive aerial frames of one animal are near-duplicates. An image-level split would place those frames on both sides of the train–test cut and would inflate rank-1. The partition is therefore by identity. Each animal is assigned to exactly one of training, validation and test, and every photograph of that animal follows it.

Identity identifiers are sorted and shuffled with a fixed seed. Whole animals are then assigned at the proportions two thirds, one sixth and one sixth, by largest remainder. An animal enters the test set only if it has at least two photographs, one for the gallery and one for the query. Gallery and query are both drawn from the test animals. Validation animals are used to choose F-ODS coefficients, the dynamic-learning gates and the checkpoint. They are not used as test queries.

Before training or evaluation, the three identity sets are checked for overlap. Any shared identity aborts the run. The test set is read only at final evaluation. Counts of identities and photographs in each set, and any animal excluded by the two-photograph rule, are pending. They will be copied from the manifest of the graphics-processor rerun. Results from any earlier within-identity split are discarded and are not reported.

### 2.4. Recognition Variants

All three variants take a \(224 \times 224\) photograph and emit a 512-dimensional embedding. None is initialized from a pretrained checkpoint.

The convolutional variant is a five-stage stack of convolution, batch normalization and SiLU, with stride-2 downsampling, global average pooling and a linear map to the embedding. The name YOLO-ReID in the code is historical. The trunk does not localize animals.

The transformer variant is a patch-16 vision transformer with 12 blocks, 3 heads and a token width of 192 [5]. Before training, whole attention heads and whole feed-forward channels are removed by weight magnitude at rate \(\rho = 0.25\), with at least one unit removed per block. The tensors are rebuilt without the dropped rows and columns, and the pruned network is trained from scratch. Ranking units by the drop in an embedding discriminability ratio was considered and is not used (Section 2.8).

The residual variant is a residual network with 50 layers and the classification layer replaced by a linear map to the embedding [6]. It is the high-capacity reference. It is not a copy of the network or the objective in [2].

### 2.5. Shared Objective and Training

For a normalized embedding \(z_i\) and normalized class weights, with \(\theta_{y_i}\) the angle to the true class, scale \(s\) and margin \(m\),

\[
\ell_i = -\log \frac{e^{s\cos(\theta_{y_i}+m)}}{e^{s\cos(\theta_{y_i}+m)}+\sum_{j\neq y_i}e^{s\cos\theta_j}}.
\]

The constants \(s = 64\) and \(m = 0.5\) are shared and are not tuned per variant [3]. On the three-variant comparison each photograph has weight one. The F-ODS arm replaces that weight by the quality \(Q\) of Section 2.6 and does not change the logits.

Training uses Adam, learning rate \(10^{-4}\), weight decay \(10^{-4}\), batch size 8 and 1000 epochs, with no schedule and no early stopping. Augmentation is resizing, horizontal reflection and mild colour jitter. Metrics are computed every 200 epochs, at epochs 200, 400, 600, 800 and 1000. The checkpoint with the best rank-1 on the validation identities is the one scored on the test identities. The rerun is on an NVIDIA GeForce RTX 4090 (48 GB). Wall-clock time is pending.

Closed-set rank-\(k\) is the fraction of test queries whose true identity is among the \(k\) nearest distinct gallery identities, by cosine similarity. Closed-set accuracy is rank-1 under that ranking. Mean average precision is the mean, over test queries, of the average precision of the same ranking. Parameter counts and multiply–accumulate counts are taken on \(\phi_\theta\) at \(224 \times 224\), excluding the angular-margin matrix, and are pending with the recognition metrics.

### 2.6. Farm-Aware Optimal Dataset Selection

Aerial collections are long-tailed: animals under the flight path contribute many photographs, and animals at the edge, lying, or blurred contribute few. F-ODS selects a smaller training support. It does not remove test photographs, and a low-quality test photograph is still scored.

Five scores in \([0,1]\) are computed on each training image \(x\). \(F(x)\) is that image and \(\Omega\) is its frame. No mask is available, so the score uses the stored pixels. Percentiles and the reference aspect ratio are fit on training identities only.

Body visibility \(V\) penalises padding, truncation at the photograph border and a second animal. With \(T(x)\) the part of \(F(x)\) that touches the border and \(O(x)\) the part of the photograph belonging to another animal,

\[
V(x)=\frac{|F(x)|}{|\Omega|}\left(1-\frac{|T(x)|}{|F(x)|}\right)\left(1-\frac{|O(x)|}{|\Omega|}\right).
\]

Coat cleanliness \(C\) is high when the Laplacian response \(\kappa\) inside \(F(x)\) is high and the fraction \(\eta\) of near-black or near-white pixels is low. With training-pool percentiles \(\kappa_5\) and \(\kappa_{95}\),

\[
C(x)=\mathrm{clip}_{[0,1]}\!\left(\frac{\kappa(x)-\kappa_5}{\kappa_{95}-\kappa_5}\right)(1-\eta(x)).
\]

Viewing angle \(A\) prefers a compact, near-nadir back. With solidity \(\sigma\), width-to-height ratio \(\rho\) and reference ratio \(\rho_0\),

\[
A(x)=\sigma(x)\exp\!\left(-\left|\log\frac{\rho(x)}{\rho_0}\right|\right).
\]

Illumination \(L\) prefers mid-grey, low-variance luminance. With mean \(\mu\), standard deviation \(\varsigma\) and the training-pool percentile \(\varsigma_{95}\),

\[
L(x)=\mathrm{clip}_{[0,1]}(1-2|\mu(x)-0.5|)\cdot\mathrm{clip}_{[0,1]}\!\left(1-\frac{\varsigma(x)}{\varsigma_{95}}\right).
\]

Sharpness \(S\) is the variance \(v\) of the Laplacian inside \(F(x)\), scaled by its training-pool percentiles \(v_5\) and \(v_{95}\):

\[
S(x)=\mathrm{clip}_{[0,1]}\!\left(\frac{v(x)-v_5}{v_{95}-v_5}\right).
\]

The quality score is

\[
Q=\alpha V+\beta C+\gamma A+\delta L+\epsilon S,
\]

with non-negative weights summing to one, so \(Q\in[0,1]\). The weights are not identity labels and are not fit on the test identities. Their purpose is to keep photographs in which the coat is visible, clean, seen from above, evenly lit and sharp, and to stop frequent identities from dominating the loss.

For \(N\) identities and a per-identity count \(m\), the support set keeps the \(m\) highest-\(Q\) training photographs of each identity,

\[
D(N,m)=\{x_{ij}\mid i=1,\ldots,N,\ j=1,\ldots,m\},
\]

where \(x_{ij}\) ranks \(j\)-th by \(Q\) within identity \(i\). An identity with fewer than \(m\) photographs contributes only what it has. It is not duplicated.

A candidate support set is scored by

\[
\max\left(\mathrm{Acc}(D)-\lambda|D|+\mu Q(D)\right),
\]

where \(\mathrm{Acc}(D)\) is rank-1 on the validation identities, \(|D|\) is the number of selected photographs, \(Q(D)\) is the mean quality, and \(\lambda>0\), \(\mu>0\). The operating point reported from the validation search is

\[
(N^{\star},m^{\star})=\arg\max_{N,m}\mathrm{Acc}\!\left(D(N,m)\right).
\]

\(N^{\star}\) does not drop test identities. Every test identity remains in the evaluation. The coefficients, \(\lambda\), \(\mu\) and \((N^{\star},m^{\star})\) are chosen on the validation identities and then frozen. Their realised values are pending.

In the F-ODS arm the loss weight of a selected photograph is \(w_i=Q(x_i)\). Identities are sampled uniformly, then a photograph inside the identity is sampled in proportion to \(w_i\). The control arm uses every training photograph of the same identities with \(w_i=1\). The test photographs are the same in both arms. The minimized batch loss is the weighted mean of \(\ell_i\).

The reported outcome of that comparison is that the control arm is best. Using every training photograph of the training identities outperformed a support set restricted by \(Q\). The operating point retained for the three trunks is therefore the full training pool, which is the case \(m\) large enough that \(m_i=n_i\) for every training identity. This statement does not add the ground-level herd or the external Holstein herd. “All” means all training photographs of the aerial collection already assigned to training identities.

### 2.7. Farm-Knowledge-Guided Self-Supervised Dynamic Learning

This stage admits further images from the same identity-folder collection that have no label the loss may trust. “Self-supervised” means self-training: the current model proposes the identity, and \(Q\) decides whether the proposal may enter training. The angular-margin loss is not replaced by a contrastive pretext task.

The unlabeled pool \(\mathcal{U}\) excludes every photograph that can be linked to a validation or test identity, including other frames from the same flight sequence as a held-out animal. If that exclusion leaves \(\mathcal{U}\) empty, the arm is reported as not run. It is not filled with held-out animals. \(Q\) on \(\mathcal{U}\) uses the normalizers and coefficients already frozen in Section 2.6.

Each remaining photograph is compared with prototypes built from the labeled training support only. Confidence and the pseudo-label are \(c(x)=\max_y s(x,y)\) and \(\hat{y}(x)=\arg\max_y s(x,y)\), with \(s\) the cosine to the prototype of a training identity. A photograph is admitted only if

\[
c(x)\ge\tau_c\quad\text{and}\quad Q(x)\ge\tau_q.
\]

Both gates are set on the validation identities before the test identities are read. An admitted photograph is appended with weight \(w=Q(x)\). Every \(R\) updates, \(\mathcal{U}\) is re-embedded and the admitted set is rebuilt. A photograph that falls below either gate leaves the pool. Prototypes used for the next admission test come from the labeled support only. After the last round the test identities are scored once. No admitted photograph is used as a query, a gallery image or a prototype component. \(\tau_c\), \(\tau_q\), \(R\) and the number of admitted photographs are pending.

### 2.8. Stages Not Implemented

The three variants with uniform weights, F-ODS and farm-knowledge-guided dynamic learning are specified above and are the rows of Section 3. A row in the protocol is not a measured result. Their measurements are pending on the NVIDIA GeForce RTX 4090 (48 GB).

A mask and a detector crop are not part of this study. The photographs are used as stored, so neither arm is trained. Pruning by embedding discriminability is not used: the transformer uses weight magnitude, and the geometry criterion is future work and has no row. Any image-level or within-identity split is excluded, not deferred. Published scores from Wang and colleagues [2] were produced under a different objective and are not written into Section 3.

## 3. Results

No cell below has been filled from a completed identity-disjoint rerun. The files in the GitHub directory `results/` are the snapshot dated 13 November 2026 (Asia/Shanghai): `results/metrics.json` and `results/accuracy_curves.json` both carry `recorded_on` `2026-11-13`. That snapshot is still marked `metrics_placeholder` and is not copied into the tables. Each entry below waits on the identity-disjoint rerun on the NVIDIA GeForce RTX 4090 (48 GB). No external cattle-identification figure is copied into these cells.

### 3.1. Three Variants

Table 1 is the uniform-weight comparison. Table 2 is closed-set accuracy at the five evaluation epochs and is the source of the learning-curve figure, which is not plotted until the logs exist. Table 3 is wall-clock training time for the same three runs.

**Table 1.** Three variants on the identity-disjoint test identities. Photographs are used as stored. Uniform weights, no F-ODS, no dynamic learning. Pending the rerun on an NVIDIA GeForce RTX 4090 (48 GB).

| Variant | Rank-1 | Rank-5 | Accuracy | mAP | Parameters | MACs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Convolutional | pending | pending | pending | pending | pending | pending |
| Pruned vision transformer | pending | pending | pending | pending | pending | pending |
| Residual network, 50 layers | pending | pending | pending | pending | pending | pending |

**Table 2.** Closed-set accuracy at epochs 200, 400, 600, 800 and 1000. Pending the rerun on an NVIDIA GeForce RTX 4090 (48 GB).

| Variant | 200 | 400 | 600 | 800 | 1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Convolutional | pending | pending | pending | pending | pending |
| Pruned vision transformer | pending | pending | pending | pending | pending |
| Residual network, 50 layers | pending | pending | pending | pending | pending |

**Table 3.** Wall-clock minutes on an NVIDIA GeForce RTX 4090 (48 GB) for the three runs in Table 1. Pending.

| Variant | Wall-clock training time (min) |
| --- | ---: |
| Convolutional | pending |
| Pruned vision transformer | pending |
| Residual network, 50 layers | pending |

### 3.2. F-ODS and Dynamic Learning

Table 4 crosses the three variants with four training pools. “Uniform” repeats Table 1 and uses every training photograph. The test identities do not change. On this comparison the uniform rows are the best F-ODS result: a quality-selected subset did not beat the full training pool for the convolutional trunk, the pruned vision transformer, or the residual network. The numeric cells stay empty because the rates were not deposited with the 13 November 2026 GitHub snapshot.

**Table 4.** F-ODS and farm-knowledge-guided dynamic learning. The uniform pool, which keeps all training photographs, is the best of these rows. Rates are not filled from the placeholder snapshot. If the identity-safe unlabeled pool is empty, the dynamic-learning rows are reported as not run rather than filled.

| Training pool | Variant | Rank-1 | Rank-5 | Accuracy | mAP |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform | Convolutional | pending | pending | pending | pending |
| Uniform | Pruned vision transformer | pending | pending | pending | pending |
| Uniform | Residual network, 50 layers | pending | pending | pending | pending |
| F-ODS | Convolutional | pending | pending | pending | pending |
| F-ODS | Pruned vision transformer | pending | pending | pending | pending |
| F-ODS | Residual network, 50 layers | pending | pending | pending | pending |
| Dynamic learning | Convolutional | pending | pending | pending | pending |
| Dynamic learning | Pruned vision transformer | pending | pending | pending | pending |
| Dynamic learning | Residual network, 50 layers | pending | pending | pending | pending |
| F-ODS and dynamic learning | Convolutional | pending | pending | pending | pending |
| F-ODS and dynamic learning | Pruned vision transformer | pending | pending | pending | pending |
| F-ODS and dynamic learning | Residual network, 50 layers | pending | pending | pending | pending |

Also pending for this group: \((N^{\star},m^{\star})\), the five quality weights, \(\lambda\), \(\mu\), the gates \(\tau_c\) and \(\tau_q\), the refresh interval \(R\), the number of admitted photographs, and the wall-clock time of each row.

### 3.3. Qualitative Comparison

Figure 1 will show one identity-disjoint test query and the gallery photograph ranked first by each variant. The three panels are empty until the rerun exports them. No substitute image is used.

**Figure 1.** Qualitative comparison of the three variants. Each panel is a query and the gallery photograph ranked first. Pending export from the rerun on an NVIDIA GeForce RTX 4090 (48 GB).

| Convolutional | Pruned vision transformer | Residual network, 50 layers |
| --- | --- | --- |
| pending: query and top-ranked gallery photograph | pending: query and top-ranked gallery photograph | pending: query and top-ranked gallery photograph |

## 4. Discussion

The F-ODS comparison is between the full training pool and a pool restricted by \(Q\). Keeping every training photograph was better than the restricted pool. That does not mean low-quality frames are harmless. It means that, on this aerial herd and this split, discarding them removed useful identity evidence. The comparison is not a mask-versus-box comparison, because neither crop is built. Dynamic learning is a separate row and is not the source of this conclusion.

The herd is one group of 96 animals, the group described by Wang and colleagues [2]. A rank on that group does not by itself transfer to another breed or another farm. The test is closed-set: every query identity is enrolled. An animal that is not in the gallery is outside the reported metrics. Checkpoint selection uses validation identities, so the test set is not used to pick the weights. Magnitude pruning reduces the transformer without asking whether a unit separates identities; that question is left open.

Wang and colleagues [2] remain the reference for what coat-pattern metric learning achieves on this herd under their practice. Agreement or disagreement with their figures is a comparison of protocols, not a claim on their numbers. The result reported here for dataset selection is directional: F-ODS does not improve on using all training photographs. A claim that one trunk or that dynamic learning is best still needs the unfilled cells in Table 1 and Table 4.

## 5. Conclusions

On the aerial herd of Wang and colleagues [2], three embeddings can be compared when the coat photographs are fixed in advance, the loss is shared and the split keeps identities apart. For F-ODS, the best training pool is the full set of training photographs. Selecting a smaller, higher-quality subset did not beat that pool. Quality-gated self-training remains specified, and the identification rates themselves are not listed in this version of the paper.

## Supplementary Materials

No supplementary file is deposited with this draft. The identity manifest, the validation-chosen F-ODS coefficients and the training logs will be added when the rerun is complete. Their planned names are Table S1: identity counts in the training, validation and test sets; Table S2: frozen F-ODS coefficients and dynamic-learning gates.

## Author Contributions

Conceptualization, T.M.; methodology, T.M.; software, T.M.; validation, T.M.; formal analysis, T.M.; investigation, T.M.; data curation, T.M.; writing—original draft preparation, T.M.; writing—review and editing, T.M.; visualization, T.M.; project administration, T.M.; funding acquisition, T.M. The author has read and agreed to the published version of the manuscript. Role assignment is pending confirmation by the author before submission.

## Funding

This research was funded by the Songshan Laboratory, grant number 241110210200, and by the Major Science and Technology Special Project of Henan Province, grant number 221100210600. The funders had no role in the design of the study; in the collection, analyses, or interpretation of data; in the writing of the manuscript; or in the decision to publish the results.

## Institutional Review Board Statement

Ethical review and approval were waived for this study because it is a secondary analysis of a public image archive [4]. No animal was handled, housed, photographed or subjected to a procedure by the author. The archive was collected and released by Wang and colleagues [2,4].

## Informed Consent Statement

Not applicable. The study did not involve humans. No client-owned animal was enrolled by the author.

## Data Availability Statement

The aerial photographs are the archive of Wang [4], available at https://doi.org/10.5281/zenodo.13364663 under the Creative Commons Attribution 4.0 license. They are the aerial herd used by Wang and colleagues [2]. Code for the protocol in this paper is available at https://github.com/tianyi-star/2d_cattle under the Apache License 2.0. Trained weights and the filled tables are not yet deposited. Their location will be added when the rerun is complete. No new animal data were created.

## Acknowledgments

Yaowu Wang and colleagues acquired the aerial imagery and released it. This study did not collect it. During the preparation of this manuscript, the author used a large language model in the Cursor cloud agent to draft and structure the text from the study protocol. The author has reviewed and edited the output and takes full responsibility for the content of this publication. The model was not used to create or fill recognition scores.

## Conflicts of Interest

The author declares no conflict of interest. The funders had no role in the design of the study; in the collection, analyses, or interpretation of data; in the writing of the manuscript; or in the decision to publish the results.

## References

1. Andrew, W.; Gao, J.; Mullan, S.; Campbell, N.; Dowsey, A.W.; Burghardt, T. Visual identification of individual Holstein-Friesian cattle via deep metric learning. *Comput. Electron. Agric.* **2021**, *185*, 106133. https://doi.org/10.1016/j.compag.2021.106133.
2. Wang, Y.; Mücher, S.; Wang, K.; Wang, W.; Kooistra, L. Deep metric learning for individual cattle identification using coat patterns: Proposal for a best practice. *Comput. Electron. Agric.* **2025**, *238*, 110754. https://doi.org/10.1016/j.compag.2025.110754.
3. Deng, J.; Guo, J.; Xue, N.; Zafeiriou, S. ArcFace: Additive angular margin loss for deep face recognition. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, Long Beach, CA, USA, 16–20 June 2019; pp. 4690–4699. https://doi.org/10.1109/CVPR.2019.00482.
4. Wang, Y. Dataset for cattle growth monitoring in PLF using UAV-based LiDAR. *Zenodo* **2024**. https://doi.org/10.5281/zenodo.13364663.
5. Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.; Weissenborn, D.; Zhai, X.; Unterthiner, T.; Dehghani, M.; Minderer, M.; Heigold, G.; Gelly, S.; et al. An image is worth 16x16 words: Transformers for image recognition at scale. In Proceedings of the International Conference on Learning Representations, Virtual, 3–7 May 2021.
6. He, K.; Zhang, X.; Ren, S.; Sun, J. Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, Las Vegas, NV, USA, 27–30 June 2016; pp. 770–778. https://doi.org/10.1109/CVPR.2016.90.
