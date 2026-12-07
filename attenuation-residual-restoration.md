# Attenuation-Robust Residual Restoration on a Frozen Underwater Enhancement Model

Fizzah Sohail, Miguel-Ángel Luque-Nieto, Rafael Asorey-Cacheda

Prepared as a conference manuscript. The backbone is the published E-URM checkpoint from the Sensors submission *Underwater Image Enhancement with Multiscale Attention and Adaptive Color Correction* (Sohail, Luque-Nieto, and Asorey-Cacheda, submitted 2026). This study does not repeat that paired UIEB comparison. It freezes those weights and measures a new restoration stage.

## Abstract

Paired underwater enhancement trains a network to match a preferred reference appearance. That objective does not, by itself, say how the same network behaves when attenuation becomes stronger than the references it was trained to imitate. We freeze the Enhanced Underwater Restoration Model (E-URM) at its published epoch-29 checkpoint and attach a residual head of 135,832 parameters. The head reads the raw image and the frozen enhancement, predicts a backscatter color and a transmission map, and is trained with a pixel term, a Sobel term, a formation-cycle term, and a red-cast term. An ablation removes the transmission gate and applies the residual everywhere. On the locked 89-image UIEB test split, E-URM remains closer to the enhancement references: 22.217 dB and SSIM 0.8825, against 21.047 dB and 0.8621 for the residual head. The ordering changes under a controlled Beer–Lambert degradation of those same references. At depth factor 0.2, E-URM leads by 0.98 dB. At the held-out depth factors 0.6 and 1.0, the residual head leads by 1.06 dB and 1.77 dB. The transmission gate does not improve on the ungated residual. No-reference UCIQE rises under the residual head on UIEB, Challenge-60, and a 60-image EUVP-dark sample, while UIQM stays higher for frozen E-URM. The conference claim is this measured tradeoff: a small residual restorer improves agreement with clean scene color once attenuation is strong, and it gives up some of the reference agreement already reported for E-URM.

**Keywords:** underwater image restoration; frozen enhancement backbone; transmission residual; attenuation sweep; no-reference quality

## 1. Introduction

Underwater RGB images lose red light faster than green and blue, and backscatter adds a veil that lowers contrast. The revised formation model separates the coefficients of direct transmission from those of backscatter [1]. When only a single RGB frame is available, learned enhancers such as Water-Net and FUnIE-GAN estimate a preferred appearance from examples [2, 3]. Our Sensors manuscript studies one such enhancer, E-URM: a residual encoder–decoder with multiscale attention and adaptive color correction, trained to map raw UIEB images onto their paired enhancement references [4]. On 89 held-out images that model reaches 22.217 dB PSNR and SSIM 0.8825, compared with 17.874 dB and 0.7719 for the unprocessed input.

That result answers a reference-agreement question. It leaves a restoration question open. The UIEB references are selected enhanced appearances, the 60 challenging UIEB images have no reference and were excluded, and the degradation-consistency weight in that training run was zero. A correction that matches a mild reference can still fail when the water path is longer. This paper keeps the published checkpoint fixed and asks whether a small residual stage, trained with an explicit formation cycle, changes agreement with a clean image as a known depth factor increases.

The study makes three contributions.

1. It reports UIQM and UCIQE for the published E-URM checkpoint on the locked UIEB test split, on all 60 Challenge-60 images, and on a fixed 60-image sample of EUVP underwater-dark frames. These sets were outside the Sensors comparison.
2. It adds a 135,832-parameter transmission-residual head on top of frozen E-URM, with an ablation that removes the transmission gate, and it trains both heads under one protocol.
3. It evaluates restoration on a five-point attenuation sweep of the locked test references. Depth factors 0.6 and 1.0 are held out of training. The sweep is the primary result; the original UIEB pairs are reported so the change in reference agreement is visible.

## 2. Related work

UIEB supplies 890 underwater images with enhancement references and 60 challenging images without a satisfactory reference, together with Water-Net [2]. EUVP contains paired and unpaired collections used for FUnIE-GAN; the local underwater-dark split used here has raw frames only [3]. UIQM combines colorfulness, sharpness, and contrast without a reference [5]. UCIQE summarizes chroma, saturation, and contrast in CIE Lab [6]. Physics-guided networks put a formation model inside the learned mapping. PCAFA-Net couples physically guided color correction with frequency–spatial attention [7]. Sea-Thru recovers scene color when range is known [1].

E-URM already combines multiscale channel and spatial attention with an image-dependent 3×3 color matrix [4]. This paper does not redesign that backbone. The new stage is a residual function of the raw frame and the frozen output, tied to a formation cycle of the same algebraic form used in model-based underwater restoration. The experiment is designed so that any gain on the depth sweep can be separated from the paired UIEB numbers already published.

## 3. Method

### 3.1. Frozen backbone

Let \(x\) be a raw RGB image and \(\hat{y} = F_{\theta^\star}(x)\) the output of E-URM. The parameters \(\theta^\star\) are the epoch-29 checkpoint selected by validation PSNR in the Sensors study (73,639,032 trainable parameters). They are loaded, set to evaluation mode, and receive no gradient. Inputs follow that study: OpenCV BGR to RGB, a shared linear resize to \(256\times256\), and the normalization \((u/255-0.5)/0.5\). Metrics are computed after mapping network tensors back to \([0,1]\).

### 3.2. Transmission-residual head

The head \(H_\phi\) reads the concatenation of \(x\) and \(\hat{y}\), both in \([0,1]\). Three stride-2 convolutions produce a 64-channel map at 32×32 from a 32-channel stem. Global pooling and a \(1\times1\) layer predict a backscatter color \(A\in(0,1)^3\). Two transposed-convolution towers predict a transmission map and a residual image. Transmission is squashed into \([0.05,0.98]\). The residual is passed through \(\tanh\), and the last residual convolution is initialized at zero, so the head begins as a copy of \(\hat{y}\).

The restored image and the reformed raw image are

\[
\hat{J} = \mathrm{clip}\big(\hat{y} + g(t)\odot R,\, 0,\, 1\big),
\qquad
\tilde{x} = \hat{J}\odot t + A\,(1-t).
\]

For the gated head, \(g(t)=\sigma\big(\mathrm{softplus}(\beta)\,(1-t)\big)\). Low transmission is allowed a larger residual. The ablation sets \(g(t)=1\) and is called residual-only. Both heads have 135,832 parameters. Figure 1 shows the data flow.

![Frozen E-URM with the residual head and the formation cycle.](figures/architecture.png)

**Figure 1.** The published E-URM stays frozen. The new head predicts backscatter \(A\), transmission \(t\), and a residual. The cycle compares the reformed image with the raw input.

### 3.3. Objective

Training uses real UIEB pairs and synthetic pairs drawn from the training references. The objective is

\[
L = 0.45\,L_1(\hat{J}, J) + 0.15\,L_{\mathrm{Sobel}}(\hat{J}, J) + 0.30\,\|\tilde{x}-x\|_1 + 0.10\,L_{\mathrm{cast}}(\hat{J}).
\]

\(L_{\mathrm{Sobel}}\) is the L1 distance between grayscale Sobel magnitudes, with the same luminance weights as the Sensors run (0.299, 0.587, 0.114). \(L_{\mathrm{cast}}\) penalizes a green or blue channel mean that exceeds the red mean. Gradients are clipped at global norm 1. The head is selected by the lowest validation loss on the 89 real validation pairs. Test images are not used for training or for selection.

### 3.4. Synthetic attenuation

A clean reference \(J\) is degraded with fixed, spatially constant, per-channel transmission. With rates \((\rho_R,\rho_G,\rho_B)=(2.0,1.5,0.8)\) and veil \(A=(0.35,0.62,0.72)\),

\[
t_c(d)=\exp(-d\,\rho_c), \qquad I_c = J_c\, t_c(d) + A_c\,(1-t_c(d)).
\]

Training sees only \(d\in\{0.4,0.8\}\), applied to the 712 training references, and the real raw training images. The locked test references are degraded at \(d\in\{0.2,0.4,0.6,0.8,1.0\}\). Factors 0.2, 0.6, and 1.0 never appear in training. No blur and no extra noise are added, so the sweep isolates attenuation and veil. Frozen E-URM outputs used as training inputs are stored as 8-bit RGB. Every number in Section 4 is computed from a fresh full-precision forward pass, not from that cache.

## 4. Experiments

### 4.1. Protocol

The UIEB filename split is the locked Sensors split: 712 train, 89 validation, 89 test, seed 2026. Pairing is by filename stem against `reference-890`. Challenge-60 contributes 60 images and no reference. From EUVP underwater-dark `trainA` (1,478 frames, no local reference folder), 60 paths are drawn without replacement with seed 2026 and written to `Underwater-attenuation-residual-restoration/runs/euvp_dark_sample60.txt`.

The optimizer is AdamW with learning rate \(10^{-3}\) and weight decay \(10^{-4}\), batch size 8, for 8 epochs, on CPU. The gated head is the epoch-7 checkpoint (validation loss 0.0611). The residual-only head is the epoch-8 checkpoint (validation loss 0.0605). PSNR and SSIM follow the Sensors definitions: peak 1, SSIM with an 11×11 Gaussian window, \(\sigma=1.5\), \(C_1=0.0001\), \(C_2=0.0009\), valid convolution, and the mean of the three RGB channels [8]. UIQM follows Panetta, Gao, and Agaian with weights 0.0282, 0.2953, and 0.6765 [5]. UCIQE follows Yang and Sowmya with weights 0.4680, 0.2745, and 0.2576 [6]. Paired changes use a 100,000-draw bootstrap over images, seed 2026, and the 2.5 and 97.5 percentiles.

Re-running the frozen checkpoint reproduces the published test means to the reported precision: input 17.874 dB and SSIM 0.7719; E-URM 22.217 dB and SSIM 0.8825.

### 4.2. Original UIEB pairs

Table 1 gives means on the 89 test pairs. E-URM is the strongest match to the enhancement references in PSNR, SSIM, and UIQM. Both residual heads raise UCIQE and the red-to-green mean ratio. The mean red-to-green ratio of the resized references themselves is 0.783. E-URM lands at 0.811. The gated head lands at 1.004, so the cast penalty pushes red beyond the reference average.

**Table 1.** Locked UIEB test split, 89 images, \(256\times256\).

| Method | PSNR (dB) | SSIM | UIQM | UCIQE | Red/green |
|---|---:|---:|---:|---:|---:|
| Input | 17.874 | 0.7719 | 2.240 | 23.19 | 0.509 |
| E-URM, frozen | 22.217 | 0.8825 | 2.248 | 28.97 | 0.811 |
| TRR, gated | 20.781 | 0.8632 | 2.218 | 30.13 | 1.004 |
| Residual only | 21.047 | 0.8621 | 2.218 | 30.07 | 0.984 |

The paired change from E-URM to the gated head is −1.436 dB in PSNR (95% interval [−1.847, −1.017]), −0.0192 in SSIM ([−0.0233, −0.0152]), −0.030 in UIQM ([−0.037, −0.023]), and +1.16 in UCIQE ([0.90, 1.45]). Figure 2 plots, for each test image, the E-URM gain over the input in PSNR against the E-URM gain in UIQM. The two axes do not move together: a large reference-PSNR gain is not a large UIQM gain. Figure 3 shows the largest, median, and smallest gated-head PSNR changes relative to E-URM: `8288.png` at +3.90 dB, `137_img_.png` at −1.60 dB, and `9554.png` at −5.95 dB. The negative cases are visibly redder than the reference.

![Scatter of E-URM PSNR gain against UIQM gain.](figures/agreement_scatter.png)

**Figure 2.** Each point is one of the 89 test images. Horizontal: E-URM PSNR minus the input. Vertical: E-URM UIQM minus the input.

![Qualitative UIEB rows for the best, median, and worst TRR PSNR change.](figures/uieb_qualitative.png)

**Figure 3.** Rows, top to bottom: `8288.png`, `137_img_.png`, `9554.png`. Columns: input, frozen E-URM, gated TRR, residual only, UIEB reference.

E-URM loses both PSNR and SSIM relative to the input on 13 of 89 images (`299`, `730`, `696`, `569`, `255`, `201`, `729`, `370`, `753`, `506`, `278`, `345`, `330`). The gated head raises PSNR above E-URM on 2 of those 13 (`730`, `370`). The residual stage does not repair that failure set.

### 4.3. Attenuation sweep

Table 2 and Figure 4 are the restoration result. The score is PSNR against the clean resized reference after that reference has been attenuated. At depth 0.2, frozen E-URM is best (23.979 dB). At depth 0.4, which was seen in training, E-URM (23.305 dB) and residual-only (23.243 dB) are close, and the gated head is lower (22.477 dB). From depth 0.6 upward, including the held-out factors 0.6 and 1.0, residual-only is best. At depth 0.8 the margin over E-URM is 2.68 dB (22.070 against 19.389). At depth 1.0 it is 1.77 dB (19.331 against 17.563). SSIM follows the same ordering at these three depths: at depth 1.0, residual-only reaches 0.8155, the gated head 0.8114, and E-URM 0.7981.

**Table 2.** Mean PSNR (dB) on 89 attenuated test references. Stars mark depths used while training the heads. E-URM was not trained on this degradation.

| Depth | Input | E-URM | TRR gated | Residual only |
|---:|---:|---:|---:|---:|
| 0.2 | 23.050 | 23.979 | 22.352 | 22.998 |
| 0.4* | 18.296 | 23.305 | 22.477 | 23.243 |
| 0.6 | 15.943 | 21.540 | 22.141 | 22.602 |
| 0.8* | 14.522 | 19.389 | 21.556 | 22.070 |
| 1.0 | 13.581 | 17.563 | 18.693 | 19.331 |

![PSNR against depth factor for four methods.](figures/depth_psnr.png)

**Figure 4.** PSNR versus the clean reference as the depth factor increases. Residual-only stays flatter than frozen E-URM once the factor passes 0.5.

The red-to-green ratio of the clean references is 0.783. At depth 1.0 the attenuated input falls to 0.601, E-URM recovers to 0.767, residual-only to 0.933, and the gated head to 0.968 (Figure 5). The residual heads therefore recover red more aggressively than the reference average. Their PSNR advantage at large depth is a pixel agreement with the clean image, not evidence that a ratio of 1 is the right color target.

![Red-to-green ratio against depth.](figures/depth_red_ratio.png)

**Figure 5.** Mean red divided by mean green. The clean-reference average on this test split is 0.783.

The gate is the weaker of the two heads at every depth in Table 2. Conditioning the residual on predicted transmission does not improve this sweep. The formation cycle and the residual image are doing the work that shows up in the curve; the gate is not.

### 4.4. Images without a reference

Table 3 reports UIQM and UCIQE where no enhancement reference exists. On Challenge-60, E-URM raises UIQM on 59 of 60 images (mean gain 0.186, interval [0.156, 0.218]). The gated head raises UIQM on 53 of 60 (mean gain 0.122, interval [0.093, 0.151]) and raises UCIQE above E-URM by 1.39 (interval [1.05, 1.76]). On the EUVP-dark sample the same pattern is smaller: E-URM UIQM gain 0.063 ([0.044, 0.083]), gated-head UCIQE gain over E-URM 0.49 ([0.37, 0.62]). Figure 6 shows the Challenge-60 UIQM spread.

**Table 3.** No-reference means. EUVP-dark is a 60-image sample, not the full 1,478-frame folder.

| Set | Method | UIQM | UCIQE |
|---|---|---:|---:|
| Challenge-60 | Input | 2.144 | 19.94 |
| Challenge-60 | E-URM | 2.330 | 26.45 |
| Challenge-60 | TRR gated | 2.265 | 27.84 |
| Challenge-60 | Residual only | 2.253 | 27.53 |
| EUVP-dark, 60 | Input | 2.146 | 27.20 |
| EUVP-dark, 60 | E-URM | 2.208 | 28.88 |
| EUVP-dark, 60 | TRR gated | 2.182 | 29.37 |
| EUVP-dark, 60 | Residual only | 2.175 | 29.30 |

![Challenge-60 UIQM boxplots.](figures/challenge_uiqm.png)

**Figure 6.** UIQM on all 60 Challenge-60 images. Boxes omit outliers so the central mass is readable.

![Challenge-60 qualitative examples.](figures/challenge_qualitative.png)

**Figure 7.** Challenge-60 rows ordered by gated-head UIQM minus E-URM UIQM: largest gain, median, and largest drop. There is no reference column.

### 4.5. Training curve and cost

Figure 8 is the gated-head objective. Training loss falls from 0.0659 to 0.0532. Validation loss is lowest at epoch 7. The head is about 0.18% of the frozen backbone (135,832 parameters against 73,639,032). The run used PyTorch 2.7.1+cpu. Caching the frozen training forwards took 1,863 s. End-to-end cache, both trainings, and evaluation took 89 minutes on CPU.

![Training and validation loss of the gated head.](figures/training_curve.png)

**Figure 8.** Gated TRR objective on the cached training mixture and on the 89 real validation pairs.

## 5. Discussion

The depth curve is the result that the Sensors manuscript could not contain, because that training run did not apply a formation model and did not test held-out attenuation. Frozen E-URM, which was trained only to imitate UIEB references, degrades as the synthetic path lengthens: from 23.979 dB at depth 0.2 to 17.563 dB at depth 1.0. The residual-only head moves from 22.998 dB to 19.331 dB over the same points and is ahead at every tested factor of 0.6 and above. That includes two factors the head never saw.

The original test pairs point the other way. Giving up 1.17 dB of PSNR and 0.020 of SSIM relative to E-URM, in the residual-only row of Table 1, is the cost of the cast term and of fitting the synthetic veil. The qualitative rows show the cost directly: `9554.png` is driven redder than its reference. UCIQE increases in the same rows where UIQM and reference PSNR decrease, which is a reminder that these three scores are not substitutes.

The transmission gate was the part of the design intended to protect pixels that are already clear. On this protocol it does not. Residual-only wins the sweep and is also slightly closer to the UIEB references in PSNR. A conference claim that the gate is helpful would be false on these checkpoints.

Several limits belong in the paper rather than in a footnote only. One seed and eight epochs fix the heads. The veil and the three rates are a laboratory formation model, not a measured water body. The sweep has no sensor noise and no blur. Challenge-60 and the EUVP sample have no paired target, so UIQM and UCIQE are the only scores there, and both can be increased by contrast or chroma changes that a viewer would reject. The 13-image E-URM failure set is almost unchanged. A next run that is worth doing is a residual head whose cast weight is reduced until the test-set red-to-green ratio stays near 0.78, then a repeat of Table 2.

## 6. Conclusion

A 135,832-parameter residual head, trained on frozen E-URM outputs with a formation cycle, improves PSNR and SSIM relative to that frozen model when a known attenuation factor is 0.6, 0.8, or 1.0. The margin at the held-out factor 1.0 is 1.77 dB for the ungated residual. On the original 89 UIEB test pairs the published E-URM checkpoint remains ahead, at 22.217 dB and SSIM 0.8825 against 21.047 dB and 0.8621. The transmission gate does not improve either comparison. UIQM favors E-URM on the paired test, on Challenge-60, and on the EUVP-dark sample; UCIQE favors the residual heads. These measurements support residual restoration as an attenuation-robust stage after E-URM, and they keep the published enhancement numbers as the better description of agreement with UIEB references.

## References

1. Akkaynak, D.; Treibitz, T. Sea-Thru: A Method for Removing Water from Underwater Images. *CVPR*, 2019.
2. Li, C.; Guo, C.; Ren, W.; Cong, R.; Hou, J.; Kwong, S.; Tao, D. An Underwater Image Enhancement Benchmark Dataset and Beyond. *IEEE Trans. Image Process.*, 2020. (UIEB, Water-Net.)
3. Islam, M. J.; Xia, Y.; Sattar, J. Fast Underwater Image Enhancement for Improved Visual Perception. *IEEE Robot. Autom. Lett.*, 2020. (FUnIE-GAN, EUVP.)
4. Sohail, F.; Luque-Nieto, M.-Á.; Asorey-Cacheda, R. Underwater Image Enhancement with Multiscale Attention and Adaptive Color Correction. Submitted to *Sensors*, 2026.
5. Panetta, K.; Gao, C.; Agaian, S. Human-Visual-System-Inspired Underwater Image Quality Measures. *IEEE J. Ocean. Eng.*, 2016. (UIQM.)
6. Yang, M.; Sowmya, A. An Underwater Color Image Quality Evaluation Metric. *IEEE Trans. Image Process.*, 2015. (UCIQE.)
7. Cheng, K.; Zhao, L.; Xue, X.; Liu, J.; Li, H.; Liu, H. PCAFA-Net: A Physically Guided Network for Underwater Image Enhancement with Frequency–Spatial Attention. *Sensors*, 2025.
8. Wang, Z.; Bovik, A. C.; Sheikh, H. R.; Simoncelli, E. P. Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Trans. Image Process.*, 2004.

## Reproducibility

- Project folder: `Underwater-attenuation-residual-restoration` (sibling of the original project folder)
- Script: `Underwater-attenuation-residual-restoration/run_trr_experiment.py`
- Frozen weights: `Underwater-Image-Enhanncement-and-Restoration-main/zenodo_deposit/e-urm_epoch29_best_val_psnr.pt`
- Tables: `Underwater-attenuation-residual-restoration/runs/results.json`, `uieb_test_metrics.csv`, `depth_sweep.csv`, `challenge60_noref.csv`, `euvp_dark60_noref.csv`
- Heads: `Underwater-attenuation-residual-restoration/runs/trr.pt` (epoch 7), `Underwater-attenuation-residual-restoration/runs/residual_only.pt` (epoch 8)
- Figures: `Underwater-attenuation-residual-restoration/figures/`
