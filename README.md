# Lab 11 — Studded Tire Checkpoint

## Objective

Compare a classical image classifier and a pretrained YOLO11n classifier for identifying studded tires, then measure how horizontal motion blur, low light, and preprocessing affect their performance.

## Methods and reproduction

Open the submitted notebook in Google Colab. Put the original course dataset ZIP and `best.pt` in `/content` using the paths in the CONFIG cell. Run the notebook from top to bottom. The supplied YOLO weights are used for inference as provided. The notebook keeps the original images in `data/original` and writes experiment copies under `data/blur`, `data/lowlight`, `data/combined`, and `data/restored`. The random seed is 42.

The classical detector uses CLAHE, white top-hat filtering, thresholding, and connected-component area filtering. Its four blob statistics are combined with 1,764 HOG features. A standard scaler and RBF SVM were fitted on the training split. Validation was used to select detector settings and SVM regularization. SVM settings C = 10 and C = 100 both reached 72.37% validation accuracy. C = 10 was selected. Wiener K was selected by mean validation PSNR for blur length L = 15 pixels. The notebook records the selected detector and Wiener settings.

Degradations were horizontal blur (L = 5, 15, 25, and 35), low light with Gaussian noise (gamma 1.5 with sigma 5 and gamma 2.5 with sigma 15), and a combined condition (L = 15, gamma 2.0, sigma 10). Both classifiers used the same 74 test images under each condition. Comparisons used 1,000 paired bootstrap resamples of the test images. The separate accuracy intervals and the paired difference intervals answer different questions.

## Results

The table gives selected YOLO test results with the default class prediction. Precision, recall, and F1 use studded tires as the positive class.

| Condition | Preprocessing | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Clean | None | 90.5% | 84.1% | 100.0% | 91.4% |
| Blur L = 15 | None | 70.3% | 82.6% | 51.4% | 63.3% |
| Blur L = 15 | Matched Wiener | 86.5% | 96.6% | 75.7% | 84.8% |
| Strong low light | CLAHE | 87.8% | 80.4% | 100.0% | 89.2% |
| Combined | None | 66.2% | 71.4% | 54.1% | 61.5% |
| Combined | Restoration | 66.2% | 83.3% | 40.5% | 54.5% |

On the clean test set, YOLO scored 90.54% accuracy and the SVM scored 70.27%. For test images with L = 15 blur, restoration increased mean PSNR from 19.726 to 22.324 dB and mean SSIM from 0.461 to 0.740. Under the combined condition, restoration lowered PSNR from 12.630 to 12.347 dB and raised SSIM from 0.250 to 0.302. The same combined restoration left YOLO accuracy unchanged but reduced recall.

| Paired test accuracy comparison | Difference (percentage points) | 95% bootstrap interval |
|---|---:|---:|
| Clean YOLO minus SVM | +20.27 | +9.46 to +31.08 |
| YOLO, Wiener minus raw, L = 15 | +16.22 | +8.07 to +24.32 |
| YOLO, Wiener minus raw, L = 25 | +14.86 | +5.41 to +24.32 |
| YOLO, CLAHE minus raw under strong low light | +10.81 | +4.05 to +18.92 |
| YOLO, restoration minus raw in the combined condition | 0.00 | −13.51 to +14.86 |

The paired intervals for Wiener at L = 5 and L = 35 and for both preprocessing options under the combined condition included zero. The test set does not establish a clear accuracy improvement in those comparisons.

![Test accuracy versus horizontal blur length](data/robustness_blur.png)

![Six most confident YOLO errors on clean test images](data/yolo_top_errors.png)

[Full classifier results](data/results.csv) · [Test restoration quality](data/test_restoration_quality.csv) · [Paired accuracy differences](data/paired_accuracy_differences.csv) · [Fixed-threshold test results](data/threshold_test_results.csv)

## Engineering memo to the City Council

I recommend piloting YOLO as a screening system with human review. On the 74 clean test images, YOLO classified 67 correctly, achieving 90.54% accuracy. The classical HOG and blob-feature SVM reached 70.27%. The paired bootstrap estimates the difference at 20.27 percentage points, with a 95% interval from 9.46 to 31.08 points. This supports choosing YOLO for the pilot. The dataset audit also flagged three test images with near-duplicates in another split, which limits confidence in how well these results will transfer to new roadside footage.

For enforcement, a false positive is worse because it could lead to a fine for someone whose tires are permitted. A false negative lets a studded tire through, which matters for the policy but places less direct harm on an individual driver. The validation precision–recall curve selected a studded-class score threshold of 0.475768. It achieved 97.37% precision and 97.37% recall on validation. At that threshold, clean test precision fell to 84.1%, with seven false positives and no false negatives. The validation target therefore did not carry over to the clean test data. During the pilot, a positive prediction should flag an image for a person to review, and staff should request a clearer image when the tread is difficult to see. Any enforcement threshold should be evaluated on fresh roadside validation footage before use.

Performance became unreliable for screening by L = 15 pixels of motion blur in this experiment. Without restoration, the fixed threshold gave 70.3% accuracy and 51.4% recall, missing 18 of 37 studded tires. In the baseline comparison, matched Wiener restoration lifted YOLO accuracy at that blur length from 70.3% to 86.5%, with a paired gain of 16.22 percentage points. This makes restoration worth testing when blur can be estimated. The wrong-kernel images showed ringing, so field trials should check the blur estimate before relying on this improvement. Under strong low light, with gamma 2.5 and noise standard deviation 15, the fixed threshold produced 18 false positives. In the combined condition it produced nine false positives and 16 false negatives, and restoration did not improve overall baseline accuracy. Good lighting and shorter exposures should be tested alongside software changes.

On the Colab CPU, average single-image prediction took 18.1 ms for YOLO and 9.1 ms for the classical pipeline. YOLO is fast enough to justify an edge-device benchmark, where total latency must include image capture, any restoration, inference, and review or logging. I would collect labeled roadside photos across speeds, lighting, wet and snowy roads, tire brands, and camera angles. Each image should have a verified tire label, and repeated images of the same tire should stay together in a single split. The next evaluation should report false positives and missed detections separately for each condition, with enough independent examples to estimate uncertainty.
