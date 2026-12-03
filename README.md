# A Directional Edge Search and Adaptive Selection Method Guided by Low-Frequency-Biased Context for Accurate Underwater Fish Detection in Precision Aquaculture

Official PyTorch implementation of the paper:

> **A Directional Edge Search and Adaptive Selection Method Guided by Low-Frequency-Biased Context for Accurate Underwater Fish Detection in Precision Aquaculture**

This repository provides the implementation of the proposed **Directional Edge Search and Adaptive Selection method guided by Low-Frequency-Biased Context** for underwater fish detection in precision aquaculture.

## Overview

Accurate underwater fish detection is important for automated monitoring and intelligent management in precision aquaculture. However, practical underwater scenes often contain partial occlusion, blur, target-background similarity, and complex background interference.

A major challenge is that strong local responses do not always correspond to reliable fish structures. Aquatic vegetation, gravel, illumination transitions, and other background patterns can also generate pronounced local variations. Therefore, directly enhancing all edge or structural responses may simultaneously strengthen useful fish information and irrelevant background interference.

To address this issue, we propose a **candidate generation and contextual verification strategy**. Instead of treating all searched edge responses as valid fish structures, the proposed method first generates directional candidates and then evaluates their reliability using low-frequency-biased contextual information.

The proposed framework mainly includes:

- Preliminary Feature Encoding;
- Low-Frequency-Biased Context Construction;
- Multi-Directional Edge Search;
- Context-Conditioned Edge Selection;
- Bounded Residual Injection;
- Adaptive Complementary Fusion.

The complete method is integrated into the high-resolution **P3** stage of the detector, where relatively detailed spatial information is retained for small and partially visible fish.

## Key Idea

The central idea of this work is to separate **candidate generation** from **reliability assessment**.

Previous structure-based approaches commonly use low-frequency or neighborhood information as a reference for directly constructing structural differences. In contrast, this work retains the low-frequency-biased representation as a contextual reference for evaluating directional responses generated independently from the encoded feature.

The processing principle can be summarized as:

```text
Input Feature
     │
     ▼
Feature Encoding
     │
     ├───────────────► Multi-Directional Edge Search
     │                         │
     │                         ▼
     │                Directional Candidates
     │                         │
     ▼                         │
Low-Frequency-Biased           │
Context Construction           │
     │                         │
     └──────────────┬──────────┘
                    ▼
        Context-Conditioned
             Edge Selection
                    │
                    ▼
        Bounded Residual Injection
                    │
                    ▼
       Adaptive Complementary Fusion
                    │
                    ▼
              Output Feature
```

This design follows the principle:

> **Search broadly, verify contextually, and select adaptively.**

## Main Features

- Candidate generation and contextual verification for underwater fish detection;
- Low-frequency-biased contextual representation for stable regional guidance;
- Multi-directional search along the x, y, and diagonal directions;
- Context-conditioned reliability weighting of directional candidates;
- Bounded residual injection for controlled incorporation of selected directional information;
- Adaptive complementary fusion between processed and original high-resolution features;
- Unified integration at the P3 stage;
- Compatibility with multiple YOLO architectures;
- Evaluation on two underwater fish datasets with substantially different scene characteristics;
- Repeated experiments with multiple random seeds for performance consistency analysis.

## Method Overview

### 1. Preliminary Feature Encoding

The input feature is first encoded through lightweight convolutional transformations to establish a refined semantic representation.

The encoded feature is subsequently used by both the contextual and directional processing paths.

### 2. Low-Frequency-Biased Context Construction

The contextual branch introduces coarse regional information through local average pooling.

The pooled representation is restored to the original spatial resolution and incorporated into the encoded feature through a learnable residual bias.

The resulting feature is further processed by three receptive-field branches:

- `5 × 5`;
- `3 × 3`;
- `1 × 1`.

Their contributions are combined using constrained learnable coefficients satisfying:

```text
α > β > γ
α + β + γ = 1
```

This design gives greater emphasis to broader receptive fields while retaining intermediate and local information.

Channel and spatial attention are subsequently applied to obtain the final low-frequency-biased contextual representation.

### 3. Multi-Directional Edge Search

A parallel directional branch explores local variations directly from the encoded feature.

Three depthwise convolution branches are used to search along:

- x direction;
- y direction;
- diagonal direction.

The kernels are initialized using directional gradient patterns derived from Sobel-like operators and remain learnable during training.

The three directional responses are fused and projected to obtain the candidate directional representation.

Importantly, these responses are treated only as **candidates** and are not assumed to correspond to valid fish boundaries.

### 4. Context-Conditioned Edge Selection

The contextual representation and the candidate directional representation are jointly used to estimate a reliability map.

The reliability map assigns continuous weights to directional responses at different channels and spatial locations.

Candidate responses that are more compatible with the surrounding contextual organization can receive larger contributions, while less reliable responses are suppressed.

This mechanism implements **soft contextual verification** rather than binary edge classification.

### 5. Bounded Residual Injection

The selected directional representation is combined with the contextual representation through a bounded residual mechanism:

```text
F_r = F_c + λF_s
```

where:

```text
0 < λ < 1
```

The learnable bounded coefficient controls the overall contribution of selected directional information and prevents it from dominating the contextual representation.

### 6. Adaptive Complementary Fusion

After contextual selection and bounded injection, the processed feature is adaptively combined with the original high-resolution input feature.

Complementary channel weights are learned for the two representations and normalized using Softmax.

This allows the model to preserve informative content from the original feature while incorporating context-guided directional information from the processed representation.

## Integration into YOLO Architectures

The proposed method is inserted at the corresponding high-resolution **P3 stage** of each detector.

The following architectures were evaluated:

- YOLOv8n;
- YOLOv10n;
- YOLOv11n;
- YOLOv12n;
- YOLOv13n;
- YOLO26n.

The same functional design is maintained across all architectures. Only the channel configuration is adjusted according to the feature dimensions of the host network.

The original backbone components, feature aggregation modules, and detection heads are otherwise preserved.

## Datasets

### Japanese Rice Fish Dataset

The self-collected Japanese rice fish (*Oryzias latipes*) dataset contains:

```text
Total images:      2,080
Training images:   1,456
Validation images:   416
Test images:         208
Split ratio:        7:2:1
```

Each image contains approximately 2–8 visible fish.

The dataset includes challenging conditions such as:

- small fish;
- partial occlusion;
- blurred boundaries;
- weak target-background separation;
- visual similarity between fish and surrounding structures;
- dense aquatic vegetation;
- locally crowded fish distributions.

### Fish4Knowledge Dataset

The Fish4Knowledge subset used in this study contains:

```text
Total images:      1,879
Training images:   1,315
Validation images:   376
Test images:         188
```

The original dataset split was retained.

Compared with the controlled Japanese rice fish environment, Fish4Knowledge contains broader variations in:

- illumination;
- imaging depth;
- underwater color;
- fish size;
- target density;
- background composition.

## Experimental Environment

The experiments reported in the paper were conducted using the following configuration:

| Item | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 |
| Python | 3.10.0 |
| PyTorch | 2.1.2 |
| CUDA | 12.1 |
| Input resolution | 640 × 640 |
| Batch size | 16 |
| Training epochs | 300 |
| Optimizer | AdamW |
| Initial learning rate | 2 × 10⁻³ |
| Momentum | 0.9 |
| Weight decay | 5 × 10⁻⁴ |
| Warm-up epochs | 3 |
| Initial warm-up momentum | 0.8 |
| Pre-trained weights | Not used |
| Mosaic augmentation | Disabled during the final 10 epochs |

Unless otherwise stated, the fixed random seed was:

```text
0
```

For repeated experiments, the following five random seeds were used:

```text
0, 42, 389, 1020, 2741
```

After training, the checkpoint with the highest validation `mAP@0.5` was selected and evaluated once on the corresponding test set.

The test set was not used for model selection or parameter adjustment.

## Representative Results

Consistent improvements were observed across all six evaluated YOLO architectures on both underwater fish datasets.

Using YOLO26n as a representative example:

### Japanese Rice Fish Dataset

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLO26n | 0.5362 | 0.2162 | 0.6853 | 0.5254 |
| YOLO26n + Proposed Method | 0.5933 | 0.2559 | 0.7450 | 0.5678 |

Improvements:

```text
mAP@0.5:       +5.71 pp
mAP@0.5:0.95:  +3.97 pp
Precision:     +5.97 pp
Recall:        +4.24 pp
```

### Fish4Knowledge Dataset

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLO26n | 0.7850 | 0.5537 | 0.7393 | 0.7600 |
| YOLO26n + Proposed Method | 0.8027 | 0.5820 | 0.7715 | 0.7867 |

Improvements:

```text
mAP@0.5:       +1.77 pp
mAP@0.5:0.95:  +2.83 pp
Precision:     +3.22 pp
Recall:        +2.67 pp
```

## Installation

Clone this repository:

```bash
git clone <your-repository-url>
cd <your-repository-name>
```

It is recommended to reproduce the experimental environment reported in the paper:

```text
Python 3.10.0
PyTorch 2.1.2
CUDA 12.1
```

Install the required dependencies according to the corresponding YOLO implementation used for each experiment.

## Training Protocol

For controlled paired comparisons, each original YOLO architecture and its corresponding variant equipped with the proposed method used the same:

- dataset partition;
- input resolution;
- optimization settings;
- training schedule;
- augmentation configuration;
- random seed;
- checkpoint selection criterion.

The principal difference within each paired experiment was the introduction of the proposed method at the P3 stage.

## Reproducibility

To improve experimental reproducibility:

- all models were trained from randomly initialized weights;
- dataset partitions were fixed;
- the test sets were excluded from model selection;
- the best checkpoint was selected according to validation `mAP@0.5`;
- multiple random seeds were used to evaluate performance consistency;
- the same experimental protocol was applied to baseline and enhanced models.

## Citation

If you find this work useful, please cite the paper:

```bibtex
@article{wang2026directional,
  title={A Directional Edge Search and Adaptive Selection Method Guided by Low-Frequency-Biased Context for Accurate Underwater Fish Detection in Precision Aquaculture},
  author={Wang, Yuting and Tang, Haonan and Zhang, Xiaojun and Qian, Qieqi and Sun, Yuya and Yang, Zijun and Li, Zhen and Gao, Yuliang and Zhang, Lifeng},
  journal={Animals},
  year={2026}
}
```

> The bibliographic information above should be updated after the final volume, issue, article number, and DOI are assigned.

## Dataset Availability

The Japanese rice fish dataset was established in our previous work and is currently used in ongoing research.

Dataset availability and access information will be updated according to the data availability statement of the published paper.

Fish4Knowledge is a publicly available underwater fish dataset. Users should follow the terms and access conditions of the original dataset provider.

## Acknowledgments

This work was supported by the Japan Science and Technology Agency through JST SPRING (Grant No. JPMJSP2154).

## License

Please refer to the license file included in this repository for the permitted use of the source code.

## Contact

For questions regarding the code or the proposed method, please contact the corresponding authors or open an issue in this repository.
