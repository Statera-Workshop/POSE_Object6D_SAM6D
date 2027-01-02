# POSE_Object6D_SAM6D

**PAI-SG Phase 11 `SAM-6D` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SAM-6D | `perception.pose_keypoint` | supervised | from_scratch, S budget | pass | 1.000 | 5 / 5 |

## Method

Three proposals are scored against six rendered templates; the best one is posed by partial-to-partial point matching with background tokens, first coarse (pose hypotheses from point triplets), then fine (points aligned with the coarse pose). Reference: the best constant pose; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Lin et al., SAM-6D: Segment anything model meets zero-shot 6D object pose estimation, CVPR 2024

## Results

Data: random synthetic objects (six textured ellipsoids, diameter 1), a NEW object for every image, any rotation; the test objects are never seen in training; RGB-D crops of 64x64, object model known, two other objects as wrong proposals; 1,024 fixed test images.

Value: share of images with ADD below 10 % of the object diameter.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `p6_sam6d` | 1.000 | 0.001 | 0.201 | 9.992 -> 2.255 | pass |
| 778 | `p6_sam6d_s778` | 1.000 | 0.001 | 0.201 | 9.926 -> 2.165 | pass |
| 779 | `p6_sam6d_s779` | 1.000 | 0.002 | 0.202 | 10.036 -> 2.112 | pass |
| 780 | `p6_sam6d_s780` | 1.000 | 0.002 | 0.202 | 9.978 -> 2.182 | pass |
| 781 | `p6_sam6d_s781` | 1.000 | 0.001 | 0.201 | 9.950 -> 2.150 | pass |

All 5 finished seeds: mean 1.000, range 1.000 - 1.000 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 1645996 |
| bs | 16 |
| test_images | 1024 |
| steps | 14141 |
| simple_reference | 0.001 |
| median_add | 0.0055 |
| median_rotation_error_deg | 0.7401 |
| train_min | 40.1 |
| right_proposal | 1.0 |
| peak_vram_gb | 2.33 |

</details>

Synthetic data only: this says nothing about accuracy on BOP or real images. Light version: SAM and DINOv2 are NOT used: proposals are simulated by imperfect masks and features come from a small CNN trained here; the fine stage uses plain attention instead of sparse-to-dense attention.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `p6_sam6d_model.pth` (6.7 MB), SHA-256 `18a8cc3a77d1b3c631f767b954e2608b5a0c4370b5ddd0edf56bf7278ef1e25d`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_obj6d.py --model sam6d --name p6_sam6d
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
