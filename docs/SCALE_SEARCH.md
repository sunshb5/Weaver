# Baseline scale search

All compared models use a five-level S/M/L/XL/XXL scale family. The selected
checkpoint is determined by validation performance, not by fixing every model
to the same parameter count.

## Scale definitions

| Model | S | M | L | XL | XXL | Selected |
|---|---|---|---|---|---|---|
| FourCastNet / AFNO | depth 12, width 768 | depth 16, width 1024 | depth 24, width 1024 | depth 24, width 1536 | depth 24, width 2048 | XL fine-tuned |
| Pangu-Weather | embed 512 | embed 768 | embed 1152 | embed 1280 | embed 1536 | L |
| GraphCast | hidden 512, depth 16 | hidden 768, depth 16 | hidden 768, depth 24 | hidden 1024, depth 24 | hidden 1536, depth 24 | L |
| Stormer | hidden 768, depth 12 | hidden 1024, depth 16 | hidden 1024, depth 24 | hidden 1280, depth 24 | hidden 1536, depth 24 | L |
| ARROW | hidden 512, depth 8 | hidden 768, depth 12 | hidden 1024, depth 16 | hidden 1024, depth 24 | hidden 1536, depth 24 | L |
| VA-MoE | hidden 512, depth 8 | hidden 768, depth 12 | hidden 1024, depth 16 | hidden 1024, depth 24 | hidden 1536, depth 24 | L |
| WEAVER | hidden 512, depth 12, `d_ch=64` | hidden 768, depth 16, `d_ch=96` | hidden 1024, depth 24, `d_ch=128` | hidden 1280, depth 32, `d_ch=160` | hidden 1536, depth 32, `d_ch=192` | L |

## Configuration families

| Model | Scale configs | Selected config |
|---|---|---|
| FourCastNet / AFNO | `scale_search/configs/scan_afno_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/fourcastnet.yaml` |
| Pangu-Weather | `scale_search/configs/scan_pangu_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/pangu.yaml` |
| GraphCast | `scale_search/configs/scan_graphcast_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/graphcast.yaml` |
| Stormer | `scale_search/configs/scan_stormer_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/stormer.yaml` |
| ARROW | `scale_search/configs/scan_arrow_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/arrow.yaml` |
| VA-MoE | `scale_search/configs/scan_vamoe_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/vamoe.yaml` |
| WEAVER | `scale_search/configs/scan_weaver_{s,m,l,xl,xxl}.yaml` | `scale_search/selected/configs/weaver.yaml` |

All configurations use the same `128 x 256` input grid. Each model retains its
own patch size, connectivity, routing, and inference design.

## Selected checkpoints

| Model | Selected scale | Checkpoint |
|---|---|---|
| FourCastNet / AFNO | XL fine-tuned | `epoch_049.ckpt` |
| Pangu-Weather | L | `epoch_084.ckpt` |
| GraphCast | L | `epoch_096.ckpt` |
| Stormer | L | `epoch_098.ckpt` |
| ARROW | L | `epoch_099.ckpt` |
| VA-MoE | L | `epoch_088.ckpt` |
| WEAVER | L | `weaver_weights.ckpt` |

Selected parameter counts are reported in `BASELINE_COMPUTE.md`.
