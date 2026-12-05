# Selected baseline compute

All measurements use one H100 GPU, batch size one, FP16 autocast, and the
confirmed paper checkpoint for each model. Forward FLOPs are measured from
live module hooks on the actual tensor shapes. Latency is model-call latency
at batch one.

GraphCast uses an edge-centric processor: its 24 processor blocks run edge
MLPs over about 327,660 directed mesh edges. The edge `fc1` and `fc2` paths
account for about 148 T of its 168.7 T module-hook total, which explains its
larger module-level count.

## Model call

| Model | Parameters | Module-hook FLOPs (T) | Model-call latency |
|---|---:|---:|---:|
| FourCastNet / AFNO | 495.2M | 7.436T | 0.060s |
| Pangu-Weather | 856.3M | 8.573T | 0.041s |
| GraphCast | 434.4M | 168.653T | 0.564s |
| Stormer | 468.8M | 11.555T | 0.063s |
| ARROW | 2.193B | 3.860T | 0.043s |
| VA-MoE | 408.4M | 1.934T | 0.035s |
| WEAVER | 3.313B | 35.295T | 0.368s |

## Training budget

All selected runs use 16 H100 GPUs. Capacity selection used the following
maximum epoch budgets:

| Model | Maximum epochs | Selected checkpoint |
|---|---:|---|
| FourCastNet / AFNO | 50 | epoch 49 |
| Pangu-Weather | 100 | epoch 84 |
| GraphCast | 100 | epoch 96 |
| Stormer | 100 | epoch 98 |
| ARROW | 100 | epoch 99 |
| VA-MoE | 100 | epoch 88 |
| WEAVER | 100 | `weaver_weights.ckpt` |
