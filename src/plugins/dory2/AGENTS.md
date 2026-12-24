# Dory 2.0 4B

The 52 physical layers run as 14 input layers, 24 layers visited 1–4 times and 14 output layers. Each visit owns its attention or GDP state. Only weights repeat. The pass count comes from the pack or the existing per-model `n_recurrent_loops` config override.

- [NetProjects MLX 8-bit](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit) uses `block_types`, two passes and affine groups of 64. [NVIDIA BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) uses `layer_types`, four passes and a singleton middle axis on convolution weights.
- Keep the three GDP updates ordered. The state is FP32, the three history rows are raw projected BF16 inputs. A partial prompt-lookup acceptance needs both at the same position.
- The extra 8-bit down-projection layout skips only blocks whose squared ReLU inputs are all zero. Keep the serial reduction order during verification.
- Run `tests/test_dory2.sh` with the NetProjects pack under a model root. The fixed greedy tokens and score margins come from its MLX-LM implementation at `cf2d5f1968c34d62e5359e719acfa1775aea02c5`. `tests/dory2_kernels.py` checks the kernels against MLX and MLX-LM with nonzero initial state.
