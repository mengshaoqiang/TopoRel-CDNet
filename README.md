# TopoRel-CDNet

**Terrain-Conditioned Reliability-Aware Multimodal Change Detection for Earthquake-Induced Landslide Mapping**

TopoRel-CDNet segments coseismic landslides from paired ascending and descending Sentinel-1 observations, paired Sentinel-2 observations, and terrain. Predictions are evaluated against inventories under a positive–unlabeled protocol.

## Network architecture

- **MST-Encoder** encodes shared-weight pre-event and post-event features separately for each sensor stream.
- **MTCE** encodes elevation, slope, cyclic aspect and local elevation range at three scales.
- **TC-RCF** combines log reliability priors and a bounded learned correction, with availability masking before modality fusion.
- **MSRD** decodes the multiscale fused representations to full-resolution logits.

The model evaluates the center 64 × 64 pixels of a 128 × 128 input. The 32-pixel halo is clipped to the relevant geographic strip. The release includes the ordinary gate, quality concatenation, quality-only, mask-only and concatenation-plus-gate experimental controls.

## Repository structure

| Path | Purpose |
| --- | --- |
| configs/ | Hualien training, Luding independent training, and frozen Luding transfer templates |
| data/ | Placeholder for locally acquired inputs |
| toporel_cdnet/models/ | Network, quality-constrained fusion and ablation models |
| toporel_cdnet/data/ | Aligned raster loader, terrain and observation prior computation |
| toporel_cdnet/protocol.py | Spatial patching, nnPU objective, metrics and mosaicking |
| toporel_cdnet/cli.py | Data checks, training, evaluation, inference and transfer |
| tests/ | Small CPU checks with generated tensors |

## Installation

Use a clean Python 3.9+ environment. Install PyTorch for the local CUDA driver when a GPU is available, then install the remaining dependencies with pip.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Data preparation

Edit a YAML template and run commands from the repository root. Raster paths are relative to that working directory. Supply aligned 20 m GeoTIFFs using EPSG:32651 for Hualien or EPSG:32648 for Luding. CRS, affine transform, shape, and band counts must match. Set NoData in the source rasters.

- Each Sentinel-1 file has post-event VV, post-event VH, and their two post-minus-pre differences.
- Sentinel-2 has six post-event bands (B2, B3, B4, B8, B11, B12), their six post-minus-pre differences, dNDVI, dNBR, and pre-/post-event clear observation counts.
- Terrain uses elevation in meters and slope in degrees. A two-band terrain file or two one-band files is supported.
- The inventory raster has value 1 on mapped coseismic landslides. Supply the original event-specific survey and exclusion rules through the eligibility and partition rasters.
- The partition raster uses 0 for excluded pixels, 1 for training, 2 for validation, and 3 for testing. Use the frozen 1,000 m spatial split to reproduce the paper protocol. The target-only workflow uses a binary eligible-support raster.
- The CLI reconstructs time pairs, derives terrain attributes and reliability priors, and estimates normalization on training pixels. For exact historical reproduction, provide the corresponding aligned products and split files.

```bash
python -m toporel_cdnet.cli prepare --config configs/hualien.yaml --output runs/inputs
```

## Model training

The Hualien configuration uses 300 updates. The Luding independent-training configuration uses 1,200 updates with validation every 100 updates. Training uses AdamW, the archived nnPU risk, validation AP for checkpoint selection, and validation F1 for selecting the cutoff.

```bash
python -m toporel_cdnet.cli train --config configs/hualien.yaml --output runs/hualien --seeds 42 2026 3407
python -m toporel_cdnet.cli train --config configs/hualien.yaml --output runs/hualien_concat --mode Concat
```

Use the modes Full, Concat, Ordinary, Quality-only, Mask-only and Concat+Gate for the fusion ablations. CUDA uses bfloat16 autocasting. Use a compatible GPU for reproducing the training protocol. The CLI also accepts --device cpu for small checks.

## Model evaluation

```bash
python -m toporel_cdnet.cli evaluate --config configs/hualien.yaml --checkpoint runs/hualien/seed42.pt --output runs/hualien_test
python -m toporel_cdnet.cli transfer --config configs/luding_transfer.yaml --checkpoint runs/hualien/seed42.pt --output runs/luding_transfer
```

Both commands preserve the checkpoint threshold and normalization. Transfer uses the frozen source network on the target support. Inference exports probabilities, a thresholded mask and evaluation support. Evaluation additionally reports inventory agreement. For scoring-free prediction, choose the inference command and omit labels from the raster configuration.

The package contains the proposed model and its verified internal fusion controls. External baseline repositories and the historical paper-figure pipeline are outside this release. Project licensing is pending the authors' decision.
