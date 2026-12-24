# Data

The SolDef_AI images and annotations are **not** included here. Get them from the dataset's authors
through the paper: Fontana et al. (2024), <https://doi.org/10.3390/jmmp8030117>.

Place or link the extracted archive so that this layout exists:

```
data/raw/SolDef_AI/Dataset/<case study>/<component>/<view>[/<setup>]/*.jpg
data/raw/SolDef_AI/Labeled/*.jpg + *.json
```

`data/splits/` holds only image names. The splits are by component group, never by image, and
`Phase_1_Baseline/src/prepare_dataset.py` rebuilds them.
