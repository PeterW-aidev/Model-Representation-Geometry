# LLM Concept Ablation

Exploratory mechanistic-interpretability research on the effect of projecting
class-discriminant directions out of hidden-state representations.

## Research question

How does a linear readout respond when a supervised low-rank subspace is removed
from a representation? How can a matched random subspace serve as a control?

## Methods

For labeled training representations, class means are centered and decomposed
with SVD. The leading right singular directions define a candidate discriminant
subspace. An orthogonal projection subtracts the component of an activation along
that basis. The portable example verifies the projection identity on synthetic
data; it does not access a language model.

The retained research snapshot illustrates activation extraction, forward-hook
intervention and fixed-probe measurement on a locally held model.

## Run the small CPU example

From this repository's root, use a Python environment with the listed dependencies:

```bash
python -m pip install -r requirements.txt
python demo.py
```

The example uses synthetic arrays to exercise the mathematical implementation.
It is not an empirical result from a language model or vision benchmark.

## Scope of this repository

This is a curated public research-code subset, not the full historical training environment.
`core.py` and `demo.py` are portable examples adapted from the selected methods.
`experiments/` contains cleaned research-script snapshots; their original model-loading,
cache management and experimental workflow are retained for inspection. Some external
helpers, model weights, cached activations and results are not distributed, so these
snapshots are not advertised as directly reproducible. The indicative
`requirements-experiments.txt` lists major packages, not a verified environment lockfile.
No historical benchmark scores are claimed here.

## Selected research script

| File in `experiments/` | Purpose |
| --- | --- |
| `geom_ablate.py` | Exploratory measurement of how class-discriminant subspace projection affects fixed linear readouts in a locally held language model. |

## Evaluation limitations

- A decrease in a fixed probe's accuracy only establishes a change in that
  readout. It does not demonstrate irreversible concept removal or changes in
  natural-language generation.
- Independent readout recovery and matched-rank controls remain necessary for
  stronger conclusions.
- The original script references undistributed `config.py` and
  `geom_common.py` helpers and local Qwen model weights.
