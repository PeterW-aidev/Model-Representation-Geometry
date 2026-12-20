# Model Representation Geometry

Exploratory research on geometric structure in neural network representations,
with an emphasis on model alignment, feature transfer, and interpretability.

## Research directions

| Direction | Methods | Evaluation |
| --- | --- | --- |
| [Representation alignment](representation_alignment/) | PCA, orthogonal Procrustes, ridge regression, CCA, CKA, SVCCA and RSA | Cross-model and multilingual retrieval; linear-probe transfer |
| [Cross-modal feature transfer](cross_modal_transfer/) | Vision/text feature mapping, class prototypes, cross-encoder alignment | Visual prototype classification; synthetic-image detection probes |
| [Concept ablation](concept_ablation/) | SVD of class-mean directions and orthogonal subspace projection | Fixed linear readouts before and after projection |

The work investigates how representations relate across independently trained
models and how their geometric properties can be examined with controlled
linear-algebraic methods. The selected research scripts use model families
including Llama, Qwen, Mamba, Pythia, GPT-2, DINO and CLIP.

## Repository structure

```text
Model-Representation-Geometry/
├── representation_alignment/
├── cross_modal_transfer/
├── concept_ablation/
├── requirements.txt
└── README.md
```

Each direction contains a short README, portable core methods, a synthetic
example, and selected historical scripts under `experiments/`.

## Quick start

Install the dependencies for the portable CPU examples from the repository root:

```bash
python -m pip install -r requirements.txt
python representation_alignment/demo.py
python cross_modal_transfer/demo.py
python concept_ablation/demo.py
```

The examples exercise paired feature alignment, prototype classification, and
orthogonal projection on synthetic arrays. They are implementation checks,
not reported empirical model or benchmark results.

## Research scope

This repository contains selected implementations and exploratory experiments for research review. The historical
experiment snapshots preserve the computational workflow, but some local
helpers, models, cached representations and original results are not
distributed. Their complete runtime environments have not been reconstructed.
Each research direction documents its evaluation limitations separately. The portable examples are adapted from the original methods to make their computational operations easy to inspect without a GPU.

The alignment and probe experiments investigate relationships between
representations and readouts; they do not establish general knowledge
acquisition, an improvement in model generation, or irreversible concept removal.
