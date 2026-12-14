# Open-set dermatological captioning from scarce expert annotation

Reference implementation for the paper. A large general-purpose model captions
public images in a tagged format, a smaller deployable model learns from those
captions, and a small set of dermatologist-written captions adapts it to one
clinic's style. *Concept Match* scores the tagged components directly.

## Install

```bash
pip install -e .
export OPENAI_API_KEY=...     # only for caption generation and tag insertion
```

## Use

Copy `config/default.yaml`, point `paths.root` at your data, then:

```bash
dermcap split                                   # partition and deduplicate
dermcap caption --split train                   # stage one supervision
dermcap train --train stage1.json --name stage1
dermcap train --train expert.json --name stage2 --init-from checkpoints/stage1/last.ckpt
dermcap evaluate --data test.json --name test --checkpoint checkpoints/stage2/best.ckpt
```

Scoring alone needs no model:

```python
from dermcap import score
score("<d>Multiple</d> <c>papules</c> on the <l>cheeks</l>.",
      "<d>Multiple</d> <c>papules</c> on both <l>cheeks</l>.")
```

## Layout

| | |
|---|---|
| `dermcap/tagging.py` | reading and checking the inline tags |
| `dermcap/metrics/` | *Concept Match*, discriminative range, MACS, bootstrap |
| `dermcap/data/` | splitting, perceptual deduplication, supervision |
| `dermcap/model/` | LoRA fine-tuning, generation, checkpoint selection |
| `dermcap/analysis/` | the tables and statistics reported in the paper |
| `config/default.yaml` | every path and hyperparameter |

## Reproducing the reported numbers

| paper | call |
|---|---|
| Table 1 and Table 2 | `analysis.discriminative_table`, `analysis.macs_table` |
| Section 2.1 component F1 | `metrics.concept_match.f1_batch` |
| Section 2.2 pretraining effect | `metrics.reference_points.two_level_bootstrap` |
| Section 2.3 component ROC | `metrics.agreement.component_roc` |
| Section 2.5 backend agreement | `analysis.backend_table` |
| Section 2.6 skin tone | `analysis.tone_association` |
| Section 2.7 clinical retention | `analysis.retention` |

Monk skin tone labels come from `data.skin_tone.label_many`. Bootstraps take
the seed and replicate count used in the paper as their defaults.

## Data and weights

No data is included. Sources and availability are stated in the paper. The
released model is at
<https://huggingface.co/haic-hmgu/dermatology-captioning-12b>.

## Tests

```bash
pytest
```
