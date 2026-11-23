<div align="center">


# callmefair: Automating Intersectional Bias Search and Mitigation for Fair Healthcare AI
</div>

<h3 align="center">
  <a href="https://www.sciencedirect.com/science/article/pii/S1746809426023554">Paper</a> |
  <a href="https://callmefair.readthedocs.io/en/latest/">Documentation</a> |
  <a href="https://aisel.aisnet.org/amcis2025/intelfuture/intelfuture/46/">FairHealthGrid (AMCIS 2025)</a>
</h3>

<br><br>


## Table of Contents:
1. [Overview](#overview)
2. [News](#news)
3. [Getting Started](#start)
4. [Complementary work: FairHealthGrid](#fairhealthgrid)
5. [Citation](#citation)
6. [License](#license)
7. [Related Resources](#resources)

## Overview <a name="overview"></a>
This repository is the code for **callmefair**, described in our paper *callmefair: Automating intersectional bias search and mitigation for fair healthcare AI* (Biomedical Signal Processing and Control, 2027, [doi:10.1016/j.bspc.2026.111797](https://doi.org/10.1016/j.bspc.2026.111797)). The paper is the main reference for the methods and results in this repository.

Algorithmic bias in healthcare machine learning (ML) frequently shows up along overlapping social dimensions, like gender, race, and age, leading to layered disadvantages that approaches looking at just one attribute at a time tend to miss. To tackle this, we present a flexible, model-agnostic framework built specifically to uncover, measure, and reduce intersectional bias in healthcare AI systems. The framework brings together five fairness metrics that have low mutual correlation, combining them into a single composite fairness score (denoted as 𝓕) that can capture disparities not only within individual groups but also across combinations of sensitive attributes. Using a multi-dimensional grid search, we systematically test various ML models alongside different bias-mitigation strategies, with explicit attention to how well they perform on intersectional subgroups. To help practitioners make informed choices, we map the trade-offs between fairness and accuracy in visual fairness–accuracy landscapes. We test our approach on two real-world tabular healthcare datasets, quantifying fairness and predictive performance across complex subgroup intersections. Across both datasets, pairwise intersections reveal compounded unfairness exceeding single-attribute levels (𝓕 reaching 1.00 for several two-way combinations, with raw 𝓕 up to 4.47), even when individual attributes remain below critical thresholds. The framework identifies mitigations that improve fairness by up to 77.3% at the pairwise level. The rate of favorable fairness–accuracy configurations drops sharply as intersectional complexity increases (from 21.8%–33.0% for single attributes to 4.5%–10.9% for pairwise intersections), confirming that compounded bias demands dedicated multi-dimensional evaluation. Our results demonstrate that some bias-mitigation techniques boost fairness for single or pairwise attributes but can actually worsen inequities when more dimensions of identity overlap.

The grid search, composite fairness score and trade-off map build on our earlier conference paper, FairHealthGrid (AMCIS 2025), summarised [below](#fairhealthgrid).

## News <a name="news"></a>
**`2026/11`** callmefair published in *Biomedical Signal Processing and Control* ([paper](https://www.sciencedirect.com/science/article/pii/S1746809426023554)).

**`2025/1/6`** FairHealthGrid accepted at AMCIS 2025.

## Getting Started <a name="start"></a>
To install and use callmefair, follow these steps:

Requires Python 3.11+. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install "callmefair[dl]"
```

See the [documentation](https://callmefair.readthedocs.io/en/latest/) for installation details (macOS, CUDA), guides and the API reference.

Example notebooks (run in order) are in [`examples/notebooks/`](https://github.com/enemy537/callmefair/tree/main/examples/notebooks); raw data for reproducing their preprocessing is described in `examples/data/raw/README.md`.

## Complementary work: FairHealthGrid <a name="fairhealthgrid"></a>

*This section summarises our earlier conference paper, [FairHealthGrid: A Systematic Framework for Evaluating Bias Mitigation Strategies in Healthcare Machine Learning](https://aisel.aisnet.org/amcis2025/intelfuture/intelfuture/46/) (AMCIS 2025). Its grid search, composite fairness score and trade-off map are part of callmefair. The numbers it reports were produced with earlier code; see the [changelog](https://callmefair.readthedocs.io/en/latest/changelog.html) for fixes since then.*

FairHealthGrid combines grid search with a composite fairness score, incorporating fairness metrics weighted by risk tolerances. As output, it presents a trade-off map concurrently evaluating accuracy and fairness, categorizing solutions (model + bias mitigation) into regions: Win-Win, Good, Poor, Inverted, or Lose-Lose. It was applied to three healthcare datasets.

### Key findings

Our evaluation across three healthcare datasets reveals that **preprocessing and in-processing strategies offer the best balance between fairness and accuracy**, while multi-stage bias mitigation approaches risk over-correction. The framework demonstrates significant variability in bias mitigation effectiveness across different healthcare applications, highlighting the absence of universal solutions.

### Contributions

1. **Systematic Evaluation Framework**: Exhaustive grid search optimization for model-strategy combinations in healthcare AI
2. **Unified Fairness Score (𝓕)**: Integrates five fairness metrics with risk tolerances for comprehensive bias assessment
3. **Interpretable Trade-off Maps**: Context-driven model selection through fairness-accuracy visualization

### Framework benefits

- **Model-agnostic design** enabling evaluation across diverse ML architectures
- **Context-specific evaluations** prioritizing datasets with sensitive attributes
- **Actionable insights** for clinical deployment decisions
- **Systematic methodology** for selecting appropriate bias mitigation strategies

### Limitations

FairHealthGrid evaluated single protected attributes. The callmefair paper extends this to pairwise intersections; higher-order (three or more attributes) intersections remain future work.


![Pipeline](https://raw.githubusercontent.com/enemy537/callmefair/main/figures/pipeline.png)

*Figure 1 (FairHealthGrid): Proposed approach consists of three main stages: (A) Grid Search, where multiple machine learning models (ML) and bias mitigation (BM) strategies are evaluated; (B) Computation of the Combined Fairness Score (𝓕), aggregating multiple fairness measures to quantify bias; and (C) Fairness Trade-off Mapping, which utilizes the baseline fairness score 𝓕baseline and naive mutation strategies (𝓕10–𝓕100) to generate a trade-off curve. The final trade-off map categorizes models into trade-off regions.*


## Citation <a name="citation"></a>

If you use callmefair, please cite our paper:

```bibtex
@article{paiva2027callmefair,
  title   = {callmefair: Automating intersectional bias search and mitigation for fair healthcare AI},
  author  = {Paiva, Pedro and Dehghani, Farzaneh and Gavrilov, Artemy and Bento, Mariana},
  journal = {Biomedical Signal Processing and Control},
  volume  = {131},
  pages   = {111797},
  year    = {2027},
  doi     = {10.1016/j.bspc.2026.111797},
  url     = {https://www.sciencedirect.com/science/article/pii/S1746809426023554}
}
```

If you use the grid search, composite fairness score or trade-off map, please also cite FairHealthGrid:

```bibtex
@inproceedings{paiva2025fairhealthgrid,
  title     = {FairHealthGrid: A Systematic Framework for Evaluating Bias Mitigation Strategies in Healthcare Machine Learning},
  author    = {Paiva, Pedro and Dehghani, Farzaneh and Anzum, Fahim and Singhal, Mansi and Metwali, Ayah and Gavrilova, Marina and Bento, Mariana},
  booktitle = {31st Americas Conference on Information Systems (AMCIS 2025)},
  publisher = {Association for Information Systems},
  year      = {2025},
  url       = {https://aisel.aisnet.org/amcis2025/intelfuture/intelfuture/46/}
}
```

## License <a name="license"></a>
MIT; see [LICENSE](LICENSE).

## Related Resources <a name="resources"></a>
- [Related Literature](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2024.1434421/full) (ai2lab)
- [Web Content](https://d2l.ai/)
