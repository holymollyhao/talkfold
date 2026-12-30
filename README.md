<p align="center">
  <img src="assets/talkfold_showcase.gif" width="100%" alt="Animated comparison of unsteered predictions (orange) and natural-language TalkFold steering (blue) across six targets: Hsp21 cage assembly, F₁-ATPase shaft rotation, CCR5 TM3–TM6 continuous opening, PaMsbA flippase occlusion, Na⁺,K⁺-ATPase E1 switching, and Glucokinase-1 lid opening.">
</p>

TalkFold steers a pretrained co-folding model toward a conformation described in natural language. A language model translates the instruction into distance constraints. TalkFold then updates the pair representation in the final recycle and samples new 3D structures with the model weights frozen.

## News

- **2026-12-29**: Paper available on [arXiv (2612.45825)](https://arxiv.org/abs/2612.45825).

## Installation

The [notebook](examples/ccr5.ipynb) uses Linux, an NVIDIA GPU, bubblewrap, an authenticated Codex CLI and [PyMOL](https://github.com/schrodinger/pymol-open-source) on your PATH for rendering. Download [Boltz-2](https://huggingface.co/boltz-community/boltz-2/tree/main) and place `boltz2_conf.ckpt` and the extracted `mols/` directory in `~/.boltz/`.

```bash
git clone https://github.com/holymollyhao/talkfold.git
cd talkfold
bash scripts/setup_env.sh --component boltz2 --venv .venv
source .venv/bin/activate
python -m pip install jupyterlab matplotlib
jupyter lab examples/ccr5.ipynb
```

## Example

> Adopt the active GPCR conformation.

The [notebook](examples/ccr5.ipynb) passes an editable natural-language `prompt` with CCR5's sequence and MSA while keeping TalkFold's system prompt fixed. Edit `prompt` and re-run both cells to test a different instruction in its own output directory.

![Intracellular view of CCR5 before and after steering toward the active state](assets/ccr5.png)

Top-ranked predictions by model confidence in the same orientation and scale. TM6 (orange before steering, blue after steering) swings outward from TM3; the dashed line marks the Cβ–Cβ distance between positions 3.50 and 6.30.

## Models

| Model | Code | Parameters |
|---|---|---|
| Boltz-2 | [v2.2.1](https://github.com/jwohlwend/boltz/tree/v2.2.1) | [boltz2_conf.ckpt](https://huggingface.co/boltz-community/boltz-2/blob/main/boltz2_conf.ckpt) |
| Mol-1 | [Molence](https://github.com/molence/Mol-1) | [mol-1-base.pt](https://github.com/molence/Mol-1#weights-and-data) |
| Protenix | [v2.0.0](https://github.com/bytedance/Protenix/tree/v2.0.0) | [protenix-v2.pt](https://github.com/bytedance/Protenix/blob/v2.0.0/protenix/web_service/dependency_url.py) |
| OpenDDE | [Aureka Research](https://github.com/aurekaresearch/OpenDDE) | [OpenDDE v2](https://huggingface.co/aurekaresearch/OpenDDE/tree/main/checkpoints/v2) |
| OpenFold3 | [0.4.5](https://github.com/aqlaboratory/openfold-3/tree/0.4.5) | [of3-p2-155k.pt](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html) |
| ESMFold2 | [esm v3.4.0](https://github.com/Biohub/esm/tree/v3.4.0) | [ESMFold2](https://huggingface.co/biohub/ESMFold2) · [ESMC-6B](https://huggingface.co/biohub/ESMC-6B) |

## Evaluation

The [ConforNets GPCR benchmark](data/gpcr/README.md) includes paired active and inactive structures, evaluation instructions and Mol-1 results for 50 receptors.

## Citation

```bibtex
@misc{kim2026talkfold,
  title={TalkFold: Steering Pretrained Co-folding Models with Frontier Language Models},
  author={Taewon Kim and Hyosoon Jang and Sungsoo Ahn},
  year={2026},
  eprint={2612.45825},
  archivePrefix={arXiv},
  primaryClass={q-bio.BM},
  url={https://arxiv.org/abs/2612.45825},
}
```

## License

Licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
