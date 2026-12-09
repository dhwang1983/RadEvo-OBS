<h1 align="center">RadEvo-OBS</h1>

<p align="center">
  <b>Decipher Like an Epigraphist: Open-World Compositional Reasoning over Oracle Bone Radicals</b><br>
  <i>AAAI Conference on Artificial Intelligence (AAAI), 2027</i>
</p>

<p align="center">
  Hetao Wu · Da-Han Wang<sup>*</sup><br>
  Fujian Key Laboratory of Pattern Recognition and Image Understanding<br>
  School of Computer and Information Engineering, Xiamen University of Technology<br>
  <sub><sup>*</sup>Corresponding author: <a href="mailto:wangdh@xmut.edu.cn">wangdh@xmut.edu.cn</a></sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-1f6feb" alt="AAAI 2027">
  <img src="https://img.shields.io/badge/characters-1%2C781-2da44e" alt="1,781 characters">
  <img src="https://img.shields.io/badge/radicals-346-2da44e" alt="346 radicals">
  <img src="https://img.shields.io/badge/knowledge%20base-88%2C891%20entries-2da44e" alt="88,891 entries">
  <img src="https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey" alt="CC BY-NC 4.0">
</p>

<p align="center">
  <a href="#the-radevo-obs-dataset">Dataset</a> ·
  <a href="dataset/README.md">Data card</a> ·
  <a href="#the-decipherment-framework">Code</a> ·
  <a href="#citation">Citation</a>
</p>

> **Accepted at AAAI 2027.** This repository hosts **RadEvo-OBS**, the radical-centric knowledge resource
> introduced in the paper, and the code of the decipherment framework built on it.

## News

- **2026-12** The RadEvo-OBS dataset and the code of the decipherment framework are released.
- **2026-11** The paper is accepted at AAAI 2027.

## Overview

About 3,000 of the 4,500 known oracle bone script (OBS) characters remain undeciphered. An epigraphist reads an
unknown character by taking it apart: familiar radicals are recognised in an unfamiliar arrangement, and each
candidate reading is weighed by what those radicals mean and where they sit. Existing datasets cannot support
this kind of reasoning. They offer isolated glyph images, at best with partial radical labels, and none
records the structure, the semantics, and the evolution of the script in one place.

**RadEvo-OBS** turns that expert knowledge into data. It is built on the deciphered inventory of
[HUST-OBC](https://github.com/Yuliang-Liu/Open-Oracle) and covers 1,781 characters and the 346 radicals that
compose them, in three complementary layers: **structure**, how every character is composed; **semantics**,
what each radical means and how it looks; and **evolution**, how oracle radicals connect to the modern script.
Together the three layers hold what an epigraphist knows before seeing an unknown glyph.

## The RadEvo-OBS dataset

| Part | What it records | Size |
|---|---|---|
| **Structure** | For every character: the complete, ordered sequence of oracle-native radicals with repeat counts, the IDS sequence and compositional layout, and the position and orientation of each radical | 1,781 characters · 4,052 radical instances |
| **Semantics** | For every radical: its glyph form, a paleographic gloss of its pictographic origin, its typical role in composition, and a structured description of its visual form | 346 radicals |
| **Evolution** | A quantitative radical-evolution atlas built by corpus-level alignment: persistence rates and modern descendant families, with the per-character alignments and the inverse atlas | 346 radicals · 1,779 aligned characters |
| **Knowledge base** | A compositional knowledge base over the complete inventory of modern Chinese characters, in two tiers | 1,781 + 87,110 entries |
| **Protocol** | The zero-shot split, variant-writing groups, and image indices for HUST-OBC and EVOBC | 1,425 / 356 classes |

Comparison with existing OBS resources:

| Dataset | Radical annotation | Orientation | Layout | Semantics | Evolution |
|---|---|---|---|---|---|
| HUST-OBC | × | × | × | × | × |
| EVOBC | × | × | × | × | character-level |
| PD-OBS | single label | × | × | free-form | × |
| ACCID | multi-label | × | ✓ | × | × |
| **RadEvo-OBS** | **ordered sequence** | ✓ | ✓ | **structured** | **radical-level** |

### Structure

Oracle bone script and the modern characters descended from it differ substantially in structure, so indexing
an oracle form by modern components loses part of its composition. The radical set is not the whole story
either: the layout itself is meaningful. The character 牢 (*pen*, livestock enclosed in a shelter) writes
*roof* over *ox*, and it is this arrangement that carries the meaning of the word. RadEvo-OBS therefore
annotates the composition as it is inscribed. Every deciphered character receives its complete, ordered
sequence of oracle-native radicals, with the corresponding IDS sequence, repeat counts, and a coarse
compositional layout; and because the arrangement of oracle characters is chiral and mobile, the position and
orientation of each radical are recorded as well.

```json
{
  "id": "1051", "char": "牢",
  "radicals": ["宀", "牛"],
  "layout": "⿴", "layout_type": "full-surround", "ids": "⿴宀牛",
  "placement": [
    {"radical": "宀", "position": "外框", "position_code": "outer",  "orientation": "圈栏形，下开口，两壁下延"},
    {"radical": "牛", "position": "中",   "position_code": "center", "orientation": "角朝上"}
  ]
}
```

### Semantics

Candidates that share a radical set cannot be told apart by composition alone, so decipherment has to reason
about what radicals *mean*, not only what they look like. Each of the 346 radicals carries a paleographic
gloss of its pictographic origin, its typical role in composition, and a structured description of its visual
form, together with an exemplar glyph.

```json
{
  "id": "R001", "radical": "又",
  "gloss": "右手，正面朝南时位于身体西侧的那只手",
  "role": "表示/与右手、手部动作相关，常由“右手”本义引申到持握、操作或劳作等意义。",
  "visual_form": "甲骨文中像一只五指朝左的手，以三指代五指，整体呈右手之形。"
}
```

*Hand* 又 is glossed as the right hand; as a component it denotes manual action such as grasping and handling;
and it is inscribed as a hand whose three fingers stand for five.

### Evolution

The evolution layer is a quantitative **radical-evolution atlas** built by corpus-level alignment: for each
deciphered character, its oracle-native radical sequence is aligned with its modern decomposition, so every
oracle radical accumulates a record of where it persists and what it became. Aggregated over the inventory,
each radical receives a *persistence rate* and a family of modern descendants. The evolution is strikingly
asymmetric: *hand* 又 persists in barely a tenth of its descendants and splits into seven modern radicals
(扌, 寸, 廾, 𠂇, 爫, …), while *woman* 女 survives largely intact (persistence 0.81).

<p align="center"><img src="assets/atlas.png" width="78%" alt="The radical-evolution atlas"></p>
<p align="center"><sub>The radical-evolution atlas: persistence rates and modern descendant families recovered by corpus-level alignment.</sub></p>

Read forward, the atlas propagates oracle evidence to modern candidates during ranking. Read backward, it
traces modern radicals to their oracle ancestors, which enables candidate-specific glyph synthesis: the glyph
a character would have if it existed in oracle bone script.

<p align="center"><img src="assets/synthesis.png" width="62%" alt="Candidate-specific glyph synthesis"></p>
<p align="center"><sub>Candidate-specific glyph synthesis through the inverse atlas.</sub></p>

### A knowledge base that spans the whole script

The annotation is embedded into a compositional knowledge base derived from the standard IDS dictionary and
covering the complete inventory of modern Chinese characters. The 1,781 entries with recorded oracle forms
carry the expert decomposition (*oracle tier*); the other 87,110 entries remain reachable through the
evolution atlas (*modern tier*), and 56,152 of them map completely onto oracle radicals. The candidate space
of a decipherment system built on RadEvo-OBS is therefore the whole script.

### Using the dataset

The dataset is plain JSON; the tools need nothing beyond Python 3.8+.

```bash
git clone https://github.com/dhwang1983/RadEvo-OBS.git
cd RadEvo-OBS/dataset

python tools/validate.py                 # checksums, cross-layer consistency, statistics
python tools/quickstart.py 牢            # one character across the three layers
python tools/quickstart.py --rank 宀 牛   # rank the knowledge base against a set of radicals
```

```python
import gzip, json

chars    = json.load(open("dataset/structure/characters.json", encoding="utf-8"))
radicals = {r["radical"]: r for r in json.load(open("dataset/semantics/radicals.json", encoding="utf-8"))}
atlas    = {a["radical"]: a for a in json.load(open("dataset/evolution/atlas.json", encoding="utf-8"))}
with gzip.open("dataset/knowledge_base/kb_unified.jsonl.gz", "rt", encoding="utf-8") as f:
    kb = [json.loads(line) for line in f]
```

Field-by-field documentation, statistics, and the annotation procedure are in the
**[data card](dataset/README.md)**.

## The decipherment framework

The paper builds a three-stage decipherment framework on RadEvo-OBS. Each stage answers one question an
epigraphist would ask and consults one part of the resource.

<p align="center"><img src="assets/framework.png" width="100%" alt="Framework overview"></p>

| Stage | Question | What it does | Code |
|---|---|---|---|
| Radical discovery | What radicals are present? | A DINOv2 backbone with a Query2Label head predicts the presence of each of the 346 radicals, anchored to multimodal prototypes (Eq. 1–2) | `radevo/recognizer.py` |
| Compositional hypothesis generation | How should they be composed? | The Composition Matching Score ranks the knowledge base (Eq. 3); for the shortlist, candidate glyphs are synthesized through Atlas⁻¹ (Eq. 4), compared with the query by the verifier ψ (Eq. 5), and the two scores are fused (Eq. 6) | `radevo/cms.py` · `atlas.py` · `synthesis.py` · `verify.py` · `fusion.py` |
| Interpretable decipherment | Is the composition supported? | A frozen LLM audits the evidence card inside ambiguity groups and returns a source-tagged report with a verdict: commit, open, or defer | `radevo/audit.py` |

Only the recognizer and the verifier ψ are learned. Everything downstream is a symbolic inference-time
procedure.

### Setup

```bash
pip install -r requirements.txt          # PyTorch >= 2.1, transformers, Pillow, NumPy
```

**Benchmark images.** No rubbings are distributed with this repository. Download
[HUST-OBC](https://github.com/Yuliang-Liu/Open-Oracle) and
[EVOBC](https://github.com/RomanticGodVAN/character-Evolution-Dataset) from their maintainers and point to them:

```bash
export HUST_OBC_ROOT=/path/to/HUST-OBC/deciphered      # default: datasets/HUST-OBC/deciphered
export EVOBC_ROOT=/path/to/EVOBC                       # default: datasets/EVOBC
```

**Models.** Trained models are not distributed. `bash run.sh train` trains the recognizer and the verifier and
writes them to `checkpoints/`.

### Run

```bash
bash run.sh check     # verify the dataset
bash run.sh train     # train the recognizer and the verifier
bash run.sh demo      # decipher the 30 undeciphered case-study glyphs of HUST-OBC
bash run.sh eval      # zero-shot evaluation on HUST-OBC and EVOBC
```

The three stages run in one pass. `scripts/decipher.py` takes glyph images, discovers their radicals, ranks and
verifies the candidates and, with `--audit`, lets the LLM audit the evidence (set `LLM_API_KEY` and `LLM_MODEL`
for an OpenAI-compatible endpoint; `run.sh demo` audits whenever they are set):

```bash
python scripts/decipher.py glyph.png                              # one glyph
python scripts/decipher.py rubbings/ --pool --candidates full     # several rubbings of one character, whole script
python scripts/decipher.py --examples --audit --report reports.json
```

For each query it prints the detected radicals with their coarse positions, the ranked candidates with CMS,
glyph similarity and fused score, and the verdict of the auditor:

```text
=== L_？_10000 (1 image)
  radicals: 宀 1.00 @center  万 1.00 @center  鼎 0.99 @right  魚 0.98 @top-left  豕 0.98 @center
   1. 嬪  [oracle] 宀 万            CMS 0.463  glyph 0.451  fused 0.882
   2. 賓  [oracle] 宀 万            CMS 0.463  glyph 0.451  fused 0.882
   3. 家  [oracle] 宀 豕            CMS 0.459  glyph 0.424  fused 0.848
```

### Evaluation

```bash
bash run.sh eval                                                  # HUST-OBC and EVOBC
python scripts/evaluate.py --dataset hust --paper-annotations     # annotation revision used in the paper
```

`scripts/evaluate.py` follows the zero-shot protocol of the split: the 356 test classes are absent from
training, and a prediction is correct if it falls in the variant-writing group of the ground truth. The
experiments of the paper were run before the placement notes of 34 characters were reconciled with their
final radical sequences (see the [data card](dataset/README.md)); `--paper-annotations` evaluates with the
notes of that revision. `python scripts/evaluate.py --help` lists the other options.

### Training

```bash
python scripts/build_text_anchors.py        # once: encode the 346 radical descriptions with the frozen text encoder
python scripts/train_recognizer.py          # radical discovery, 20 epochs
python scripts/export_glyphs.py --out cache/glyphs
python scripts/train_verifier.py --glyphs-dir cache/glyphs
```

The recognizer is trained on rubbings of the 1,425 training classes with free-form deformation,
pseudo-character synthesis and inverse-frequency single-radical supervision; the verifier ψ is initialized from
its backbone and trained with a symmetric InfoNCE objective on pairs of samples of the same character class.
The text encoder is the language model of Qwen2.5-VL-7B.

## Repository layout

```
RadEvo-OBS/
├── dataset/                  the RadEvo-OBS dataset (see the data card)
│   ├── structure/            characters.json · characters.csv · variant_groups.json
│   ├── semantics/            radicals.json · radicals.csv · radical_images/
│   ├── evolution/            atlas.json · alignments.json · atlas_inverse.json · atlas_train_only_seed42.json
│   ├── knowledge_base/       kb_unified.jsonl.gz · radical_index.json.gz
│   ├── splits/               zero_shot_seed42.json · evobc_index.json.gz · undeciphered_30.json
│   ├── synthesized_glyphs/   synthesized oracle glyph of every oracle-tier entry
│   ├── tools/                validate.py · quickstart.py
│   └── README.md             data card
├── radevo/                   the framework
│   ├── data.py               dataset access, candidate lists, benchmark images
│   ├── recognizer.py         radical discovery model
│   ├── augment.py            free-form deformation, pseudo-character synthesis
│   ├── cms.py                Composition Matching Score and ranking
│   ├── atlas.py              the atlas read backward (Atlas⁻¹)
│   ├── synthesis.py          candidate-specific glyph synthesis
│   ├── verify.py · fusion.py glyph verification and score fusion
│   ├── localize.py           coarse radical positions from query attention
│   ├── audit.py              evidence auditing by a frozen LLM
│   └── models.py             loading the recognizer and the verifier
├── scripts/                  decipher.py · evaluate.py · train_recognizer.py · train_verifier.py ·
│                             build_text_anchors.py · export_glyphs.py · audit.py
├── run.sh                    one entry point for the steps above
├── assets/                   figures
└── LICENSE
```

No rubbings are redistributed: download [HUST-OBC](https://github.com/Yuliang-Liu/Open-Oracle) and
[EVOBC](https://github.com/RomanticGodVAN/character-Evolution-Dataset) from their maintainers. The split file
points to their folders.

## License

The RadEvo-OBS annotations are released for non-commercial research under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), and the source code under the MIT License.
Third-party material keeps its own terms; see [LICENSE](LICENSE).

## Citation

If you use the dataset or the code, please cite:

```bibtex
@inproceedings{wu2027radevoobs,
  title     = {Decipher Like an Epigraphist: Open-World Compositional Reasoning over Oracle Bone Radicals},
  author    = {Wu, Hetao and Wang, Da-Han},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

RadEvo-OBS builds on the deciphered inventory of HUST-OBC (Wang et al., 2024), the EVOBC collection
(Guan et al., 2024), and the cjkvi-ids ideographic description database.
