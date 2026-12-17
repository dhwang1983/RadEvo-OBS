# The RadEvo-OBS dataset

Data card of the dataset released with *Decipher Like an Epigraphist: Open-World Compositional Reasoning over
Oracle Bone Radicals* (AAAI 2027). The project overview is in the [repository README](../README.md).

RadEvo-OBS annotates every deciphered character of [HUST-OBC](https://github.com/Yuliang-Liu/Open-Oracle) with
its oracle-native radical composition, describes all 346 radicals that compose them, and links the oracle
radicals to the modern script through a quantitative evolution atlas.

<p align="center"><img src="../assets/atlas.png" width="620" alt="The radical-evolution atlas"></p>

## Highlights

- **Structure.** 1,781 characters with complete, ordered radical sequences (repeats kept), compositional
  layout, IDS sequence, and the position and orientation of each radical.
- **Semantics.** 346 radicals, each with an exemplar glyph image, a paleographic gloss of its pictographic
  origin, its typical role in composition, and a description of its visual form.
- **Evolution.** A radical-evolution atlas built by corpus-level alignment of oracle radical sequences with
  modern decompositions: persistence rates, modern descendant families, per-character alignments, and the
  inverse map from modern components back to oracle ancestors.
- **A knowledge base that spans the whole script.** 88,891 entries in two tiers: the 1,781 characters with
  recorded oracle forms carry the expert decomposition, and 87,110 modern characters are reached through the
  atlas.
- **Evaluation protocol.** The zero-shot split (1,425 training / 356 test classes), variant-writing groups,
  and image indices for HUST-OBC and EVOBC.

| Dataset | Radical annotation | Orientation | Layout | Semantics | Evolution |
|---|---|---|---|---|---|
| HUST-OBC | × | × | × | × | × |
| EVOBC | × | × | × | × | character-level |
| PD-OBS | single label | × | × | free-form | × |
| ACCID | multi-label | × | ✓ | × | × |
| **RadEvo-OBS** | **ordered sequence** | ✓ | ✓ | **structured** | **radical-level** |

## Statistics

| | |
|---|---|
| Annotated characters (HUST-OBC source categories) | 1,781 |
| Character classes after merging variant writings | 1,588 |
| Radicals | 346 |
| Radical instances | 4,052 (2.28 per character) |
| Characters with repeated radicals | 330 |
| Layout types | 16 (top-bottom 483, left-right 456, single 335, interlocking 207, …) |
| Characters aligned with a modern decomposition | 1,779 |
| Knowledge base, oracle tier / modern tier | 1,781 / 87,110 |
| Modern-tier entries fully mapped to oracle radicals | 56,152 (64.5%) |
| Zero-shot split, training / test classes | 1,425 / 356 |
| Test classes whose radical sequence never occurs in training | 339 |

## Layout

```
dataset/
├── structure/
│   ├── characters.json              1,781 character records (also as characters.csv)
│   ├── variant_groups.json          173 groups of variant writings (1,781 → 1,588 classes)
│   └── placement_notes_paper.json   placement notes of 34 characters in the revision used for the paper's experiments
├── semantics/
│   ├── radicals.json                346 radical records (also as radicals.csv)
│   ├── text_anchors.npz             text embedding of every radical description (346 × 3,584)
│   └── radical_images/R001.png …    one exemplar glyph per radical
├── evolution/
│   ├── atlas.json                   per-radical persistence rate and modern descendants
│   ├── atlas_train_only_seed42.json the same atlas rebuilt from the 1,425 training classes only
│   ├── alignments.json              per-character alignment of oracle radicals and modern components
│   └── atlas_inverse.json           modern component → oracle ancestor (Atlas⁻¹)
├── knowledge_base/
│   ├── kb_unified.jsonl.gz          two-tier compositional knowledge base, one entry per line
│   └── radical_index.json.gz        oracle radical → entries reachable through it
├── splits/
│   ├── zero_shot_seed42.json        training / test classes and held-out validation images
│   ├── evobc_index.json.gz          EVOBC images of the same 1,781 characters
│   └── undeciphered_30.json         the 30 undeciphered HUST-OBC glyphs used as case studies
├── synthesized_glyphs/0001.png …    synthesized oracle glyph of every oracle-tier entry
├── tools/validate.py                integrity checks and statistics
├── tools/quickstart.py              look-up and ranking example
└── stats.json, SHA256SUMS
```

All text files are UTF-8. Characters outside the Basic Multilingual Plane are frequent; file names use ids
rather than characters.

## Quick start

No dependencies beyond Python 3.8+.

```bash
cd dataset
python tools/validate.py                 # verify checksums and cross-layer consistency
python tools/quickstart.py 牢            # one character across the three layers
python tools/quickstart.py --rank 宀 牛   # rank the knowledge base against a radical set
```

The snippets below use paths relative to `dataset/`.

```python
import gzip, json

chars    = json.load(open("structure/characters.json", encoding="utf-8"))
radicals = {r["radical"]: r for r in json.load(open("semantics/radicals.json", encoding="utf-8"))}
atlas    = {a["radical"]: a for a in json.load(open("evolution/atlas.json", encoding="utf-8"))}
with gzip.open("knowledge_base/kb_unified.jsonl.gz", "rt", encoding="utf-8") as f:
    kb = [json.loads(line) for line in f]
```

## Data format

### Structure layer — `structure/characters.json`

The character 牢 (*pen*: livestock enclosed in a shelter) writes *roof* around *ox*:

```json
{
  "id": "1051", "char": "牢", "codepoint": "U+7262",
  "radicals": ["宀", "牛"],
  "radical_counts": {"宀": 1, "牛": 1},
  "layout": "⿴", "layout_type": "full-surround",
  "ids": "⿴宀牛",
  "placement": [
    {"radical": "宀", "position": "外框", "position_code": "outer",  "orientation": "圈栏形，下开口，两壁下延"},
    {"radical": "牛", "position": "中",   "position_code": "center", "orientation": "角朝上"}
  ],
  "placement_note": "宀:外框/圈栏形，下开口，两壁下延; 牛:中/角朝上",
  "formation": "会意",
  "variant_group": null
}
```

| Field | Description |
|---|---|
| `id` | HUST-OBC source category (the folder name under `deciphered/`). |
| `char`, `codepoint` | The modern character this oracle form is read as. |
| `radicals` | Complete ordered sequence of oracle-native radicals; a repeated radical appears once per instance. |
| `radical_counts` | Repeat count of each radical. |
| `layout`, `layout_type` | Compositional layout as annotated: an IDS operator, or `独体` single, `穿插` interlocking, `叠加` overlaid for arrangements IDS does not express; `layout_type` is the English label. |
| `ids` | IDS sequence, linearised from the layout operator and the radical positions. Present for 1,346 characters; `null` where the arrangement has no unambiguous linearisation (mostly interlocking forms with three or more radicals). |
| `placement` | One item per radical instance: `position` as annotated, `position_code` normalised to a 3×3 grid (`top-left` … `bottom-right`, `center`) plus `whole`, `outer`, `inner` (`null` for free-form positions), and `orientation`, a note on the direction and inscribed shape of that instance (recorded for 3,697 of the 4,053 placement items). A radical attested only in some writings carries `"optional": true`. |
| `placement_note` | The position and orientation note as written by the annotators, from which `placement` is parsed. |
| `substitutable`, `optional` | Present only when the inscriptions attest alternative radicals for a slot (5 characters) or an optional radical (2 characters). |
| `formation` | Traditional formation type (`象形`, `指事`, `会意`), where recorded (1,216 characters). |
| `variant_group` | Index into `variant_groups.json`, or `null`. |

**Annotation revision.** After the experiments of the paper, the placement notes of 34 characters were
reconciled with their final radical sequences; `characters.json` holds the reconciled notes.
`placement_notes_paper.json` keeps, for these 34 ids, the note as it stood for the experiments, so that the
results of the paper can be reproduced exactly (`scripts/evaluate.py --paper-annotations`).

**Variant writings.** HUST-OBC files several modern readings of one oracle form (e.g. 又 / 右, 史 / 事 / 使)
as separate source categories. `variant_groups.json` lists the 173 such groups (366 characters). Merging
them gives the 1,588 character classes used for splitting and scoring: a group is never divided between
training and test, and a prediction counts as correct if it falls in the group of the ground truth.

### Semantic layer — `semantics/radicals.json`

```json
{
  "id": "R012", "radical": "宀", "codepoint": "U+5B80", "kind": "character",
  "gloss": "由墙体、屋顶、地板门面构成的房屋",
  "role": "表示与房屋、居处、覆盖空间相关。",
  "visual_form": "甲骨文中像侧视房屋之形，两面立墙之上覆两坡斜顶，有时屋顶加一短竖表示烟囱。",
  "uncertain": false,
  "source": {"gloss": "reference", "role": "reference-derived", "visual_form": "reference-derived"},
  "n_characters": 67, "n_instances": 67, "examples": ["㝡", "㝪", "㞤", "㢀", "冗", "宂", "叟", "叜"],
  "image": "semantics/radical_images/R012.png", "image_kind": "curated"
}
```

| Field | Description |
|---|---|
| `id`, `radical`, `codepoint` | Radicals are ordered by frequency. `kind` is `character` (337), `symbol` for the 8 recurring graphic elements that have no Unicode character and are named descriptively (e.g. `圆圈符`, a small circle), or `private-use` (1). |
| `gloss` | Paleographic gloss of the pictographic origin. |
| `role` | Typical contribution of the radical when it appears as a component. |
| `visual_form` | Description of the inscribed shape. |
| `source` | Where each text field comes from: `reference` (compiled from 象形字典 and online paleographic resources), `reference-derived` (written from those references and the annotated forms), or `supplemented` (written by the annotation team where the references are silent, and reviewed by a paleographer). |
| `uncertain` | Marks the 7 radicals whose interpretation is itself open in the literature. |
| `n_characters`, `n_instances`, `examples` | Usage in the structure layer. |
| `image`, `image_kind` | Exemplar glyph and its origin: `curated` or `drawn` hand copies, `font` renderings, `rubbing` crops, `symbol`. |

Glosses, roles, and descriptions are in Chinese, the working language of the field.

`text_anchors.npz` holds one text embedding per radical (`labels`, `vecs`): the description, `visual_form`
followed by `role` with mentions of test-class characters removed, is encoded by the language model of
Qwen2.5-VL-7B and mean-pooled into a 3,584-d vector. The framework uses these embeddings as the text side of
the radical prototypes.

### Evolution layer — `evolution/`

For each character, `alignments.json` aligns the oracle radical set with the modern decomposition
(IDS, from [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids)):

```json
{"id": "0006", "char": "㕢", "oracle_radicals": ["歺", "又", "貝"], "modern_ids": "⿰⿱𣦵貝又",
 "modern_components": ["𣦵", "貝", "又"], "persisted": ["又", "貝"], "changed": ["歺"], "emerged": ["𣦵"],
 "unambiguous": true}
```

`atlas.json` aggregates these alignments per radical:

```json
{"radical": "又", "n_characters": 255, "persistence_rate": 0.102, "n_descendants": 7, "entropy": 3.095,
 "descendants": [{"modern": "一", "count": 4}, {"modern": "扌", "count": 4}, {"modern": "𠂇", "count": 3}, {"modern": "寸", "count": 3}],
 "descendants_all": [{"modern": "攵", "count": 18}, {"modern": "一", "count": 16}]}
```

| Field | Description |
|---|---|
| `persistence_rate` | Share of the radical's characters whose modern form still contains it. *Hand* 又 persists in a tenth of its descendants; *woman* 女 in four fifths. |
| `descendants` | Modern components that replace the radical, counted over unambiguous alignments only (exactly one oracle radical changed). `n_descendants` counts those attested at least twice; `entropy` measures how dispersed the family is. |
| `descendants_all` | The same counts over all alignments, including ambiguous ones. Both lists keep the ten most frequent components. |

`atlas_inverse.json` reads the atlas backward. For a modern component it gives the oracle `ancestor`, the
`rule` that selected it (`identity` when the component is itself an oracle radical, `majority` for the
best-supported ancestor among unambiguous alignments, `none` when only ambiguous alignments exist), its
`support`, and the ranked `candidates` over all alignments (辶 descends from both 止 and 彳).

`atlas_train_only_seed42.json` is the atlas rebuilt without the 356 test classes, for experiments that must
keep every statistic free of test-class information.

### Knowledge base — `knowledge_base/kb_unified.jsonl.gz`

One JSON object per line; 88,891 entries.

```json
{"char": "牢", "tier": "oracle", "id": "1051", "radicals": ["宀", "牛"], "layout": "⿴", "ids": "⿴宀牛",
 "modern_ids": "⿱宀牛", "modern_components": ["宀", "牛"]}
{"char": "𠜷", "tier": "modern", "ids": "⿰𠧢刂", "components": ["𠧢", "刂"], "oracle_sequence": ["皀", "刀"],
 "n_leaves": 2, "n_resolved": 2, "synthesizable": true,
 "leaf_mapping": [{"modern": "𠧢", "oracle": "皀", "rule": "majority", "support": 1},
                  {"modern": "刂", "oracle": "刀", "rule": "majority", "support": 7}]}
```

- **Oracle tier** (1,781): characters with recorded oracle forms; `radicals` is the expert sequence of the
  structure layer.
- **Modern tier** (87,110): every other character of the IDS dictionary. `components` are its modern
  components and `oracle_sequence` their oracle ancestors under the inverse atlas; `leaf_mapping` records the
  rule applied to each component (`identity`, `majority`, `expand` for one further level of decomposition,
  `none` when no ancestor is known). `synthesizable` is true when every component is resolved.

`radical_index.json.gz` maps each oracle radical to the entries it reaches, directly in the oracle tier and
through its descendant family in the modern tier.

### Splits — `splits/`

`zero_shot_seed42.json` defines the class-level zero-shot protocol: 1,425 training and 356 test classes
(8:2), with variant groups kept on one side and every radical of a test class present in at least three
training classes. `image_dir` is the folder of a class under HUST-OBC `deciphered/` (variant writings share a
parent folder). For each training class, `val_images` lists HUST-OBC images set aside for validation; the
training scripts hold out the first image of each list and train on the rest.
`evobc_index.json.gz` lists the EVOBC images of the same characters, so a model trained on HUST-OBC can be
evaluated on EVOBC with the same class split.

Images are not redistributed here. Download
[HUST-OBC](https://github.com/Yuliang-Liu/Open-Oracle) and [EVOBC](https://github.com/RomanticGodVAN/character-Evolution-Dataset)
from their maintainers; the EVOBC paths are relative to its archive.

### Synthesized glyphs — `synthesized_glyphs/`

`<id>.png` is the oracle glyph synthesized for an oracle-tier entry by placing the exemplar images of its
radicals according to the annotated layout and positions (384 × 384, greyscale). The decipherment pipeline
synthesizes such glyphs at inference time for shortlisted candidates and compares them with the query glyph;
the oracle-tier ones are provided here for inspection. They are compositions, not rubbings.

## Annotation

The 346-radical inventory was defined by researchers of oracle bone script. Each character record was
annotated by graduate students trained in oracle bone studies, with three annotators and two reviewers per
record (86.5% inter-annotator agreement). Annotators consulted online paleographic references, among them
字统网 (zi.tools), the Multi-function Chinese Character Database (CUHK) and 象形字典. Radicals are named by the
modern character they are read as;
recurring graphic elements without a Unicode character receive descriptive names.

The semantic layer compiles glosses from the etymological dictionary 象形字典 (Vividict) and online
paleographic resources. Role and
visual-form descriptions were drafted from these references and the annotated forms with the help of a
large language model, then checked by the annotation team and reviewed by a paleographer. The evolution layer is computed from the
structure layer and the cjkvi-ids decompositions without manual intervention.

## Notes

- 7 radicals are marked `uncertain`: rare forms whose interpretation is open in the literature.
- `ids` is derived from the annotated layout and positions and is absent for 435 characters.
- The atlas keeps the ten most frequent descendants per radical; rarer ones can be recovered from
  `alignments.json`.

Corrections are welcome through issues or pull requests.

## License

The RadEvo-OBS annotations (structure, semantics, evolution, splits) are released for non-commercial
research use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); see [LICENSE](../LICENSE). The modern-tier
decompositions in `knowledge_base/` derive from cjkvi-ids and remain under its license (GPL-2.0). Radical
exemplar images and source glosses remain the property of their respective rights holders and are provided
for research purposes only. HUST-OBC and EVOBC are subject to their own terms.

## Acknowledgements

RadEvo-OBS builds on the deciphered inventory of HUST-OBC (Wang et al., 2024), the EVOBC collection
(Guan et al., 2024), and the cjkvi-ids ideographic description database.
