"""RadEvo-OBS: open-world compositional decipherment of oracle bone script.

  data        the RadEvo-OBS dataset, candidate lists and benchmark images
  recognizer  radical discovery: DINOv2 backbone + Query2Label head
  cms         Composition Matching Score and candidate ranking          (Eq. 3)
  atlas       the radical-evolution atlas read backward, Atlas⁻¹        (Eq. 4)
  synthesis   candidate-specific glyph synthesis                        (Eq. 4)
  verify      synthesized-glyph verification with ψ                     (Eq. 5)
  fusion      fusion of CMS and glyph similarity                        (Eq. 6)
  audit       evidence auditing by a frozen LLM, with verdicts
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("RADEVO_DATASET", ROOT / "dataset"))     # the RadEvo-OBS dataset folder

# Benchmark images and trained models live outside the repository; override the defaults with environment variables.
# HUST_OBC_ROOT is the `deciphered` folder of HUST-OBC; the undeciphered glyphs are looked up next to it.
HUST_OBC = Path(os.environ.get("HUST_OBC_ROOT", ROOT / "datasets" / "HUST-OBC" / "deciphered"))
EVOBC = Path(os.environ.get("EVOBC_ROOT", ROOT / "datasets" / "EVOBC"))
CHECKPOINTS = Path(os.environ.get("RADEVO_CHECKPOINTS", ROOT / "checkpoints"))
