"""Recover component identity and viewpoint for each labelled image.

The released SolDef_AI archive stores two parallel trees:

    Dataset/<case study>/<component type>/<view>[/<setup>]/<name>.jpg
    Labeled/<name>.jpg + <name>.json

Labeled/ is flat: it carries no provenance. But every labelled basename also
appears somewhere under Dataset/, so the acquisition hierarchy can be joined
back on by filename. That join is what makes a leakage-free split possible --
without it the only option is a random image-level split, and neighbouring
frames of one physical component then straddle train and test.

The join is ambiguous for exactly one group of files (see AMBIGUOUS below);
those are reported rather than silently resolved.
"""
import collections
import json
from dataclasses import dataclass
from pathlib import Path

from ..utils.paths import DATASET_DIR, LABELED_DIR

# Directory-name viewpoints as shipped. The mapping from these tokens to the
# physical camera poses named in the paper (top / 45 degree / axonometric) is
# NOT settled -- see docs/DATASET_NOTES.md, open question Q2. Code therefore keys
# on the directory token and never on an assumed camera angle.
VIEW_TOKENS = ("V1", "V2", "V2.1", "V3")

# Annotation vocabulary as it actually occurs in Labeled/*.json.
POSITION_LABELS = ("good", "no_good")
SOLDER_LABELS = ("good", "exc_solder", "poor_solder", "spike")
ALL_LABELS = ("good", "no_good", "exc_solder", "poor_solder", "spike")


@dataclass(frozen=True)
class Provenance:
    stem: str            # filename stem, the key shared by .jpg and .json
    case_study: str      # CS1..CS7
    component: str       # R0603 / R0805 / R1206 / C0805 / LED_TH / R_TH / TR_TH
    view: str            # V1 / V2 / V2.1 / V3
    setup: str           # Setup1..Setup3, or "" where the view has no setups
    dataset_path: Path
    ambiguous: bool      # basename resolved to >1 Dataset/ location

    @property
    def group(self) -> str:
        """Grouping key for leakage-free splitting.

        A group is one physical component acquisition (case study + component
        type). All views and all frames of that component stay on one side of
        the split.
        """
        return f"{self.case_study}/{self.component}"


def _index_dataset_tree():
    """basename -> [relative Dataset/ paths]."""
    index = collections.defaultdict(list)
    for p in DATASET_DIR.rglob("*.jpg"):
        index[p.name].append(p)
    return index


def build_provenance(strict: bool = False) -> dict:
    """Map every labelled image stem to its acquisition provenance.

    strict=True drops ambiguous entries instead of taking the first match.
    """
    index = _index_dataset_tree()
    out = {}
    for jpath in sorted(LABELED_DIR.glob("*.json")):
        stem = jpath.stem
        candidates = index.get(stem + ".jpg", [])
        if not candidates:
            continue
        ambiguous = len(candidates) > 1
        if ambiguous and strict:
            continue
        rel = candidates[0].relative_to(DATASET_DIR).parts
        setup = rel[3] if len(rel) == 5 else ""
        out[stem] = Provenance(
            stem=stem, case_study=rel[0], component=rel[1], view=rel[2],
            setup=setup, dataset_path=candidates[0], ambiguous=ambiguous,
        )
    return out


def unresolved_stems() -> list:
    """Labelled stems with no counterpart in Dataset/ (expected: none)."""
    index = _index_dataset_tree()
    return [p.stem for p in sorted(LABELED_DIR.glob("*.json"))
            if (p.stem + ".jpg") not in index]


def load_shapes(stem: str) -> list:
    """Annotation shapes for one image, without decoding the embedded image."""
    with open(LABELED_DIR / f"{stem}.json", encoding="utf-8") as f:
        return json.load(f)["shapes"]
