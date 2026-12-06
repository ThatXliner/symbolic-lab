"""Distill Open English WordNet into the compact table the reader ships.

    python3 tools/build_wordnet.py <unzipped english-wordnet-2025-json dir>

Keeps, for each lemma, its first few senses' synsets, its derivational and
pertainym links (tardiness -> tardy), and its antonyms (early -> late).
Writes reader/data/wordnet.json.gz. Open English WordNet is CC-BY 4.0;
the attribution is in reader/data/WORDNET_LICENSE.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "reader" / "data" / "wordnet.json.gz"
SENSES_PER_POS = 4


def lemma_of(sense_id: str) -> str:
    return sense_id.split("%")[0].replace("_", " ").lower()


def main(src: str):
    src = Path(src)
    members: dict[str, list[str]] = {}
    for f in src.glob("*.*.json"):
        for sid, syn in json.loads(f.read_text()).items():
            members[sid] = [m.lower() for m in syn.get("members", [])]
    synset_ids: dict[str, int] = {}
    synsets: list[list[str]] = []
    index: dict[str, list[int]] = {}
    links: dict[str, set] = {}
    antonyms: dict[str, set] = {}
    for f in sorted(src.glob("entries-*.json")):
        for lemma, by_pos in json.loads(f.read_text()).items():
            word = lemma.lower()
            for pos, entry in by_pos.items():
                for sense in entry.get("sense", [])[:SENSES_PER_POS]:
                    sid = sense["synset"]
                    if sid not in members or len(members[sid]) < 2:
                        pass
                    else:
                        if sid not in synset_ids:
                            synset_ids[sid] = len(synsets)
                            synsets.append(members[sid])
                        ids = index.setdefault(word, [])
                        if synset_ids[sid] not in ids:
                            ids.append(synset_ids[sid])
                    for rel in ("derivation", "pertainym"):
                        for target in sense.get(rel, []):
                            other = lemma_of(target)
                            if other != word:
                                links.setdefault(word, set()).add(other)
                                links.setdefault(other, set()).add(word)
                    for target in sense.get("antonym", []):
                        antonyms.setdefault(word, set()).add(lemma_of(target))
    data = {
        "synsets": synsets,
        "index": index,
        "links": {w: sorted(v) for w, v in links.items()},
        "antonyms": {w: sorted(v) for w, v in antonyms.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, separators=(",", ":")).encode()
    OUT.write_bytes(gzip.compress(raw, 9))
    print(f"{len(synsets)} synsets, {len(index)} words, {len(links)} linked, {len(antonyms)} with antonyms; "
          f"{len(raw) / 1e6:.1f} MB raw, {OUT.stat().st_size / 1e6:.2f} MB gzipped")


if __name__ == "__main__":
    main(sys.argv[1])
