"""Adapters for external skill taxonomies (O*NET, ESCO).  The built-in taxonomy (taxonomy.py) stays the default.

Nothing here downloads data.  If the files are not present the adapters report `available() == False` and the system runs unchanged.
See data/taxonomy/README.md for the exact files needed.

IMPORTANT: file layouts follow the official documentation (O*NET "Technology Skills" text file: tab-delimited with columns
O*NET-SOC Code, Example, Commodity Code, Commodity Title, Hot Technology[, In Demand]; ESCO skills CSV: preferredLabel and
altLabels columns).  They were NOT tested against real downloaded files (they cannot be downloaded in the build environment),
only against small fixtures written in the documented layout.
"""
from __future__ import annotations
import csv
from dataclasses import dataclass, field
from pathlib import Path
from . import config, taxonomy
from .logging_setup import get_logger

log = get_logger("taxonomy")
csv.field_size_limit(10_000_000)


@dataclass
class ExternalSkill:
    label: str
    aliases: list = field(default_factory=list)
    group: str = ""
    source: str = ""


class SkillTaxonomySource:
    """Interface every external taxonomy adapter implements."""
    name = "base"

    def available(self) -> bool:
        raise NotImplementedError

    def entries(self) -> list[ExternalSkill]:
        raise NotImplementedError


class ONetTaxonomy(SkillTaxonomySource):
    """O*NET database text files.  Required file: 'Technology Skills.txt' (from the O*NET database download, tab-delimited)."""
    name = "O*NET"
    FILE = "Technology Skills.txt"

    def __init__(self, directory: Path | None = None):
        self.dir = Path(directory or config.TAXONOMY_DIR)

    def _path(self) -> Path | None:
        for p in (self.dir / self.FILE, self.dir / "onet" / self.FILE, self.dir / "technology_skills.txt"):
            if p.exists():
                return p
        return None

    def available(self) -> bool:
        return self._path() is not None

    def entries(self) -> list[ExternalSkill]:
        p = self._path()
        if p is None:
            return []
        out: dict[str, ExternalSkill] = {}
        with open(p, encoding="utf-8", errors="ignore", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                ex = (row.get("Example") or row.get("example") or "").strip()
                if ex and ex.lower() not in out:
                    out[ex.lower()] = ExternalSkill(ex, [], (row.get("Commodity Title") or row.get("commodity_title") or "").strip(), self.name)
        log.info("O*NET: %d technology skill examples read from %s", len(out), p.name)
        return list(out.values())


class EscoTaxonomy(SkillTaxonomySource):
    """ESCO CSV download.  Required file: 'skills_en.csv' (any language works: skills_<lang>.csv) with preferredLabel / altLabels columns."""
    name = "ESCO"

    def __init__(self, directory: Path | None = None, lang: str = "en"):
        self.dir, self.lang = Path(directory or config.TAXONOMY_DIR), lang

    def _path(self) -> Path | None:
        for p in (self.dir / f"skills_{self.lang}.csv", self.dir / "esco" / f"skills_{self.lang}.csv"):
            if p.exists():
                return p
        return None

    def available(self) -> bool:
        return self._path() is not None

    def entries(self) -> list[ExternalSkill]:
        p = self._path()
        if p is None:
            return []
        out = []
        with open(p, encoding="utf-8-sig", errors="ignore", newline="") as f:
            rd = csv.DictReader(f)
            cols = {c.lower(): c for c in (rd.fieldnames or [])}
            pref, alt = cols.get("preferredlabel"), cols.get("altlabels")
            if pref is None:
                raise ValueError(f"{p.name}: no 'preferredLabel' column (found {rd.fieldnames})")
            for row in rd:
                label = (row.get(pref) or "").strip()
                if label:
                    out.append(ExternalSkill(label, [a.strip() for a in (row.get(alt) or "").splitlines() if a.strip()] if alt else [], (row.get(cols.get("skilltype", ""), "") or "").strip(), self.name))
        log.info("ESCO: %d skills read from %s", len(out), p.name)
        return out


def discover(directory: Path | None = None) -> list[SkillTaxonomySource]:
    """Adapters whose files are actually present."""
    return [a for a in (ONetTaxonomy(directory), EscoTaxonomy(directory)) if a.available()]


def apply(sources: list[SkillTaxonomySource] | None = None, add_new: bool = False) -> dict:
    """Merge external taxonomies into the active taxonomy.

    * an external label/alias that matches an existing skill adds the other labels as aliases of that skill (safe default);
    * add_new=True also registers unmatched labels as new skills of family 'external' (can make extraction noisier).
    Returns a summary dict.  With no sources (files absent) it changes nothing."""
    sources = discover() if sources is None else sources
    summary = dict(sources=[s.name for s in sources], aliases_added=0, skills_added=0)
    for src in sources:
        for e in src.entries():
            names = [e.label] + e.aliases
            canon = next((taxonomy.ALIAS_TO_SKILL[n.lower()] for n in names if n.lower() in taxonomy.ALIAS_TO_SKILL), None)
            if canon:
                before = len(taxonomy.ALIAS_TO_SKILL)
                taxonomy.register_skill(canon, [n for n in names if n.lower() not in taxonomy.ALIAS_TO_SKILL])
                summary["aliases_added"] += len(taxonomy.ALIAS_TO_SKILL) - before
            elif add_new and len(e.label) > 2:
                taxonomy.register_skill(e.label, e.aliases, family="external")
                summary["skills_added"] += 1
    log.info("external taxonomy applied: %s", summary)
    return summary


def status() -> dict:
    """For the Settings page: which taxonomy is active."""
    found = [a.name for a in discover()]
    return dict(default="built-in (%d skills)" % len(taxonomy.SKILLS), external_found=found, directory=str(config.TAXONOMY_DIR))
