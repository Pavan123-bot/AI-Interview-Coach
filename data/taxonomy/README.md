# External skill taxonomies (optional)

The project works with its built-in taxonomy (about 100 skills, `coach/taxonomy.py`). O*NET and ESCO are **not bundled** and were
**not available** in the build environment (downloads are blocked there), so nothing from them was used to train or evaluate anything.

To enable them, download the files yourself and put them in this folder (or set `COACH_TAXONOMY_DIR` to another folder):

| Taxonomy | Source | Required file | Used columns |
|---|---|---|---|
| O*NET | https://www.onetcenter.org/database.html (text format download) | `Technology Skills.txt` | `Example`, `Commodity Title` (tab-delimited) |
| ESCO | https://esco.ec.europa.eu/en/use-esco/download (CSV, pick English) | `skills_en.csv` | `preferredLabel`, `altLabels`, `skillType` |

Then call `coach.taxonomy_adapters.apply()` once at startup (for example in your own script):

```python
from coach import taxonomy_adapters
print(taxonomy_adapters.apply())              # adds external labels as aliases of skills we already have
print(taxonomy_adapters.apply(add_new=True))  # also registers unmatched labels as new skills (noisier extraction)
```

`taxonomy_adapters.status()` shows which sources were found.  If the files are missing nothing changes.
The adapters follow the official file layouts but are only tested here on small fixtures in that layout, not on the real files.
