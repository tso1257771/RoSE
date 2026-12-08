# Release procedure

> This file covers the **toolkit** record. The dataset is a separate record
> with its own DOI. [`docs/ZENODO.md`](docs/ZENODO.md) covers both and what
> goes in each.

Each public release mints a tagged git commit, a GitHub Release, and a Zenodo
software DOI through the `tso1257771/RoSE` to Zenodo integration. Data files
belong in the separate dataset record and must not be attached here.

1. **Pre-flight gate**
   - `pytest tests/ -q` green; `python -m ruff check rose/ tests/ phase_picking/` clean.
   - Check `git ls-files`: the source archive that Zenodo keeps holds every tracked file, so no catalog, pick, waveform or station file may be tracked.
   - Set the version in `CITATION.cff` (`version:`, `date-released:`), `pyproject.toml`, the fallback `__version__` in `rose/__init__.py` and the README citation (text and BibTeX).
   - Add the version DOI of the previous release to `CITATION.cff` (`identifiers:`) and to the README list.
   - If a paper / dataset DOI is now known, uncomment the `references:` block in `CITATION.cff` and add a matching `related_identifiers` entry in `.zenodo.json` (`relation: isSourceOf`, `scheme: doi`).

2. **Tag + push**
   ```bash
   git tag -a vX.Y.Z -m "RoSE toolkit vX.Y.Z"
   git push origin vX.Y.Z
   ```
   Use annotated tags (`-a`). Lightweight tags do not carry the metadata that Zenodo and GitHub Releases read.

3. **GitHub Release**
   - Web UI → Releases → "Draft a new release" → pick the tag.
   - Title: `vX.Y.Z — <short description>`. Body: a few lines paraphrasing the changelog since the previous tag.
   - Click "Publish release".

4. **Zenodo software DOI** (auto, if GitHub→Zenodo integration is on at `zenodo.org/account/settings/github/`)
   - The release event triggers Zenodo to create a draft record using `.zenodo.json`.
   - Open Zenodo → Uploads → review the draft (title, creators, license, related identifiers). Edit anything still wrong, then click "Publish".
   - Copy the new DOI. It becomes immutable.

5. **Cross-reference (only when both data + code DOIs exist)**
   - Edit each Zenodo record's *Related identifiers* field:
     - Software record adds: `IsSourceOf: <data DOI>`, `IsDocumentedBy: <paper DOI>`.
     - Data record adds: `IsDocumentedBy: <software DOI>`, `IsCitedBy: <paper DOI>`.
   - In the next minor doc commit, paste both DOIs into the README "Citation" section and uncomment the `references:` block in `CITATION.cff`.

A software DOI can exist before the data record. The cross-references are added later as metadata updates, and both records stay stable.

---

## What the Zenodo record actually contains

The software record contains the GitHub source archive. Do not attach catalog,
pick, waveform, or response files to the GitHub Release or the Zenodo software
record unless the corresponding redistribution rights have been documented.

## Concept DOI vs version DOI

Zenodo mints two DOIs. The **concept DOI** `10.5281/zenodo.20250669` always
resolves to the newest version. Each release also gets a **version DOI**
(v0.1.0 is `10.5281/zenodo.20250670`).

Cite the concept DOI in prose and name the version used, so the citation does
not pin readers to an old release. Cite a version DOI only when reproducing a
specific result. `CITATION.cff` carries the concept DOI as `doi:` and lists the
version DOIs under `identifiers:`; add each new version DOI there after
publishing.

## If the GitHub integration is off, or you need extra files

Check the webhook first at <https://zenodo.org/account/settings/github/> — the
`tso1257771/RoSE` toggle must be on *before* the release is published, since
Zenodo only reacts to release events it was listening for.

Otherwise create the new version by hand. On the record page press **New
version**, upload the files, edit the metadata, press **Publish**. The same
thing over the API, with a token from
<https://zenodo.org/account/settings/applications/tokens/new/> carrying the
`deposit:write` and `deposit:actions` scopes:

```bash
TOKEN=...            # never commit this
REC=...              # id of any published version in the series

# 1. open a new version (returns the new draft id)
NEW=$(curl -s -X POST -H "Authorization: Bearer $TOKEN" \
  "https://zenodo.org/api/deposit/depositions/$REC/actions/newversion" \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['links']['latest_draft'].rsplit('/',1)[1])")

# 2. the draft inherits the old files: delete them on the draft page, then upload the new ones
BUCKET=$(curl -s -H "Authorization: Bearer $TOKEN" \
  "https://zenodo.org/api/deposit/depositions/$NEW" \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['links']['bucket'])")
curl -s -X PUT -H "Authorization: Bearer $TOKEN" \
  --upload-file RoSE-vX.Y.Z.zip "$BUCKET/RoSE-vX.Y.Z.zip"

# 3. set the version, then publish
curl -s -X PUT -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"metadata":{"version":"vX.Y.Z"}}' \
  "https://zenodo.org/api/deposit/depositions/$NEW"
curl -s -X POST -H "Authorization: Bearer $TOKEN" \
  "https://zenodo.org/api/deposit/depositions/$NEW/actions/publish"
```

Publishing is irreversible: files in a published version can never be changed,
only superseded by a further version.

## Scope of this record

This record is the **toolkit**: the code, bundled pickers, benchmark results,
and calibration tables. It does not include the event catalog, phase pick
tables, waveform files, StationXML files, or the ROMPLUS release.

## Data record check

Before publishing a new version of the data record
([`docs/ZENODO.md`](docs/ZENODO.md)):

1. List every file and the fields it contains.
2. Record the source and license of each file.
3. Separate material with different licenses.
4. Check the source archive and all GitHub Release assets of the toolkit.
