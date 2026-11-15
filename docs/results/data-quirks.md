# RD1 — data quirks review

Review draft, updated 15-11-2026.

I checked the data against the task card using the pinned Kaggle version 309 snapshot. I reran the refactored Part B after restarting the notebook kernel and used its outputs to verify four listed quirks. I also investigated a timing distinction that the card does not list: a paper's original submission date can precede its public announcement.

The counts below describe this snapshot and the stated subsets. I preserved the supplied baseline data, splits and scoring method. On 15-11-2026, I freshly hashed the existing raw snapshot in the Kaggle cache: all 5,649,388,235 bytes produced MD5 `a1d67fb3a320b2ae47ec6cf0b0723487`, matching my configured pin. I saved this new integrity check in `docs/results/raw-snapshot-integrity.json` without downloading another copy.

| What the card says | What I found, with counts | Consequence | My guard and its current status |
|---|---|---|---|
| Categories are multi-label. | The 165,588-paper team sample averages 2.24 categories per paper; 26% have one category. On the router test set, top-1 macro-F1 is 0.176, compared with 0.530 using per-category thresholds. | Forcing each paper into one category misses legitimate reader assignments. | I retained the supplied multi-label router. I select thresholds on validation and report the selected policy separately on test. |
| A paper can have several versions. | Of 28,515 papers first submitted in July–December 2024, 14.8% had a subsequent version within 30 days and 42.0% within 365 days. The retrieval graph retains 121,668 versions for 86,766 papers. | An unversioned citation can later resolve to changed text. Version dates alone cannot reconstruct an old abstract. | I retain version dates and cite the version associated with the indexed text. A unit test checks that graph construction preserves every supplied version date. A general historical `cite_version(id, date)` function remains to be implemented. |
| The weekly file is a full snapshot; an updated paper is not necessarily new. | Of 15,572 records updated in the snapshot's final week, 6,424 (41%) were first submitted earlier. Of those older papers, 4,993 had a new version during the week. An append-only simulation adds 34,902 rows, and 68% of top-five lists then repeat a paper. | Appending redelivered records wastes index space and retrieval slots. | I measured the append-only failure. The deployment guard I still need is an upsert by stable paper ID that preserves versions, supported by a repeat-ingestion test. The simulation does not establish an implemented incremental ingestion service. |
| Author strings are not unique identities. | There are 13,526 surname-plus-initial keys covering different full forenames; 64% of authorships fall under such keys. The cs.IR graph has 10,225 nodes with naive keys, compared with 18,765 using strict keys. | Initial-based keys can merge different people and attribute unrelated papers to them. | I use surname-plus-full-forename keys. My synthetic test keeps John Smith and Jane Smith separate despite their shared initial. Full-name strings still do not establish unique identities, and alternative spellings can split one person across keys. |
| Additional investigation: submission and public-announcement timing differ. | Across all 165,588 cached team papers, 9,244 (5.58%) have an ID announcement month later than their `v1` submission month. Among all 8,271 September 2026 submissions, 360 (4.35%) have a later announcement month. | A submission-based historical split can include papers that were not yet public at its cutoff. Describing `v1` as “first posted” can therefore be misleading. | I added a reproducible audit of ID months, submission dates and cutoff crossings. I kept the baseline unchanged. For a future public-availability evaluation, I would use actual announcement timestamps where available and disclose the limitation otherwise. |

## My additional investigation: submission versus announcement

I checked arXiv's documentation to clarify the meaning of the dates. The final identifier is assigned when a work is announced, so its `YYMM` prefix represents the month of first announcement. That month can differ from the original submission month. I therefore cannot use the identifier prefix as an exact submission date or announcement timestamp. [Source: arXiv — Availability of submissions](https://info.arxiv.org/help/availability.html).

I asked two questions:

1. How often is the announcement month later than the original submission month?
2. How often does that difference cross a configured split boundary or affect the population selected by the golden month?

I ran `research_assistant.audit_dates` in WSL on 15-11-2026 at 16:43:03 UTC. All 165,588 cached team rows were comparable: the audit found no unsupported or invalid modern IDs and no unparseable `v1` dates.

| Audit measurement | Result |
|---|---:|
| Same submission and announcement month | 156,344 (94.42%) |
| Announcement month later than submission month | 9,244 (5.58%) |
| Announcement month earlier than submission month | 0 |
| Announcement month exactly one calendar month later | 8,082 |
| Announcement month at least two calendar months later | 1,162 |
| Largest difference between calendar-month labels | 9 months |
| All team papers submitted in September 2026 | 8,271 |
| September submissions announced in a later month | 360 (4.35%) |

These gaps compare calendar-month labels; they are not exact elapsed delays.

| Configured boundary | Date | Papers submitted before the boundary with announcement month on or after it |
|---|---|---:|
| `TRAIN_END` | 01-07-2025 | 252 |
| `VALID_END` | 01-10-2025 | 360 |
| `TEST_END` | 01-01-2026 | 291 |

I calculated the boundary counts across the entire cached team sample, and the counts can overlap. I have not established how many of the 252 training-boundary crossings entered the seeded 30,000-paper training sample. Similarly, the September result covers all submissions that month, rather than the sampled 300 golden target papers or their 900 questions. I have not measured a resulting change in F1 or retrieval recall.

My interpretation is that a later announcement month can be legitimate, rather than evidence of a corrupt record. However, if I want to simulate what a reader could access by a historical cutoff, original submission time is insufficient. Month resolution can establish some boundary crossings, but it cannot reconstruct exact announcement days.

I will keep the supplied baseline frozen for reproduction. If I later change the input policy, I will record that change separately and distinguish submission, announcement, revision and snapshot-update dates explicitly.

## Tests and traceability

I have tests covering strict author-key separation, retention of version dates, date/category filtering, text normalisation and removal of unwanted personal-data fields. These checks provide the tested guards for this review. I still need the repeat-ingestion/upsert test and a general historical citation function before claiming those deployment safeguards are implemented.

My audit report is saved at `docs/results/announcement-date-audit.json`, with the reproducing code in `src/research_assistant/audit_dates.py`. It records:

- configured Kaggle version: **309**;
- configured and cached snapshot MD5: `a1d67fb3a320b2ae47ec6cf0b0723487`;
- Git revision when the audit ran: `338a022b88cdfbb597cc65eb4d79c21dcf590099`;
- audit-script SHA-256: `39f230d17860eb44a74cce2a1468eec94a8bd5bb399da3af4ea3ff56459e2308`;
- `raw_snapshot_rehashed: false`.

The report's clean-tracked-files flag describes that audit run; it does not include untracked files or describe my current working tree. Its `raw_snapshot_rehashed: false` value describes the original audit. The later integrity report records `raw_snapshot_rehashed: true` and the matching computed MD5; I have kept the earlier report unchanged.

I reviewed the wording and findings on 15-11-2026. The subsequent integrity check confirms that the available raw file matches the snapshot pin; it does not by itself prove that every cache transformation is correct. I retain the cache tests and the distinction between measured risks and safeguards still to be implemented.
