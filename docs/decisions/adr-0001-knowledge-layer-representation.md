# ADR 0001 (RD3) — Represent the arXiv knowledge layer as RDF

**Status** — Accepted

## Context

The research assistant needs to identify the right version of a paper at a cutoff, count papers with a selected category tag in a time window, and find authors whose distinct papers span primary categories. My existing `build_graph()` function already prepares papers, versions, authorship, and category links from the pinned Task 27 snapshot. The RD3 questions give me cases for checking that the representation preserves those facts.

## Decision

I will reuse the existing graph tables as the input to an RDF export. I will use SPARQL to query the export and SHACL to check its structure. This representation supports RD3 and carries the work forward into Task 27 E3, which asks for an RDF export and SHACL checks.

| Class | Stable identifier | Relevant facts |
|---|---|---|
| Paper | Base arXiv ID, e.g. `2510.00375` | First-submission timestamp and links to its versions and category tags |
| Version | Base paper ID and version number, e.g. `2510.00375v1` | Version number and submission timestamp |
| Category | arXiv category code, e.g. `cs.IR` | The code used in the paper's category tags |
| Author | Internal name key from the normalized surname and recorded given name | Links to the papers associated with that key |

I will use `hasVersion` for paper-to-version links, `wrote` for author-to-paper links, and `hasCategory` for every category tag. I will derive `hasPrimaryCategory` from the existing primary flag. A primary category is also a category tag. This allows Q2 to count any selected tag and Q3 to use primary categories only. Timestamps use UTC. In Q3 I require both name components and treat the author key as a name match. The name-derived keys stay internal, and I report the aggregate count.

## Simpler alternative

I could keep the four linked tables as the knowledge representation and answer all three questions with SQL joins and filters. This would require fewer changes because the tables already exist and capture the relationships I need. I chose RDF because it gives me a graph I can query and validate using the tools required for E3. The tables remain the source of the RDF export.

## Consequences and verification

RDF adds an export step, SPARQL queries, and SHACL checks to maintain. I will use the three expected answers from Task 11 as test cases. The citation query should return `v1` for `2510.00375` at the cutoff. The weekly queries for 06-10-2025 through 12-10-2025 should return 83 distinct papers tagged `cs.IR` and 196 qualifying author keys across the team's primary categories.

I will check that versions reference a paper and carry a valid timestamp, and that each paper's primary category is one of its tags. I will record the fingerprint of the generated graph when I tag the first release. For the retrieval comparison, I will use the frozen holdout and restrict the knowledge to facts available at evaluation time.
