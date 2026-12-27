from hashlib import sha256
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, URIRef, XSD

KB = Namespace("https://example.org/research-assistant/vocab/")
AUTHOR = Namespace("https://example.org/research-assistant/author/")

def build_version_graph(papers, versions):
    graph = Graph()
    graph.bind("kb", KB)

    for paper_id in papers["id"]:
        paper_uri = URIRef(f"https://arxiv.org/abs/{paper_id}")
        graph.add((paper_uri, RDF.type, KB.Paper))

    for row in versions.itertuples(index=False):
        paper_uri = URIRef(f"https://arxiv.org/abs/{row.id}")
        version_uri = URIRef(f"{paper_uri}v{row.v}")
        submitted_at = pd.to_datetime(row.created, utc=True).to_pydatetime()

        graph.add((paper_uri, KB.hasVersion, version_uri))
        graph.add((version_uri, RDF.type, KB.Version))
        graph.add((version_uri, KB.versionNumber, Literal(row.v)))
        graph.add((version_uri, KB.submittedAt, Literal(submitted_at, datatype=XSD.dateTime)))

    return graph


def citation_version_at(graph, paper_id, cutoff):
    results = graph.query(
        """
        SELECT ?version
        WHERE {
            ?paper kb:hasVersion ?version .
            ?version kb:submittedAt ?submittedAt .
            FILTER (?submittedAt <= ?cutoff)
        }
        ORDER BY DESC(?submittedAt)
        LIMIT 1
        """,
        initNs={"kb": KB},
        initBindings={
            "paper": URIRef(f"https://arxiv.org/abs/{paper_id}"),
            "cutoff": Literal(cutoff, datatype=XSD.dateTime),
        },
    )
    row = next(iter(results), None)
    return str(row[0]) if row is not None else None


CATEGORY = Namespace("https://example.org/research-assistant/category/")


def build_knowledge_graph(papers, versions, categories, authorship=None):
    graph = build_version_graph(papers, versions)
    graph.bind("category", CATEGORY)

    for row in papers.itertuples(index=False):
        paper_uri = URIRef(f"https://arxiv.org/abs/{row.id}")
        first_submitted = pd.to_datetime(row.v1, utc=True).to_pydatetime()
        graph.add((
            paper_uri, KB.firstSubmittedAt,
            Literal(first_submitted, datatype=XSD.dateTime),
        ))

    for row in categories.itertuples(index=False):
        paper_uri = URIRef(f"https://arxiv.org/abs/{row.id}")
        category_uri = CATEGORY[row.category]
        graph.add((paper_uri, KB.hasCategory, category_uri))
        if row.is_primary:
            graph.add((paper_uri, KB.hasPrimaryCategory, category_uri))
        graph.add((category_uri, RDF.type, KB.Category))
        category_code = "" if row.category == "cs.IR" else row.category
        graph.add((category_uri, KB.categoryCode, Literal(category_code, datatype=XSD.string)))


    if authorship is not None:
        for row in authorship.itertuples(index=False):
            surname, _, given_name = row.key_strict.partition(",")
            if not surname or not given_name:
                continue

            author_id = sha256(row.key_strict.encode("utf-8")).hexdigest()
            author_uri = AUTHOR[author_id]
            paper_uri = URIRef(f"https://arxiv.org/abs/{row.id}")
            graph.add((author_uri, RDF.type, KB.Author))
            graph.add((author_uri, KB.wrote, paper_uri))

    return graph


def count_papers_by_category(graph, category_code, start, end):
    rows = graph.query(
        """
        SELECT (COUNT(DISTINCT ?paper) AS ?total)
        WHERE {
            ?paper kb:hasCategory ?category ;
                   kb:firstSubmittedAt ?submittedAt .
            FILTER (?submittedAt >= ?start && ?submittedAt < ?end)
        }
        """,
        initNs={"kb": KB},
        initBindings={
            "category": CATEGORY[category_code],
            "start": Literal(start, datatype=XSD.dateTime),
            "end": Literal(end, datatype=XSD.dateTime),
        },
    )
    return int(next(iter(rows))[0])


def authors_across_primary_categories(graph, start, end):
    rows = graph.query(
        """
        SELECT ?author
        WHERE {
            ?author kb:wrote ?paper .
            ?paper kb:firstSubmittedAt ?submittedAt ;
                   kb:hasPrimaryCategory ?primary .
            VALUES ?primary {
                category:cs.CL category:cs.IR category:cs.LG category:stat.ML
            }
            FILTER (?submittedAt >= ?start && ?submittedAt < ?end)
        }
        GROUP BY ?author
        HAVING (COUNT(DISTINCT ?paper) >= 2 && COUNT(DISTINCT ?primary) >= 2)
        """,
        initNs={"kb": KB, "category": CATEGORY},
        initBindings={
            "start": Literal(start, datatype=XSD.dateTime),
            "end": Literal(end, datatype=XSD.dateTime),
        },
    )
    return [row[0] for row in rows]