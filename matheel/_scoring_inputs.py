"""Source-only inputs for dataset scoring callbacks.

This separates the evaluator's data from the callback API. Arbitrary Python
still runs with the permissions of the process that loaded the algorithm.
"""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .algorithms import prepare_algorithm_dataset
from .datasets import PairDataset, RetrievalDataset


class ScoringInputs:
    """Use the same identifiers for preparation, source texts and every row."""

    def __init__(self, dataset, texts, opaque_ids):
        self.retrieval = isinstance(dataset, RetrievalDataset)

        def identifiers(values, prefix):
            return {
                str(value): f"{prefix}{index:08d}" if opaque_ids else str(value)
                for index, value in enumerate(values)
            }

        self.files = identifiers(texts, "f")
        if self.retrieval:
            self.queries = identifiers(dataset.queries["query_id"], "q")
            self.documents = identifiers(dataset.corpus["document_id"], "d")

    def row(self, row):
        # Construct a new allowlisted dict even when original IDs are retained.
        if not self.retrieval:
            return {key: self.files[str(row[key])] for key in ("left_id", "right_id")}
        result = {
            "query_id": self.queries[str(row["query_id"])],
            "document_id": self.documents[str(row["document_id"])],
            "query_file_id": self.files[str(row["query_file_id"])],
            "document_file_id": self.files[str(row["document_file_id"])],
        }
        if "candidate_score" in row:
            result.update(candidate_score=row["candidate_score"], candidate_rank=row["candidate_rank"])
        return result

    @contextmanager
    def prepare(self, algorithm, dataset, texts, algorithm_options):
        if algorithm is None or algorithm.prepare_dataset is None:
            yield None
            return

        # Some adapters open dataset.root / file_path while scoring. Export
        # prepared text, never symlinks, original filenames or dataset tables.
        prepared = {self.files[key]: text for key, text in texts.items()}
        with TemporaryDirectory(prefix="matheel-sources-") as directory:
            root = Path(directory)
            paths = [f"source{i:08d}.txt" for i in range(len(prepared))]
            for path, text in zip(paths, prepared.values()):
                (root / path).write_text(text, encoding="utf-8")
            files = pd.DataFrame({"file_id": list(prepared), "file_path": paths})
            view = self._source_dataset(dataset, root, files)
            yield prepare_algorithm_dataset(
                algorithm, view, algorithm_options=algorithm_options, prepared_texts=prepared,
            )

    def _source_dataset(self, dataset, root, files):
        # Rebuild each table to discard indices, attrs and categorical vocabularies.
        language = dataset.metadata.get("language")
        metadata = {"language": language} if isinstance(language, str) else {}
        if not self.retrieval:
            pairs = pd.DataFrame(columns=["left_id", "right_id", "label"])
            return PairDataset(root, files, pairs, metadata)

        def source_table(frame, column, identifiers):
            return pd.DataFrame({
                column: [identifiers[str(key)] for key in frame[column]],
                "file_id": [self.files[str(key)] for key in frame["file_id"]],
            })

        return RetrievalDataset(
            root=root,
            files=files,
            queries=source_table(dataset.queries, "query_id", self.queries),
            corpus=source_table(dataset.corpus, "document_id", self.documents),
            qrels=pd.DataFrame(columns=["query_id", "document_id", "relevance"]),
            metadata=metadata,
        )
