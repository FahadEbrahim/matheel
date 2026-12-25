import math
from contextlib import contextmanager
from inspect import signature

import pandas as pd

from . import similarity as _similarity
from ._scoring_inputs import ScoringInputs
from .algorithms import (
    attach_algorithm_metadata,
    resolve_pair_algorithm,
    score_pair_with_algorithm,
)
from .calibration import evaluate_threshold
from .datasets import PairDataset, RetrievalDataset, load_code_texts, load_pair_dataset, load_retrieval_dataset
from .feature_weights import resolve_feature_weights
from .model_routing import backend_is_multivector, load_hf_model_info
from .preprocessing import preprocess_code
from .resampling import DataSplit, summarize_metric_samples
from .similarity import calculate_similarity


@contextmanager
def _dataset_scorer(
    dataset, texts, options, *, document_file_ids, query_file_ids=None,
    scorer=None, algorithm=None, algorithm_options=None, opaque_ids=False,
    precompute_multivector=True,
):
    """Prepare one scorer and keep callback inputs separate from evaluation rows."""
    if scorer is not None and algorithm is not None:
        raise ValueError("Use either scorer or algorithm, not both.")
    retrieval = isinstance(dataset, RetrievalDataset)
    left, right = ("query_file_id", "document_file_id") if retrieval else ("left_id", "right_id")
    if scorer is None and algorithm is None:
        documents = set(document_file_ids)
        queries = set(query_file_ids) if retrieval else None
        context = None
        if documents and (not retrieval or queries):
            context = _prepare_builtin_scoring_context(
                texts, options, query_file_ids=queries, document_file_ids=documents,
                precompute_multivector=precompute_multivector,
            )

        def score(row):
            return _score_builtin_pair(context, str(row[left]), str(row[right]), left_is_query=retrieval)

        yield score, None
        return

    if algorithm is not None:
        algorithm = resolve_pair_algorithm(algorithm)
    # Plain scorer callbacks historically received the source text unchanged.
    if algorithm is not None or str(options.get("preprocess_mode")).strip().lower() in {"raw", "trimmed"}:
        texts = _preprocess_algorithm_texts(texts, options)
    inputs = ScoringInputs(dataset, texts, opaque_ids)
    with inputs.prepare(algorithm, dataset, texts, algorithm_options) as context:
        def score(row):
            a, b = texts[str(row[left])], texts[str(row[right])]
            safe_row = inputs.row(row)
            if scorer is not None:
                return scorer(a, b, safe_row)
            return score_pair_with_algorithm(
                a, b, algorithm, algorithm_options=algorithm_options,
                dataset_context=context, row=safe_row,
            )

        yield score, algorithm


def _finite_score(value):
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"Scorers must return finite scores. Got: {value}")
    return score


def _check_score_column(score_column, dataset, *, two_stage=False):
    if isinstance(dataset, PairDataset):
        reserved = {"left_id", "right_id", "label"}
    else:
        reserved = {"query_id", "document_id", "query_file_id", "document_file_id", "relevance"}
        if two_stage:
            reserved.update({"candidate_rank", "candidate_score"})
    if score_column in reserved:
        raise ValueError(f"score_column cannot overwrite the evaluation field {score_column!r}.")


def score_pair_dataset(
    dataset,
    scorer=None,
    similarity_options=None,
    score_column="similarity_score",
    *,
    algorithm=None,
    algorithm_options=None,
    opaque_ids=False,
):
    if not isinstance(dataset, PairDataset):
        dataset = load_pair_dataset(dataset)
    _check_score_column(score_column, dataset)
    texts = load_code_texts(dataset)
    pairs = dataset.pairs.to_dict(orient="records")
    used_ids = (str(pair[key]) for pair in pairs for key in ("left_id", "right_id"))
    with _dataset_scorer(
        dataset, texts, dict(similarity_options or {}), document_file_ids=used_ids,
        scorer=scorer, algorithm=algorithm, algorithm_options=algorithm_options, opaque_ids=opaque_ids,
    ) as (score, resolved_algorithm):
        rows = [{**pair, score_column: _finite_score(score(pair))} for pair in pairs]
    scored = pd.DataFrame(rows)
    if resolved_algorithm is not None:
        attach_algorithm_metadata(scored, resolved_algorithm, algorithm_options=algorithm_options)
    return scored


def pair_classification_metrics(
    scored_pairs,
    threshold=0.5,
    score_column="similarity_score",
    label_column="label",
):
    frame = scored_pairs.copy() if isinstance(scored_pairs, pd.DataFrame) else pd.DataFrame(scored_pairs)
    for column in (score_column, label_column):
        if column not in frame.columns:
            raise ValueError(f"scored_pairs is missing required column: {column}")
    metrics = evaluate_threshold(
        frame.to_dict(orient="records"),
        threshold=threshold,
        score_key=score_column,
        label_key=label_column,
    )
    metrics["pair_count"] = int(len(frame))
    return metrics


def evaluate_pair_dataset(
    dataset,
    threshold=0.5,
    scorer=None,
    similarity_options=None,
    score_column="similarity_score",
    *,
    algorithm=None,
    algorithm_options=None,
    opaque_ids=False,
):
    scored_pairs = score_pair_dataset(
        dataset,
        scorer=scorer,
        similarity_options=similarity_options,
        score_column=score_column,
        algorithm=algorithm,
        algorithm_options=algorithm_options,
        opaque_ids=opaque_ids,
    )
    metrics = pair_classification_metrics(
        scored_pairs,
        threshold=threshold,
        score_column=score_column,
    )
    return scored_pairs, metrics


def score_retrieval_dataset(
    dataset,
    scorer=None,
    similarity_options=None,
    score_column="similarity_score",
    *,
    algorithm=None,
    algorithm_options=None,
    exclude_self_matches=False,
    opaque_ids=False,
):
    if not isinstance(dataset, RetrievalDataset):
        dataset = load_retrieval_dataset(dataset)
    _check_score_column(score_column, dataset)
    texts = load_code_texts(dataset)
    qrels_lookup = _qrels_lookup(dataset.qrels)
    query_rows = dataset.queries.to_dict(orient="records")
    corpus_rows = dataset.corpus.to_dict(orient="records")
    if exclude_self_matches:
        query_files = {str(row["query_id"]): str(row["file_id"]) for row in query_rows}
        document_files = {str(row["document_id"]): str(row["file_id"]) for row in corpus_rows}
        if any(
            relevance > 0 and query_files[query_id] == document_files[document_id]
            for (query_id, document_id), relevance in qrels_lookup.items()
        ):
            raise ValueError("Self-excluded retrieval cannot contain a relevant query/document with the same file_id.")
    rows = []
    with _dataset_scorer(
        dataset, texts, dict(similarity_options or {}),
        query_file_ids=(str(row["file_id"]) for row in query_rows),
        document_file_ids=(str(row["file_id"]) for row in corpus_rows),
        scorer=scorer, algorithm=algorithm, algorithm_options=algorithm_options, opaque_ids=opaque_ids,
    ) as (score, resolved_algorithm):
        for query in query_rows:
            query_id = str(query["query_id"])
            query_file_id = str(query["file_id"])
            for document in corpus_rows:
                document_id = str(document["document_id"])
                document_file_id = str(document["file_id"])
                if exclude_self_matches and query_file_id == document_file_id:
                    continue
                row = {
                    "query_id": query_id,
                    "document_id": document_id,
                    "query_file_id": query_file_id,
                    "document_file_id": document_file_id,
                }
                value = _finite_score(score(row))
                row["relevance"] = float(qrels_lookup.get((query_id, document_id), 0.0))
                row[score_column] = value
                rows.append(row)

    scored = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        "query_id", "document_id", "query_file_id", "document_file_id", "relevance", score_column,
    ])
    if resolved_algorithm is not None:
        attach_algorithm_metadata(scored, resolved_algorithm, algorithm_options=algorithm_options)
    return scored


def _prepare_builtin_scoring_context(
    texts,
    options,
    query_file_ids=None,
    document_file_ids=None,
    *,
    precompute_multivector=True,
):
    options = dict(options or {})
    signature(calculate_similarity).bind("", "", **options)

    chunking_method = _similarity.normalize_chunking_method(
        options.get("chunking_method", "none")
    )
    chunk_aggregation = _similarity.normalize_chunk_aggregation(
        options.get("chunk_aggregation", "mean")
    )
    _similarity.validate_code_metric_options(
        options.get("code_metric_weight", 0.0),
        options.get("codebleu_component_weights"),
    )
    edit_weights, prefix_weight = _similarity.validate_edit_distance_options(
        options.get("levenshtein_weights"),
        jaro_winkler_prefix_weight=options.get(
            "jaro_winkler_prefix_weight",
            0.1,
        ),
    )
    winnowing_kgram, winnowing_window, gst_min_match_length = _similarity.validate_lexical_baseline_options(
        winnowing_kgram=options.get("winnowing_kgram", 5),
        winnowing_window=options.get("winnowing_window", 4),
        gst_min_match_length=options.get("gst_min_match_length", 5),
    )
    _similarity.normalize_lexical_tokenizer(options.get("lexical_tokenizer", "raw"))

    resolved_weights = resolve_feature_weights(
        feature_weights=options.get("feature_weights"),
        code_metric_weight=options.get("code_metric_weight", 0.0),
    )
    _similarity.validate_active_code_metric_weight(
        options.get("code_metric", "none"),
        resolved_weights,
    )

    requested_backend = options.get("vector_backend", "auto")
    model_name = options.get("model_name", _similarity.DEFAULT_MODEL_NAME)
    model_info = None
    if (
        resolved_weights.get("semantic", 0.0) > 0.0
        and str(requested_backend or "auto").strip().lower() in {"", "auto"}
    ):
        model_info = load_hf_model_info(model_name or _similarity.DEFAULT_MODEL_NAME)
    vector_backend, static_vector_dim = _similarity.validate_vector_options(
        requested_backend,
        options.get("static_vector_dim", 256),
        model_name=model_name,
        model_info=model_info,
    )
    selected_similarity = _similarity.normalize_similarity_function_name(
        options.get("similarity_function", "cosine")
    )
    selected_pooling = _similarity.normalize_pooling_method_name(
        options.get("pooling_method", "mean")
    )
    normalize_semantic_scores = bool(options.get("normalize_semantic_scores", False))
    _similarity.validate_semantic_score_scale_options(
        resolved_weights,
        vector_backend,
        selected_similarity,
        normalize_semantic_scores=normalize_semantic_scores,
    )

    prepared_texts = _preprocess_algorithm_texts(texts, options)
    semantic_weight = float(resolved_weights.get("semantic", 0.0))
    nonsemantic_weights = {
        name: float(weight)
        for name, weight in resolved_weights.items()
        if name != "semantic" and float(weight) > 0.0
    }
    nonsemantic_weight = float(sum(nonsemantic_weights.values()))
    nonsemantic_options = None
    if nonsemantic_weight > 0.0:
        nonsemantic_options = dict(options)
        nonsemantic_options.update(
            {
                # The texts are already prepared. Legacy "none" would trim raw inputs.
                "preprocess_mode": "raw",
                "chunking_method": chunking_method,
                "chunk_aggregation": chunk_aggregation,
                "feature_weights": nonsemantic_weights,
                "code_metric_weight": 0.0,
            }
        )

    context = {
        "texts": prepared_texts,
        "semantic_weight": semantic_weight,
        "nonsemantic_weight": nonsemantic_weight,
        "nonsemantic_options": nonsemantic_options,
        "vector_backend": vector_backend,
        "similarity_function": selected_similarity,
        "normalize_semantic_scores": normalize_semantic_scores,
        "multivector_bidirectional": bool(
            options.get("multivector_bidirectional", False)
        ),
        "embeddings": {},
    }
    # Reuse deterministic lexical preparation across every pair/candidate in a
    # dataset. The collection scorer already follows this approach. Keep the
    # general code-metric path intact; its parameters and parser work differ.
    if nonsemantic_weight > 0.0 and "code_metric" not in nonsemantic_weights:
        lexical_weights = resolve_feature_weights(feature_weights=nonsemantic_weights)
        context["prepared_lexical"] = {
            "weights": lexical_weights, "tokens": {}, "fingerprints": {},
            "levenshtein_weights": edit_weights, "jaro_winkler_prefix_weight": prefix_weight,
            "winnowing_kgram": winnowing_kgram, "winnowing_window": winnowing_window,
            "gst_min_match_length": gst_min_match_length,
        }
        prepared = context["prepared_lexical"]
        if lexical_weights.get("winnowing", 0.0) or lexical_weights.get("gst", 0.0):
            used_ids = set(query_file_ids or ()) | set(document_file_ids or ())
            used_texts = {prepared_texts[str(key)] for key in used_ids} if used_ids else set(prepared_texts.values())
            for text in used_texts:
                tokens = _similarity.tokenize_for_lexical_matching(
                    text, lexical_tokenizer=options.get("lexical_tokenizer", "raw"),
                    code_language=options.get("code_language"),
                )
                prepared["tokens"][text] = tokens
                if lexical_weights.get("winnowing", 0.0):
                    prepared["fingerprints"][text] = _similarity._winnowing_fingerprints(
                        tokens, kgram_size=winnowing_kgram, window_size=winnowing_window,
                    )
    if semantic_weight <= 0.0:
        return context

    model = _similarity.load_backend_model(
        model_name,
        vector_backend=vector_backend,
        device=options.get("device", "auto"),
        similarity_function=selected_similarity,
        pooling_method=selected_pooling,
        max_token_length=options.get("max_token_length"),
    )
    query_ids = {
        str(file_id)
        for file_id in (query_file_ids or ())
        if str(file_id) in prepared_texts
    }
    document_ids = {
        str(file_id)
        for file_id in (document_file_ids or ())
        if str(file_id) in prepared_texts
    }
    if backend_is_multivector(vector_backend):
        _add_semantic_embeddings(
            context,
            model,
            prepared_texts,
            query_ids,
            is_query=True,
            options=options,
            chunking_method=chunking_method,
            chunk_aggregation=chunk_aggregation,
            static_vector_dim=static_vector_dim,
            selected_pooling=selected_pooling,
        )
        _add_semantic_embeddings(
            context,
            model,
            prepared_texts,
            document_ids,
            is_query=False,
            options=options,
            chunking_method=chunking_method,
            chunk_aggregation=chunk_aggregation,
            static_vector_dim=static_vector_dim,
            selected_pooling=selected_pooling,
        )
    else:
        _add_semantic_embeddings(
            context,
            model,
            prepared_texts,
            query_ids | document_ids,
            is_query=False,
            options=options,
            chunking_method=chunking_method,
            chunk_aggregation=chunk_aggregation,
            static_vector_dim=static_vector_dim,
            selected_pooling=selected_pooling,
        )
    if backend_is_multivector(vector_backend):
        if precompute_multivector:
            _add_multivector_scores(
                context,
                prepared_texts,
                query_ids=query_ids,
                document_ids=document_ids,
            )
    return context


def _add_multivector_scores(context, prepared_texts, query_ids, document_ids):
    left_role = bool(query_ids)
    left_ids = query_ids if left_role else document_ids
    left_texts = list(dict.fromkeys(prepared_texts[file_id] for file_id in sorted(left_ids)))
    right_texts = list(
        dict.fromkeys(prepared_texts[file_id] for file_id in sorted(document_ids))
    )
    scores = _similarity.multivector_similarity_matrix(
        [context["embeddings"][(left_role, text)] for text in left_texts],
        [context["embeddings"][(False, text)] for text in right_texts],
        bidirectional=context["multivector_bidirectional"],
    )
    context["multivector_scores"] = {
        (left_role, left_text, right_text): float(scores[left_index, right_index])
        for left_index, left_text in enumerate(left_texts)
        for right_index, right_text in enumerate(right_texts)
    }


def _add_semantic_embeddings(
    context,
    model,
    prepared_texts,
    file_ids,
    *,
    is_query,
    options,
    chunking_method,
    chunk_aggregation,
    static_vector_dim,
    selected_pooling,
):
    unique_texts = list(
        dict.fromkeys(prepared_texts[file_id] for file_id in sorted(file_ids))
    )
    if not unique_texts:
        return
    embeddings = _similarity.build_document_embeddings(
        model,
        unique_texts,
        chunking_method=chunking_method,
        chunk_size=options.get("chunk_size", 200),
        chunk_overlap=options.get("chunk_overlap", 0),
        max_chunks=options.get("max_chunks", 0),
        chunk_aggregation=chunk_aggregation,
        chunk_language=options.get("chunk_language", "text"),
        chunker_options=options.get("chunker_options"),
        vector_backend=context["vector_backend"],
        static_vector_dim=static_vector_dim,
        static_vector_lowercase=bool(options.get("static_vector_lowercase", True)),
        pooling_method=selected_pooling,
        is_query=is_query,
    )
    role = bool(is_query) if backend_is_multivector(context["vector_backend"]) else False
    for text, embedding in zip(unique_texts, embeddings, strict=True):
        context["embeddings"][(role, text)] = embedding


def _score_builtin_pair(context, left_id, right_id, left_is_query=False):
    left_text = context["texts"][str(left_id)]
    right_text = context["texts"][str(right_id)]
    score = 0.0
    if context["semantic_weight"] > 0.0:
        multivector = backend_is_multivector(context["vector_backend"])
        left_role = bool(left_is_query) if multivector else False
        embedding1 = context["embeddings"][(left_role, left_text)]
        embedding2 = context["embeddings"][(False, right_text)]
        score_key = (left_role, left_text, right_text)
        semantic_score = context.get("multivector_scores", {}).get(score_key)
        if semantic_score is None:
            semantic_score = _similarity.semantic_similarity(
                embedding1,
                embedding2,
                vector_backend=context["vector_backend"],
                multivector_bidirectional=context["multivector_bidirectional"],
                similarity_function=context["similarity_function"],
                normalize_semantic_scores=context["normalize_semantic_scores"],
            )
        score += context["semantic_weight"] * float(semantic_score)

    if context["nonsemantic_weight"] > 0.0:
        prepared = context.get("prepared_lexical")
        if prepared is None:
            nonsemantic_score = calculate_similarity(left_text, right_text, **context["nonsemantic_options"])
        else:
            scores = {}
            if prepared["weights"].get("winnowing", 0.0):
                scores["winnowing"] = _similarity._winnowing_similarity_from_fingerprints(
                    prepared["fingerprints"][left_text], prepared["fingerprints"][right_text],
                )
            if prepared["weights"].get("gst", 0.0):
                scores["gst"] = _similarity.gst_similarity_from_tokens(
                    prepared["tokens"][left_text], prepared["tokens"][right_text],
                    min_match_length=prepared["gst_min_match_length"],
                )
            nonsemantic_score = _similarity.combined_similarity_from_embeddings(
                left_text, right_text, None, None, prepared["weights"],
                extra_feature_scores=scores,
                levenshtein_weights=prepared["levenshtein_weights"],
                jaro_winkler_prefix_weight=prepared["jaro_winkler_prefix_weight"],
            )
        score += context["nonsemantic_weight"] * float(nonsemantic_score)
    return float(score)


def retrieval_ranking_metrics(
    scored_results,
    qrels=None,
    k=10,
    score_column="similarity_score",
    query_column="query_id",
    document_column="document_id",
    relevance_column="relevance",
    query_ids=None,
    *,
    include_map_at_r=False,
):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    frame = scored_results.copy() if isinstance(scored_results, pd.DataFrame) else pd.DataFrame(scored_results)
    for column in (query_column, document_column, score_column):
        if column not in frame.columns:
            raise ValueError(f"scored_results is missing required column: {column}")

    if qrels is None:
        if relevance_column not in frame.columns:
            raise ValueError(f"scored_results is missing required column: {relevance_column}")
        qrels_frame = frame[[query_column, document_column, relevance_column]].copy()
    else:
        qrels_frame = qrels.copy() if isinstance(qrels, pd.DataFrame) else pd.DataFrame(qrels)
        for column in (query_column, document_column, relevance_column):
            if column not in qrels_frame.columns:
                raise ValueError(f"qrels is missing required column: {column}")

    frame = frame.copy()
    frame[score_column] = frame[score_column].map(_normalize_finite_score)
    _reject_duplicate_results(
        frame,
        query_column=query_column,
        document_column=document_column,
    )
    qrels_lookup = _qrels_lookup(
        qrels_frame,
        query_column=query_column,
        document_column=document_column,
        relevance_column=relevance_column,
    )
    results_by_query = dict(iter(frame.groupby(frame[query_column].astype(str), sort=False)))
    relevant_by_query = {}
    for (query_id, document_id), relevance in qrels_lookup.items():
        relevant_documents = relevant_by_query.setdefault(query_id, {})
        if relevance > 0:
            relevant_documents[document_id] = relevance
    declared_query_ids = {str(value) for value in (() if query_ids is None else query_ids)}
    query_ids = sorted(results_by_query.keys() | relevant_by_query.keys() | declared_query_ids)
    empty_results = frame.iloc[:0]

    average_precisions = []
    average_precisions_at_r = []
    reciprocal_ranks = []
    precision_at_k_values = []
    recall_at_k_values = []
    ndcg_at_k_values = []
    relevant_count = 0

    for query_id in query_ids:
        relevant_by_document = relevant_by_query.get(query_id, {})
        relevant_count += len(relevant_by_document)
        ranked = _rank_query_results(
            results_by_query.get(query_id, empty_results),
            document_column=document_column,
            score_column=score_column,
        )
        ranked_documents = ranked[document_column].astype(str).tolist()

        average_precisions.append(_average_precision(ranked_documents, relevant_by_document))
        if include_map_at_r:
            average_precisions_at_r.append(
                _average_precision(ranked_documents[:len(relevant_by_document)], relevant_by_document)
            )
        reciprocal_ranks.append(_reciprocal_rank(ranked_documents, relevant_by_document))
        precision_at_k_values.append(_precision_at_k(ranked_documents, relevant_by_document, k))
        recall_at_k_values.append(_recall_at_k(ranked_documents, relevant_by_document, k))
        ndcg_at_k_values.append(_ndcg_at_k(ranked_documents, relevant_by_document, k))

    metrics = {
        "query_count": int(len(query_ids)),
        "result_count": int(len(frame)),
        "relevant_count": int(relevant_count),
        "k": int(k),
        "mean_average_precision": _mean(average_precisions),
        "mean_reciprocal_rank": _mean(reciprocal_ranks),
        "precision_at_k": _mean(precision_at_k_values),
        "recall_at_k": _mean(recall_at_k_values),
        "ndcg_at_k": _mean(ndcg_at_k_values),
    }
    if include_map_at_r:
        metrics["mean_average_precision_at_r"] = _mean(average_precisions_at_r)
    return metrics


def evaluate_retrieval_dataset(
    dataset,
    k=10,
    scorer=None,
    similarity_options=None,
    score_column="similarity_score",
    *,
    algorithm=None,
    algorithm_options=None,
    exclude_self_matches=False,
    include_map_at_r=False,
    opaque_ids=False,
):
    if not isinstance(dataset, RetrievalDataset):
        dataset = load_retrieval_dataset(dataset)
    scored_results = score_retrieval_dataset(
        dataset,
        scorer=scorer,
        similarity_options=similarity_options,
        score_column=score_column,
        algorithm=algorithm,
        algorithm_options=algorithm_options,
        opaque_ids=opaque_ids,
        exclude_self_matches=exclude_self_matches,
    )
    metrics = retrieval_ranking_metrics(
        scored_results,
        qrels=dataset.qrels,
        k=k,
        score_column=score_column,
        query_ids=dataset.queries["query_id"],
        include_map_at_r=include_map_at_r,
    )
    return scored_results, metrics


def evaluate_pair_resamples(
    scored_pairs,
    splits,
    threshold=0.5,
    score_column="similarity_score",
    label_column="label",
    metric_columns=None,
    confidence=0.95,
):
    frame = scored_pairs.copy() if isinstance(scored_pairs, pd.DataFrame) else pd.DataFrame(scored_pairs)
    rows = []
    for split in _normalize_splits(splits):
        subset = _test_subset(frame, split, item_label="pair rows")
        row = _split_metadata(split)
        row.update(
            pair_classification_metrics(
                subset,
                threshold=threshold,
                score_column=score_column,
                label_column=label_column,
            )
        )
        rows.append(row)

    metrics = pd.DataFrame(rows)
    summary = summarize_metric_samples(
        metrics,
        metric_columns=metric_columns or ("accuracy", "precision", "recall", "f1"),
        confidence=confidence,
    )
    return metrics, summary


def evaluate_retrieval_resamples(
    scored_results,
    splits,
    qrels=None,
    k=10,
    score_column="similarity_score",
    query_column="query_id",
    document_column="document_id",
    relevance_column="relevance",
    metric_columns=None,
    confidence=0.95,
):
    """Evaluate splits indexed by sorted query IDs from results and explicit qrels.

    Judged queries without returned results remain in the evaluation with zero
    ranking scores, including folds made up entirely of such queries.
    """
    frame = scored_results.copy() if isinstance(scored_results, pd.DataFrame) else pd.DataFrame(scored_results)
    if query_column not in frame.columns:
        raise ValueError(f"scored_results is missing required column: {query_column}")
    qrels_frame = qrels.copy() if isinstance(qrels, pd.DataFrame) else None
    if qrels is not None and qrels_frame is None:
        qrels_frame = pd.DataFrame(qrels)
    query_ids = set(frame[query_column].astype(str))
    if qrels_frame is not None:
        for column in (query_column, document_column, relevance_column):
            if column not in qrels_frame.columns:
                raise ValueError(f"qrels is missing required column: {column}")
        query_ids.update(qrels_frame[query_column].astype(str))
    query_ids = tuple(sorted(query_ids))

    rows = []
    for split in _normalize_splits(splits):
        selected_queries = _selected_query_ids(query_ids, split)
        subset = frame[frame[query_column].astype(str).isin(selected_queries)].copy()
        split_qrels = None
        if qrels_frame is not None:
            split_qrels = qrels_frame[qrels_frame[query_column].astype(str).isin(selected_queries)].copy()

        row = _split_metadata(split)
        row.update(
            retrieval_ranking_metrics(
                subset,
                qrels=split_qrels,
                k=k,
                score_column=score_column,
                query_column=query_column,
                document_column=document_column,
                relevance_column=relevance_column,
            )
        )
        rows.append(row)

    metrics = pd.DataFrame(rows)
    summary = summarize_metric_samples(
        metrics,
        metric_columns=metric_columns
        or (
            "mean_average_precision",
            "mean_reciprocal_rank",
            "precision_at_k",
            "recall_at_k",
            "ndcg_at_k",
        ),
        confidence=confidence,
    )
    return metrics, summary


def _qrels_lookup(
    qrels,
    query_column="query_id",
    document_column="document_id",
    relevance_column="relevance",
):
    frame = qrels.copy() if isinstance(qrels, pd.DataFrame) else pd.DataFrame(qrels)
    lookup = {}
    for row in frame.to_dict(orient="records"):
        query_id = str(row[query_column])
        document_id = str(row[document_column])
        relevance = _normalize_nonnegative_relevance(row[relevance_column])
        lookup[(query_id, document_id)] = max(lookup.get((query_id, document_id), 0.0), relevance)
    return lookup


def _preprocess_algorithm_texts(texts, similarity_options):
    preprocess_mode = (similarity_options or {}).get("preprocess_mode", "none")
    code_language = (similarity_options or {}).get("code_language")
    return {
        file_id: preprocess_code(text, mode=preprocess_mode, language=code_language)
        for file_id, text in texts.items()
    }


def _rank_query_results(frame, document_column, score_column):
    if frame.empty:
        return frame.copy()
    return frame.sort_values(
        by=[score_column, document_column],
        ascending=[False, True],
        kind="mergesort",
    )


def _reject_duplicate_results(frame, query_column, document_column):
    pairs = frame[[query_column, document_column]].astype(str)
    duplicate_mask = pairs.duplicated(subset=[query_column, document_column], keep=False)
    if not bool(duplicate_mask.any()):
        return
    duplicate_pairs = sorted(
        {
            f"{row[query_column]}->{row[document_column]}"
            for row in pairs.loc[duplicate_mask, [query_column, document_column]].to_dict(orient="records")
        }
    )
    preview = ", ".join(duplicate_pairs[:5])
    if len(duplicate_pairs) > 5:
        preview = f"{preview}, ..."
    raise ValueError(f"scored_results contains duplicate query/document result rows: {preview}")


def _average_precision(ranked_documents, relevant_by_document):
    if not relevant_by_document:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, document_id in enumerate(ranked_documents, start=1):
        if document_id in relevant_by_document:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_by_document)


def _reciprocal_rank(ranked_documents, relevant_by_document):
    for rank, document_id in enumerate(ranked_documents, start=1):
        if document_id in relevant_by_document:
            return 1.0 / rank
    return 0.0


def _precision_at_k(ranked_documents, relevant_by_document, k):
    top_documents = ranked_documents[:k]
    hits = sum(1 for document_id in top_documents if document_id in relevant_by_document)
    return hits / k


def _recall_at_k(ranked_documents, relevant_by_document, k):
    if not relevant_by_document:
        return 0.0
    top_documents = ranked_documents[:k]
    hits = sum(1 for document_id in top_documents if document_id in relevant_by_document)
    return hits / len(relevant_by_document)


def _ndcg_at_k(ranked_documents, relevant_by_document, k):
    ideal_relevances = sorted(relevant_by_document.values(), reverse=True)[:k]
    ideal_dcg = _discounted_cumulative_gain(ideal_relevances)
    if ideal_dcg == 0.0:
        return 0.0
    ranked_relevances = [relevant_by_document.get(document_id, 0.0) for document_id in ranked_documents[:k]]
    return _discounted_cumulative_gain(ranked_relevances) / ideal_dcg


def _discounted_cumulative_gain(relevances):
    return sum(relevance / math.log2(rank + 1) for rank, relevance in enumerate(relevances, start=1))


def _mean(values):
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _normalize_finite_score(value):
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Scores must be finite. Got: {value}")
    return numeric


def _normalize_nonnegative_relevance(value):
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"Relevance values must be finite and non-negative. Got: {value}")
    return numeric


def _normalize_splits(splits):
    if isinstance(splits, DataSplit):
        selected = (splits,)
    else:
        selected = tuple(splits)
    if not selected:
        raise ValueError("At least one split is required.")
    return selected


def _split_metadata(split):
    return {
        "split": str(split.name),
        "split_method": str(split.method),
        "train_count": int(len(split.train_indices)),
        "validation_count": int(len(split.validation_indices)),
        "test_count": int(len(split.test_indices)),
    }


def _test_subset(frame, split, item_label):
    indices = _checked_indices(split.test_indices, len(frame), split.name)
    if not indices:
        raise ValueError(f"Split {split.name!r} has no test {item_label}.")
    return frame.iloc[list(indices)].copy()


def _selected_query_ids(query_ids, split):
    indices = _checked_indices(split.test_indices, len(query_ids), split.name)
    if not indices:
        raise ValueError(f"Split {split.name!r} has no test queries.")
    return {query_ids[index] for index in indices}


def _checked_indices(indices, item_count, split_name):
    checked = tuple(int(index) for index in indices)
    invalid = [index for index in checked if index < 0 or index >= item_count]
    if invalid:
        raise ValueError(f"Split {split_name!r} contains out-of-range test indices: {invalid}")
    return checked
