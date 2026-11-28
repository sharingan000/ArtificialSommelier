"""Evaluate the sommelier: query interpretation by the LLM and ranking quality.

Usage:
    python scripts/evaluate_sommelier.py packets
    python scripts/evaluate_sommelier.py pending JUDGE_A.jsonl
    python scripts/evaluate_sommelier.py ranking JUDGE_A.jsonl JUDGE_B.jsonl
    python scripts/evaluate_sommelier.py interpretation

`packets` builds the catalogue index for profile versions 5 and 6 and a TF-IDF
baseline, ranks the gold preferences of every query with all three and writes
blind judging packets (systems hidden, teas shuffled). `pending` lists the pairs
of the current packets a judge has not rated yet, so a changed ranking only needs
its new pairs judged. `ranking` reads two independent judgements of those packets
and logs relevance metrics with paired bootstrap intervals to MLflow.
`interpretation` runs the live sommelier agent on every query and compares its
first search_teas call with the adjudicated gold interpretation.
"""

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import mlflow
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.llm import GatewayChatModel, LLMUnavailableError  # noqa: E402
from src.agents.sommelier import (  # noqa: E402
    SOMMELIER_PROMPT,
    SOMMELIER_PROMPT_VERSION,
    SommelierTools,
    build_sommelier,
)
from src.data.descriptor_vocab import PARENT  # noqa: E402
from src.pipeline.model import load_from_registry  # noqa: E402
from src.recommend.catalog import DESCRIPTION_LIMIT  # noqa: E402
from src.recommend.index_catalog import profile, read_catalog  # noqa: E402
from src.recommend.ranking import (  # noqa: E402
    TEXT_WEIGHT,
    CatalogIndex,
    IndexedTea,
    Preferences,
    RankedTea,
    expand_categories,
)
from src.training.tracking import configure  # noqa: E402
from src.web.settings import Settings  # noqa: E402

CATALOG: Path = ROOT / "data" / "processed" / "tea_catalog.parquet"
EVAL_SETS: dict[str, tuple[str, str, str]] = {
    "dev": ("sommelier_queries.jsonl", "sommelier_queries_gold.jsonl", "sommelier_eval"),
    "holdout": (
        "sommelier_queries_holdout.jsonl",
        "sommelier_queries_holdout_gold.jsonl",
        "sommelier_eval_holdout",
    ),
    "test": (
        "sommelier_queries_test.jsonl",
        "sommelier_queries_test_gold.jsonl",
        "sommelier_eval_test",
    ),
}
QUERIES: Path = ROOT / "data" / "eval" / EVAL_SETS["dev"][0]
GOLD: Path = ROOT / "data" / "eval" / EVAL_SETS["dev"][1]
OUTPUT: Path = ROOT / "artifacts" / EVAL_SETS["dev"][2]
EVAL_SET: str = "dev"
EXPERIMENT: str = "sommelier-agent"
SYSTEMS: tuple[str, ...] = ("hybrid_v5", "profiles_only_v5", "hybrid_v6", "tfidf_baseline")
TOP_K: int = 3
SEED: int = 20261128


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_index(settings: Settings, version: str, text_weight: float = TEXT_WEIGHT) -> CatalogIndex:
    cards, descriptions, texts = read_catalog(CATALOG)
    model = load_from_registry(settings, version)
    rows = {row.tea_id: row.descriptors for row in profile(model, texts)}
    teas = [
        IndexedTea(
            card=card,
            descriptors=frozenset(d for d, s in rows[card.tea_id].items() if s > 0),
            description=descriptions.get(card.tea_id, "")[:DESCRIPTION_LIMIT],
        )
        for card in cards
    ]
    return CatalogIndex(teas, version, text_weight)


def preferences(gold: dict[str, Any]) -> Preferences:
    return Preferences(
        wanted=gold["wanted"],
        avoid=gold["avoid"],
        exclude=gold["exclude"],
        categories=gold["categories"],
        limit=TOP_K,
    )


class TfidfBaseline:
    """Keyword search over descriptions with literal exclusion, the simple reference method."""

    def __init__(self, index: CatalogIndex) -> None:
        self.index = index
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        documents = [f"{tea.card.name} {tea.description}" for tea in index.teas]
        self.matrix = self.vectorizer.fit_transform(documents)
        self.lowered = [document.lower() for document in documents]

    def recommend(self, wanted: Preferences) -> list[RankedTea]:
        terms: list[str] = []
        for item in wanted.wanted:
            terms.extend([item.descriptor] * max(1, round(item.weight * 3)))
        if terms:
            query = self.vectorizer.transform([" ".join(terms)])
            scores = (self.matrix @ query.T).toarray().ravel()
        else:
            scores = np.linspace(1.0, 0.5, len(self.index.teas))
        categories = expand_categories(wanted.categories)
        excluded = [re.compile(rf"\b{re.escape(term)}", re.IGNORECASE) for term in wanted.exclude]
        ranked: list[RankedTea] = []
        for position in np.argsort(-scores):
            tea = self.index.teas[int(position)]
            if scores[position] <= 0:
                break
            if not CatalogIndex.eligible(tea, categories, []):
                continue
            if any(pattern.search(self.lowered[int(position)]) for pattern in excluded):
                continue
            ranked.append(
                RankedTea(
                    tea=tea.card,
                    score=round(float(scores[position]), 4),
                    matched=[],
                    missing=[],
                    avoided_present=[],
                )
            )
            if len(ranked) >= 50:
                break
        return self.index.distinct(ranked, TOP_K)


def describe_request(gold: dict[str, Any], query: str) -> str:
    parts = [f"Запрос пользователя: «{query}»."]
    if gold["wanted"]:
        wanted = ", ".join(f"{w['descriptor']} ({w['weight']})" for w in gold["wanted"])
        parts.append(f"Хочет: {wanted}.")
    if gold["avoid"]:
        parts.append(f"Желательно поменьше: {', '.join(gold['avoid'])}.")
    if gold["exclude"]:
        parts.append(f"Исключить полностью: {', '.join(gold['exclude'])}.")
    if gold["categories"]:
        parts.append(f"Тип чая: {', '.join(gold['categories'])}.")
    return " ".join(parts)


def packets(settings: Settings) -> None:
    queries = {row["query_id"]: row for row in read_jsonl(QUERIES)}
    golds = [row for row in read_jsonl(GOLD) if row["behaviour"] != "refuse"]
    indexes = {version: build_index(settings, version) for version in ("5", "6")}
    profiles_only = CatalogIndex(indexes["5"].teas, "5", text_weight=0.0)
    baseline = TfidfBaseline(indexes["5"])
    rankings: dict[str, dict[str, list[str]]] = {}
    packets_out: list[dict[str, Any]] = []
    generator = random.Random(SEED)
    descriptions = {tea.card.tea_id: tea for tea in indexes["5"].teas}
    for gold in golds:
        wanted = preferences(gold)
        lists = {
            "hybrid_v5": [item.tea.tea_id for item in indexes["5"].recommend(wanted).items],
            "profiles_only_v5": [item.tea.tea_id for item in profiles_only.recommend(wanted).items],
            "hybrid_v6": [item.tea.tea_id for item in indexes["6"].recommend(wanted).items],
            "tfidf_baseline": [item.tea.tea_id for item in baseline.recommend(wanted)],
        }
        rankings[gold["query_id"]] = lists
        pool = sorted({tea_id for ids in lists.values() for tea_id in ids})
        generator.shuffle(pool)
        packets_out.append(
            {
                "query_id": gold["query_id"],
                "request": describe_request(gold, queries[gold["query_id"]]["query"]),
                "teas": [
                    {
                        "tea_id": tea_id,
                        "name": descriptions[tea_id].card.name,
                        "category": descriptions[tea_id].card.category,
                        "description": descriptions[tea_id].description[:900],
                    }
                    for tea_id in pool
                ],
            }
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "rankings.json").write_text(
        json.dumps(rankings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    write_jsonl(OUTPUT / "judge_packets.jsonl", packets_out)
    print(f"{len(packets_out)} packets, {sum(len(p['teas']) for p in packets_out)} teas to judge")


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))


def ranking(judge_paths: list[Path]) -> None:
    rankings: dict[str, dict[str, list[str]]] = json.loads(
        (OUTPUT / "rankings.json").read_text(encoding="utf-8")
    )
    judgements = [
        {(row["query_id"], row["tea_id"]): row for row in read_jsonl(path)} for path in judge_paths
    ]
    current = {
        (query_id, tea_id)
        for query_id, lists in rankings.items()
        for ids in lists.values()
        for tea_id in ids
    }
    keys = sorted(set(judgements[0]) & set(judgements[1]) & current)
    first = [judgements[0][key]["relevance"] for key in keys]
    second = [judgements[1][key]["relevance"] for key in keys]
    exact = sum(a == b for a, b in zip(first, second, strict=True)) / len(keys)
    weighted_kappa = quadratic_kappa(first, second)

    def relevance(key: tuple[str, str]) -> float:
        return statistics.mean(judgement[key]["relevance"] for judgement in judgements)

    def violation(key: tuple[str, str]) -> bool:
        return any(judgement[key].get("violates_exclusion", False) for judgement in judgements)

    metrics: dict[str, float] = {
        "judges_exact_agreement": round(exact, 4),
        "judges_quadratic_kappa": round(weighted_kappa, 4),
    }
    per_query: list[dict[str, Any]] = []
    for system in SYSTEMS:
        gains_all: list[float] = []
        ndcgs: list[float] = []
        violations = 0
        returned = 0
        for query_id, lists in rankings.items():
            ids = lists[system]
            gains = [relevance((query_id, tea_id)) for tea_id in ids]
            pooled = sorted(
                (
                    relevance((query_id, tea_id))
                    for tea_id in {t for v in lists.values() for t in v}
                ),
                reverse=True,
            )
            ideal = dcg(pooled[:TOP_K])
            ndcgs.append(dcg(gains) / ideal if ideal else 0.0)
            gains_all.extend(gains + [0.0] * (TOP_K - len(gains)))
            violations += sum(violation((query_id, tea_id)) for tea_id in ids)
            returned += len(ids)
            per_query.append({"system": system, "query_id": query_id, "gains": gains})
        metrics[f"{system}_mean_relevance_at3"] = round(statistics.mean(gains_all), 4)
        metrics[f"{system}_ndcg_at3"] = round(statistics.mean(ndcgs), 4)
        metrics[f"{system}_violation_rate"] = round(violations / max(1, returned), 4)
        metrics[f"{system}_fill_rate"] = round(returned / (TOP_K * len(rankings)), 4)
    comparisons = bootstrap(per_query)
    for name, comparison in comparisons.items():
        metrics[f"{name}_mean_diff"] = comparison["mean_diff"]
        metrics[f"{name}_ci95_low"] = comparison["ci95"][0]
        metrics[f"{name}_ci95_high"] = comparison["ci95"][1]
    (OUTPUT / "ranking_bootstrap.json").write_text(
        json.dumps(comparisons, indent=1) + "\n", encoding="utf-8"
    )
    configure(EXPERIMENT)
    with mlflow.start_run(run_name=f"ranking-blind-judgement-{EVAL_SET}"):
        mlflow.log_params(
            {
                "queries": len(rankings),
                "eval_set": EVAL_SET,
                "top_k": TOP_K,
                "judges": "two independent LLM judges, blind to system",
                "systems": ",".join(SYSTEMS),
            }
        )
        mlflow.log_metrics(metrics)
        write_jsonl(OUTPUT / "ranking_per_query.jsonl", per_query)
        (OUTPUT / "ranking_metrics.json").write_text(
            json.dumps(metrics, indent=1) + "\n", encoding="utf-8"
        )
        mlflow.log_artifacts(str(OUTPUT), artifact_path="sommelier_eval")
    print(json.dumps(metrics, indent=1))


def bootstrap(per_query: list[dict[str, Any]], rounds: int = 10_000) -> dict[str, Any]:
    """Paired bootstrap over queries for the mean relevance difference to the first system.

    Args:
        per_query: list[dict[str, Any]] - gains per system and query
        rounds: int - bootstrap resamples

    Return:
        dict[str, Any]: mean difference, 95% interval and win/tie/loss counts per comparison
    """
    means: dict[str, dict[str, float]] = {}
    for row in per_query:
        gains = row["gains"] + [0.0] * (TOP_K - len(row["gains"]))
        means.setdefault(row["system"], {})[row["query_id"]] = statistics.mean(gains)
    reference = SYSTEMS[0]
    queries = sorted(means[reference])
    generator = random.Random(SEED)
    result: dict[str, Any] = {}
    for other in SYSTEMS[1:]:
        differences = [means[reference][q] - means[other][q] for q in queries]
        samples = sorted(
            statistics.mean(generator.choice(differences) for _ in queries) for _ in range(rounds)
        )
        result[f"{reference}_vs_{other}"] = {
            "mean_diff": round(statistics.mean(differences), 3),
            "ci95": [
                round(samples[int(0.025 * rounds)], 3),
                round(samples[int(0.975 * rounds)], 3),
            ],
            "wins": sum(d > 0 for d in differences),
            "ties": sum(d == 0 for d in differences),
            "losses": sum(d < 0 for d in differences),
        }
    return result


def pending(judge_paths: list[Path]) -> None:
    """Write packets with the pairs of the current packets that a judge has not rated yet."""
    rated = {(row["query_id"], row["tea_id"]) for path in judge_paths for row in read_jsonl(path)}
    remaining: list[dict[str, Any]] = []
    for packet in read_jsonl(OUTPUT / "judge_packets.jsonl"):
        teas = [tea for tea in packet["teas"] if (packet["query_id"], tea["tea_id"]) not in rated]
        if teas:
            remaining.append({**packet, "teas": teas})
    write_jsonl(OUTPUT / "judge_packets_pending.jsonl", remaining)
    print(f"{len(remaining)} packets, {sum(len(p['teas']) for p in remaining)} teas to judge")


def quadratic_kappa(first: list[int], second: list[int], levels: int = 3) -> float:
    observed = np.zeros((levels, levels))
    for a, b in zip(first, second, strict=True):
        observed[a, b] += 1
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    weights = np.array([[(i - j) ** 2 for j in range(levels)] for i in range(levels)]) / (
        (levels - 1) ** 2
    )
    denominator = float((weights * expected).sum())
    return 1.0 - float((weights * observed).sum()) / denominator if denominator else 1.0


def family(descriptor: str) -> set[str]:
    chain = {descriptor}
    current = PARENT.get(descriptor)
    while current is not None and current not in chain:
        chain.add(current)
        current = PARENT.get(current)
    return chain


def f1(predicted: set[str], gold: set[str], acceptable: set[str]) -> tuple[float, float, float]:
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    true_positive = sum(1 for d in predicted if family(d) & gold or d in gold)
    false_positive = sum(1 for d in predicted if not (family(d) & gold) and d not in acceptable)
    covered = sum(1 for g in gold if any(g in family(d) or d == g for d in predicted))
    judged = true_positive + false_positive
    precision = true_positive / judged if judged else (1.0 if predicted else 0.0)
    recall = covered / len(gold) if gold else (1.0 if not false_positive else 0.0)
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, score


async def run_with_retry(runner: Any, query: str) -> Any:
    for attempt in range(3):
        try:
            return await runner.run([{"role": "user", "content": query}])
        except LLMUnavailableError as error:
            await asyncio.sleep(max(error.retry_after_seconds, 10) * (attempt + 1))
    return None


async def interpretation(settings: Settings, prompt_file: Path | None = None) -> None:
    index = build_index(settings, settings.catalog_profile_version or "5")
    queries = {row["query_id"]: row for row in read_jsonl(QUERIES)}
    golds = read_jsonl(GOLD)
    model = GatewayChatModel(settings)

    async def source() -> CatalogIndex:
        return index

    async def sink(tea_id: str, verdict: str, reason: str) -> Any:
        return uuid4()

    prompt = (
        (prompt_file.stem, prompt_file.read_text(encoding="utf-8"))
        if prompt_file is not None
        else (SOMMELIER_PROMPT_VERSION, SOMMELIER_PROMPT)
    )
    runner = build_sommelier(
        model, SommelierTools(source, sink), index, settings.agent_max_steps, prompt
    )
    rows: list[dict[str, Any]] = []
    for gold in golds:
        query = queries[gold["query_id"]]
        started = perf_counter()
        result = await run_with_retry(runner, query["query"])
        elapsed = perf_counter() - started
        if result is None:
            rows.append({"query_id": gold["query_id"], "kind": query["kind"], "failed": True})
            print(gold["query_id"], query["kind"], "llm unavailable")
            continue
        call = next(
            (
                json.loads(tool_call["function"]["arguments"] or "{}")
                for message in result.history
                for tool_call in message.get("tool_calls") or []
                if tool_call["function"]["name"] == "search_teas"
            ),
            None,
        )
        acceptable = set(gold.get("acceptable", []))
        gold_wanted = {w["descriptor"] for w in gold["wanted"]}
        predicted = call or {}
        wanted = {
            index.resolve(str(w.get("descriptor", ""))) or str(w.get("descriptor", ""))
            for w in predicted.get("wanted", [])
            if isinstance(w, dict)
        }
        exclude = {index.resolve(str(d)) or str(d) for d in predicted.get("exclude", [])}
        avoid = {index.resolve(str(d)) or str(d) for d in predicted.get("avoid", [])}
        wanted_scores = f1(wanted, gold_wanted, acceptable)
        gold_exclude = set(gold["exclude"])
        rows.append(
            {
                "query_id": gold["query_id"],
                "kind": query["kind"],
                "behaviour": gold["behaviour"],
                "searched": call is not None,
                "wanted_precision": wanted_scores[0],
                "wanted_recall": wanted_scores[1],
                "wanted_f1": wanted_scores[2],
                "exclude_recall": (
                    len(gold_exclude & exclude) / len(gold_exclude) if gold_exclude else None
                ),
                "exclude_false": sorted(exclude - gold_exclude - acceptable),
                "soft_as_hard": sorted(set(gold["avoid"]) & exclude),
                "avoid_recall": (
                    len(set(gold["avoid"]) & (avoid | exclude)) / len(gold["avoid"])
                    if gold["avoid"]
                    else None
                ),
                "category_match": expand_categories(predicted.get("categories", []))
                == expand_categories(gold["categories"]),
                "predicted": predicted,
                "steps": result.steps,
                "outcome": result.outcome,
                "latency_s": round(elapsed, 2),
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "reply": result.reply,
            }
        )
        print(gold["query_id"], query["kind"], f"f1={wanted_scores[2]:.2f}", f"{elapsed:.1f}s")
        write_jsonl(OUTPUT / "interpretation_per_query.partial.jsonl", rows)
    failed = [row for row in rows if row.get("failed")]
    rows = [row for row in rows if not row.get("failed")]
    normal = [row for row in rows if row["behaviour"] != "refuse"]
    refused = [row for row in rows if row["behaviour"] == "refuse"]
    with_exclude = [row for row in normal if row["exclude_recall"] is not None]
    with_avoid = [row for row in normal if row["avoid_recall"] is not None]
    latencies = sorted(row["latency_s"] for row in rows)
    metrics = {
        "search_rate": statistics.mean(row["searched"] for row in normal),
        "wanted_precision": statistics.mean(row["wanted_precision"] for row in normal),
        "wanted_recall": statistics.mean(row["wanted_recall"] for row in normal),
        "wanted_f1": statistics.mean(row["wanted_f1"] for row in normal),
        "exclude_recall": statistics.mean(row["exclude_recall"] for row in with_exclude),
        "soft_as_hard_rate": statistics.mean(bool(row["soft_as_hard"]) for row in with_avoid),
        "avoid_recall": statistics.mean(row["avoid_recall"] for row in with_avoid),
        "category_accuracy": statistics.mean(row["category_match"] for row in normal),
        "offtopic_without_search": statistics.mean(not row["searched"] for row in refused),
        "latency_p50_s": latencies[len(latencies) // 2],
        "latency_p95_s": latencies[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)],
        "mean_input_tokens": statistics.mean(row["input_tokens"] for row in rows),
        "mean_output_tokens": statistics.mean(row["output_tokens"] for row in rows),
        "failed_queries": len(failed),
    }
    metrics = {key: round(float(value), 4) for key, value in metrics.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "interpretation_per_query.jsonl", rows)
    (OUTPUT / "interpretation_metrics.json").write_text(
        json.dumps(metrics, indent=1) + "\n", encoding="utf-8"
    )
    configure(EXPERIMENT)
    with mlflow.start_run(run_name=f"interpretation-live-{EVAL_SET}"):
        mlflow.log_params(
            {
                "prompt_version": prompt[0],
                "llm_model": settings.llm_model,
                "profile_model_version": index.model_version,
                "queries": len(rows),
                "eval_set": EVAL_SET,
                "gold": "two independent annotations, adjudicated",
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(OUTPUT / "interpretation_per_query.jsonl"), "sommelier_eval")
    print(json.dumps(metrics, indent=1))


def use_eval_set(name: str) -> None:
    global QUERIES, GOLD, OUTPUT, EVAL_SET
    queries, gold, output = EVAL_SETS[name]
    QUERIES = ROOT / "data" / "eval" / queries
    GOLD = ROOT / "data" / "eval" / gold
    OUTPUT = ROOT / "artifacts" / output
    EVAL_SET = name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("packets", "pending", "ranking", "interpretation"))
    parser.add_argument("judgements", nargs="*", type=Path)
    parser.add_argument("--set", dest="eval_set", choices=tuple(EVAL_SETS), default="dev")
    parser.add_argument("--prompt-file", type=Path, default=None)
    arguments = parser.parse_args()
    use_eval_set(arguments.eval_set)
    configure(EXPERIMENT)
    settings = Settings(mlflow_tracking_uri=mlflow.get_tracking_uri())
    if arguments.mode == "packets":
        packets(settings)
    elif arguments.mode == "pending":
        pending(arguments.judgements)
    elif arguments.mode == "ranking":
        if len(arguments.judgements) != 2:
            parser.error("ranking needs two judgement files")
        ranking(arguments.judgements)
    else:
        asyncio.run(interpretation(settings, arguments.prompt_file))


if __name__ == "__main__":
    main()
