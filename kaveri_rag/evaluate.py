"""Score every retrieval configuration on the golden set, and optionally the answers.

    python -m kaveri_rag.evaluate --embedder bge-small                 # retrieval only
    python -m kaveri_rag.evaluate --embedder bge-small --answers       # + Claude answers and judge
    python -m kaveri_rag.evaluate --embedder bge-small --gate          # exit 1 if below thresholds

Retrieval metrics use the 90 answerable questions. A retrieved chunk is a hit
when it contains one of the question's evidence passages word for word.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

from kaveri_rag import store
from kaveri_rag.retrieval import CONFIGS, Retriever, ingest

ROOT = Path(__file__).resolve().parents[1]
SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return SPACE.sub(" ", text).strip().lower()


def first_hit_rank(chunks: list[dict], evidence: list[str]) -> int | None:
    wanted = [normalise(e) for e in evidence]
    for rank, chunk in enumerate(chunks, 1):
        body = normalise(chunk["text"])
        if any(w in body for w in wanted):
            return rank
    return None


def retrieval_metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r is not None and r <= k) / n
    return {"hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5),
            "mrr@10": sum(1 / r for r in ranks if r is not None and r <= 10) / n}


def run(dsn: str, embedder: str, configs: list[str], with_answers: bool) -> dict:
    golden = yaml.safe_load((ROOT / "evals" / "golden.yaml").read_text())
    conn = store.connect(dsn)
    started = time.perf_counter()
    counts = ingest(conn, ROOT / "corpus", embedder)
    report = {"embedder": embedder, "questions": len(golden), "chunks": counts,
              "ingest_seconds": round(time.perf_counter() - started, 1), "configs": {}}

    for name in configs:
        retriever = Retriever(conn, CONFIGS[name], embedder)
        ranks, misses, by_kind, latencies, context_words = [], [], {}, [], []
        graded = []
        for item in golden:
            t0 = time.perf_counter()
            top = retriever.search(item["question"], k=10)
            latencies.append((time.perf_counter() - t0) * 1000)
            context_words.append(sum(len(c["text"].split()) for c in top[:5]))
            if item["evidence"]:
                rank = first_hit_rank(top, item["evidence"])
                ranks.append(rank)
                by_kind.setdefault(item["kind"], []).append(rank)
                if rank is None or rank > 5:
                    misses.append(item["id"])
            if with_answers:
                from kaveri_rag import answer as ans
                text = ans.answer(item["question"], top[:5])
                g = ans.judge(item["question"], item["answer"], text, top[:5])
                graded.append({"id": item["id"], "kind": item["kind"], **g.__dict__})

        latencies.sort()
        result = {**retrieval_metrics(ranks),
                  "hit@5_by_kind": {k: retrieval_metrics(v)["hit@5"] for k, v in sorted(by_kind.items())},
                  "missed_at_5": misses,
                  "p95_ms": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
                  "context_words@5": round(sum(context_words) / len(context_words))}
        if graded:
            answerable = [g for g in graded if g["kind"] != "unanswerable"]
            unanswerable = [g for g in graded if g["kind"] == "unanswerable"]
            result["answers"] = {
                "faithfulness": sum(g["faithful"] for g in graded) / len(graded),
                "correctness": sum(g["correct"] for g in answerable) / len(answerable),
                "refused_when_unanswerable": sum(g["refused"] for g in unanswerable) / len(unanswerable),
                "refused_when_answerable": sum(g["refused"] for g in answerable) / len(answerable),
            }
            result["graded"] = graded
        report["configs"][name] = result
    return report


def scorecard(report: dict) -> str:
    chunks = ", ".join(f"{k} {v}" for k, v in report["chunks"].items())
    lines = [f"Embedder `{report['embedder']}`, {report['questions']} questions "
             f"(90 answerable for retrieval), chunks: {chunks}", "",
             "| Config | hit@1 | hit@3 | hit@5 | MRR@10 | Words in top 5 | p95 ms |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["configs"].items():
        lines.append(f"| {name} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['hit@5']:.2f} | "
                     f"{r['mrr@10']:.2f} | {r['context_words@5']} | {r['p95_ms']} |")
    kinds = sorted({k for r in report["configs"].values() for k in r["hit@5_by_kind"]})
    lines += ["", "hit@5 by question kind:", "",
              "| Config | " + " | ".join(kinds) + " |", "|---|" + "---:|" * len(kinds)]
    for name, r in report["configs"].items():
        lines.append(f"| {name} | " + " | ".join(f"{r['hit@5_by_kind'].get(k, 0):.2f}" for k in kinds) + " |")
    if any("answers" in r for r in report["configs"].values()):
        lines += ["", "| Config | Faithful | Correct | Refused when unanswerable | Refused when answerable |",
                  "|---|---:|---:|---:|---:|"]
        for name, r in report["configs"].items():
            a = r.get("answers")
            if a:
                lines.append(f"| {name} | {a['faithfulness']:.2f} | {a['correctness']:.2f} | "
                             f"{a['refused_when_unanswerable']:.2f} | {a['refused_when_answerable']:.2f} |")
    lines += ["", "Missed at 5: " + "; ".join(f"{n}: {', '.join(r['missed_at_5']) or 'none'}"
                                              for n, r in report["configs"].items())]
    return "\n".join(lines)


def gate(report: dict, thresholds: dict) -> list[str]:
    failures = []
    for config, limits in thresholds.items():
        result = report["configs"].get(config)
        if result is None:
            failures.append(f"{config}: not evaluated")
            continue
        for metric, minimum in limits.items():
            value = result.get(metric, result.get("answers", {}).get(metric))
            if value is None:
                continue  # answer metrics are skipped when answers were not run
            if value < minimum:
                failures.append(f"{config} {metric} = {value:.3f}, below the agreed {minimum}")
    return failures


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate retrieval (and answers) on the golden set")
    p.add_argument("--dsn", default=os.environ.get("KAVERI_RAG_DSN", "postgresql://postgres:postgres@localhost:5432/kaveri_rag"))
    p.add_argument("--embedder", default="bge-small", choices=["bge-small", "hashing"])
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--answers", action="store_true", help="also generate and judge answers (needs ANTHROPIC_API_KEY)")
    p.add_argument("--gate", action="store_true", help="exit 1 if evals/thresholds.yaml is not met")
    p.add_argument("--out", default="evals/results")
    a = p.parse_args()

    report = run(a.dsn, a.embedder, a.configs.split(","), a.answers)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"report-{a.embedder}.json").write_text(json.dumps(report, indent=2))
    card = scorecard(report)
    (out / f"scorecard-{a.embedder}.md").write_text(card + "\n")
    print(card)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write("## Retrieval scorecard\n\n" + card + "\n")

    if a.gate:
        path = ROOT / "evals" / "thresholds.yaml"
        if not path.exists():
            print("\nNo thresholds agreed yet (evals/thresholds.yaml is missing): measured only, not gated")
            return
        thresholds = yaml.safe_load(path.read_text())
        failures = gate(report, thresholds)
        if failures:
            print("\nGATE FAILED\n" + "\n".join(failures), file=sys.stderr)
            sys.exit(1)
        print("\nGate passed")


if __name__ == "__main__":
    main()
