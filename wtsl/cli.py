"""Command-line entry point.

    python -m wtsl.cli prepare            # load + sample transcripts
    python -m wtsl.cli draft-facts        # LLM drafts fact lists -> data/facts_review.csv
    (review the CSV by hand, save as data/facts_gold.csv)
    python -m wtsl.cli summarize          # all models x conditions
    python -m wtsl.cli judge              # LLM judge: is each fact in each summary?
    python -m wtsl.cli analyze            # tables, figures, results.md
    python -m wtsl.cli export-validation  # sample for human-vs-judge check
    python -m wtsl.cli validate-judge --file outputs/judge_validation_filled.csv
    python -m wtsl.cli annotator-agreement --a data/facts_gold_atharva.csv --b data/facts_gold_faisal.csv
    python -m wtsl.cli all --use-drafts   # everything in one go (preliminary, unreviewed labels)

Add --config path/to/config.yaml to any command (default: config.yaml).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .llm import LLM, ModelSpec
from .utils import load_config, read_jsonl


def _paths(cfg: dict) -> dict:
    d, o = cfg["paths"]["data_dir"], cfg["paths"]["out_dir"]
    return {
        "docs": f"{d}/transcripts.jsonl",
        "facts_draft": f"{o}/facts_draft.jsonl",
        "review_csv": f"{d}/facts_review.csv",
        "gold_csv": cfg.get("facts", {}).get("gold_csv", f"{d}/facts_gold.csv"),
        "summaries": f"{o}/summaries.jsonl",
        "judgments": f"{o}/judgments.jsonl",
        "results_dir": f"{o}/results",
        "figures_dir": f"{o}/figures",
        "validation_template": f"{o}/judge_validation_template.csv",
    }


def _llm(cfg: dict, spec: dict) -> LLM:
    return LLM(ModelSpec.from_dict(spec), cfg["paths"]["cache_dir"])


def _docs(cfg: dict, paths: dict, limit: int | None) -> list[dict]:
    docs = read_jsonl(paths["docs"])
    if not docs:
        sys.exit(f"No transcripts at {paths['docs']}. Run 'prepare' first.")
    return docs[:limit] if limit else docs


def cmd_prepare(cfg, paths, args):
    from .data import prepare
    prepare(cfg, paths["docs"])


def cmd_draft(cfg, paths, args):
    from .facts import draft_facts
    if Path(paths["review_csv"]).exists() and not args.force:
        sys.exit(f"{paths['review_csv']} exists (it may hold your edits). Use --force to overwrite.")
    draft_facts(cfg, _docs(cfg, paths, args.limit), _llm(cfg, cfg["models"]["drafter"]),
                paths["facts_draft"], paths["review_csv"])


def _gold_path(paths, args) -> str:
    gold = paths["gold_csv"]
    if not Path(gold).exists():
        sys.exit(f"No reviewed facts at {gold}. Review {paths['review_csv']} and save it there "
                 "(or pass --use-drafts for a preliminary run).")
    return gold


def cmd_summarize(cfg, paths, args):
    from .summarize import run_summaries
    specs = cfg["models"]["summarizers"]
    if args.models:
        specs = [s for s in specs if s["name"] in args.models]
    run_summaries(cfg, _docs(cfg, paths, args.limit), [_llm(cfg, s) for s in specs], paths["summaries"])


def cmd_judge(cfg, paths, args):
    from .facts import load_gold
    from .judge import run_judging
    gold = load_gold(_gold_path(paths, args))
    keep = {d["doc_id"] for d in _docs(cfg, paths, args.limit)}
    summaries = [s for s in read_jsonl(paths["summaries"]) if s["doc_id"] in keep]
    run_judging(cfg, summaries, gold, _llm(cfg, cfg["models"]["judge"]), paths["judgments"])


def cmd_analyze(cfg, paths, args):
    from .analyze import analyze
    analyze(cfg, paths)


def cmd_export_validation(cfg, paths, args):
    from .analyze import export_validation
    export_validation(cfg, paths, n_summaries=args.n)


def cmd_validate_judge(cfg, paths, args):
    from .analyze import score_validation
    score_validation(paths, args.file)


def cmd_annotators(cfg, paths, args):
    from .analyze import score_annotators
    score_annotators(paths, args.a, args.b)


def cmd_all(cfg, paths, args):
    if not Path(paths["docs"]).exists() or args.force:
        cmd_prepare(cfg, paths, args)
    if not Path(paths["review_csv"]).exists():
        cmd_draft(cfg, paths, args)
    cmd_summarize(cfg, paths, args)
    cmd_judge(cfg, paths, args)
    cmd_analyze(cfg, paths, args)


def main(argv=None):
    p = argparse.ArgumentParser(prog="wtsl", description="What the Summary Leaves Out pipeline")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "draft-facts", "summarize", "judge", "analyze", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--limit", type=int, default=None, help="only the first N transcripts")
        sp.add_argument("--force", action="store_true", help="overwrite existing outputs")
        sp.add_argument("--use-drafts", action="store_true",
                        help="use unreviewed drafted facts as labels (preliminary runs only)")
        sp.add_argument("--models", nargs="*", help="only these summarizer names")
    ev = sub.add_parser("export-validation")
    ev.add_argument("--n", type=int, default=20, help="number of summaries to sample")
    vj = sub.add_parser("validate-judge")
    vj.add_argument("--file", required=True)
    aa = sub.add_parser("annotator-agreement")
    aa.add_argument("--a", required=True, help="annotator A's reviewed CSV")
    aa.add_argument("--b", required=True, help="annotator B's reviewed CSV")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    paths = _paths(cfg)
    if getattr(args, "use_drafts", False):
        # read labels straight from the unreviewed draft; never touches your gold file
        paths["gold_csv"] = paths["review_csv"]
        cfg.setdefault("analysis", {})["preliminary"] = True
        print("WARNING: --use-drafts: labels are UNREVIEWED LLM drafts. Results are preliminary.")
    {"prepare": cmd_prepare, "draft-facts": cmd_draft, "summarize": cmd_summarize,
     "judge": cmd_judge, "analyze": cmd_analyze, "all": cmd_all,
     "export-validation": cmd_export_validation, "validate-judge": cmd_validate_judge,
     "annotator-agreement": cmd_annotators}[args.cmd](cfg, paths, args)


if __name__ == "__main__":
    main()
