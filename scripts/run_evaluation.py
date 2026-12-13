"""Run a bounded batch and save results for review."""
import argparse
import json
import os
from pathlib import Path

from evaluation.checkpoints import checkpoint_path, load_checkpoint
from evaluation.evaluator import evaluate_agent, result_views
from utils.source_urls import public_source


def _report(results, *, show_answers=False):
    rows = results.to_dict(orient="records")
    attached = sum(row["Requires attachment"] for row in rows)
    print(f"Benchmark questions: {len(rows)}")
    print(f"Without attachments: {len(rows) - attached}; with attachments: {attached}")
    for status in ("Completed", "Pending", "Failed", "Attachment blocked"):
        print(f"{status}: {sum(row['Status'] == status for row in rows)}")
    for row in rows:
        if show_answers and row["Submitted Answer"]:
            print(json.dumps({"task_id": row["Task ID"], "answer": row["Submitted Answer"]}, ensure_ascii=True))
        if isinstance(row["Metrics"], dict):
            print(json.dumps({"task_id": row["Task ID"], "status": row["Status"],
                              "seconds": row["Seconds"], "stage": row["Stage"], **row["Metrics"]}))
        if isinstance(row["Recheck"], dict):
            print(json.dumps({"task_id": row["Task ID"], "recheck": row["Recheck"]}))
    print("Submission: Not performed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True, help="Hugging Face username for the existing checkpoint.")
    parser.add_argument("--no-attachments", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--manifest", type=Path, help="Optional local copy of the complete official question manifest.")
    parser.add_argument("--no-submit", action="store_true", help="This command always saves results without submitting.")
    parser.add_argument("--source-url", action="append", default=[],
                        help="Public source to inspect during a targeted recheck. Repeat for up to three sources.")
    parser.add_argument("--source-only", action="store_true",
                        help="Read only the supplied pages and skip model-driven search.")
    parser.add_argument("--source-focus", default="", help="Keywords for the supplied page in source-only mode.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true", help="Resume pending or provider-paused questions (default).")
    modes.add_argument("--retry-failed", action="store_true", help="Retry previously failed, retryable questions.")
    modes.add_argument("--recheck-task", metavar="TASK_ID",
                       help="Evaluate one task. Replace its saved answer only if verification passes.")
    modes.add_argument("--show", action="store_true", help="Inspect the existing local checkpoint without network access.")
    args = parser.parse_args(argv)
    if args.source_url and (
        args.recheck_task is None or len(args.source_url) > 3
        or any(public_source(url) is None or any(character.isspace() for character in url)
               for url in args.source_url)
    ):
        parser.error("--source-url requires --recheck-task and up to three valid HTTP(S) URLs without credentials")
    if args.source_only and not args.source_url:
        parser.error("--source-only requires --source-url")
    if args.source_focus and not args.source_only:
        parser.error("--source-focus requires --source-only")
    if args.show:
        saved = load_checkpoint(checkpoint_path(args.username))
        if saved is None:
            parser.error("no checkpoint found for this account")
        _, results = result_views(saved)
    else:
        from agent.graph import run_agent_details, run_source_only

        size = args.batch_size
        if size is None:
            size = int(os.getenv("EVALUATION_BATCH_SIZE", "3"))
        manifest = None
        if args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        if manifest is not None:
            if not isinstance(manifest, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("task_id"), str)
                or not isinstance(item.get("question"), str) for item in manifest
            ):
                parser.error("manifest must contain an array of question objects")
        def run_question(*, question, task_id, file_path):
            if args.source_only:
                if file_path:
                    raise ValueError("Source-only rechecks require a task without an attachment.")
                return run_source_only(question, task_id, args.source_url, args.source_focus)
            if args.source_url:
                question += (
                    "\n\nResearch sources: Open the following URLs with webpage_reader before doing any search. "
                    "Use the pages as evidence and follow the original question's answer format.\n"
                    + "\n".join(args.source_url)
                )
            return run_agent_details(question=question, task_id=task_id, file_path=file_path)

        if args.retry_failed:
            mode = "retry_failed"
        else:
            mode = "resume"
        _, results = evaluate_agent(run_question, username=args.username, no_attachments=args.no_attachments,
                                    mode=mode,
                                    batch_size=size, manifest=manifest, recheck_task=args.recheck_task)
    _report(results, show_answers=args.show or args.recheck_task is not None)
    if args.recheck_task is not None:
        result = results.loc[results["Task ID"] == args.recheck_task, "Recheck"].iloc[0]
        if not isinstance(result, dict) or result["status"] != "verified":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
