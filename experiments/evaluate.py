"""Evaluate a saved scheduler or an explicitly selected fixed-topology baseline."""

import argparse
import asyncio
import json
from datetime import datetime
from itertools import chain, islice
from pathlib import Path

import torch

from experiments.benchmarks import load_records, score
from experiments.checkpoint import load_checkpoint
from experiments.common import (
    DEFAULTS, add_graph_arguments, batches, build_graph, graph_config, positive_int,
    run_batch, task_id,
)


async def evaluate(graph, records, *, trained_tasks, batch_size, num_rounds, result_file, limit=None):
    """Score unseen prompts only. Never update the scheduler or retrieval memory."""
    graph.evolver.eval()
    unseen = (r for r in records if not trained_tasks or task_id(r) not in trained_tasks)
    pending = batches(islice(unseen, limit), batch_size)
    first = next(pending, None)
    if not first:
        raise ValueError('No unseen evaluation prompts. Supply a held-out split or reduce the training budget.')
    total = solved = 0
    result_file.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), result_file.open('x', encoding='utf-8') as output:
        output.write('[')
        for batch in chain([first], pending):
            results = await run_batch(graph, batch, num_rounds)
            for record, (answers, _, _, _) in zip(batch, results):
                correct, details = score(graph.domain, record, answers)
                solved += int(correct)
                total += 1
                if total > 1:
                    output.write(',')
                output.write('\n')
                json.dump({**details, 'Solved': correct, 'Total solved': solved,
                           'Total executed': total, 'Accuracy': solved / total}, output,
                          ensure_ascii=False)
            print(f'Eval: {solved}/{total} ({solved / total:.4f})')
        output.write('\n]\n')
    return solved / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=DEFAULTS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path, help='Checkpoint produced by experiments.train')
    source.add_argument('--baseline', action='store_true', help='Use a fixed graph without a checkpoint')
    parser.add_argument('--test_json', type=Path, help='Evaluation data override (CSV directory for MMLU)')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--batch_size', type=positive_int, default=4)
    parser.add_argument('--limit_questions', type=positive_int, help='Limit after excluding training prompts')
    parser.add_argument('--result_file', type=Path, help='New JSON file for evaluation results')
    add_graph_arguments(parser)
    args = parser.parse_args()
    if args.split == 'val' and args.domain != 'mmlu':
        parser.error('--split val is only supported for MMLU')
    if args.checkpoint:
        if any((args.mode, args.agent_names, args.agent_nums, args.decision_method, args.llm_name, args.num_rounds)):
            parser.error('Graph options are only for --baseline; a checkpoint supplies its own configuration')
        graph, num_rounds, trained_tasks = load_checkpoint(args.checkpoint, args.domain)
    else:
        graph = build_graph(graph_config(args))
        num_rounds = args.num_rounds or 3
        trained_tasks = set()
    records = load_records(args.domain, args.split, args.test_json)
    filename = f'{args.split}-{datetime.now():%Y%m%d-%H%M%S-%f}.json'
    result_file = args.result_file or Path('result') / args.domain / filename
    accuracy = asyncio.run(evaluate(graph, records, trained_tasks=trained_tasks, batch_size=args.batch_size,
                                    num_rounds=num_rounds, result_file=result_file, limit=args.limit_questions))
    print(f'{args.split} accuracy: {accuracy:.4f}; results: {result_file}')


if __name__ == '__main__':
    main()
