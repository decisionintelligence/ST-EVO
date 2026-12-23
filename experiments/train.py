"""Train a scheduler on one benchmark and save it without running evaluation."""

import argparse
import asyncio
import math
from itertools import islice
from pathlib import Path

import torch

from experiments.benchmarks import load_records, score
from experiments.checkpoint import save_checkpoint
from experiments.common import (
    DEFAULTS, add_graph_arguments, batches, build_graph, graph_config, positive_int,
    run_batch, task_id,
)


async def train(graph, records, *, num_iterations, batch_size, num_rounds, lr):
    """Optimize at most one pass over the training data, bounded by the step budget."""
    graph.evolver.train()
    parameters = list(graph.evolver.parameters())
    if graph.optimized_temporal:
        parameters.append(graph.temporal_logits)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    trained_tasks = set()
    steps = islice(batches(records, batch_size), num_iterations)
    for step, batch in enumerate(steps, 1):
        optimizer.zero_grad()
        results = await run_batch(graph, batch, num_rounds)
        losses = []
        solved = 0
        for record, (answers, log_prob, regular_loss, trajectory) in zip(batch, results):
            trained_tasks.add(task_id(record))
            correct, _ = score(graph.domain, record, answers)
            if correct:
                solved += 1
                graph.rag.add_memory(trajectory[0], trajectory[1:-2], trajectory[-2], trajectory[-1])
            reward = float(correct) * math.exp(-trajectory[-1])
            losses.append(-log_prob * reward + 0.1 * regular_loss)

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        print(f'Train step {step}: solved {solved}/{len(batch)}, loss {loss.item():.4f}')

    if not trained_tasks:
        raise ValueError('Training split is empty; no checkpoint was saved')
    return trained_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=DEFAULTS)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Output checkpoint')
    parser.add_argument('--train_json', type=Path, help='Training data override (CSV directory for MMLU)')
    parser.add_argument('--batch_size', type=positive_int, default=4)
    parser.add_argument('--num_iterations', type=positive_int, default=10, help='Maximum training batches')
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--num_sampling_steps', type=positive_int, default=100,
                        help='Flow integration steps per round (default: 100)')
    parser.add_argument('--cache_capacity', type=int, default=100,
                        help='Maximum successful trajectories to keep (default: 100; 0 disables retrieval)')
    parser.add_argument('--optimized_spatial', action='store_true', help='Optimize spatial edges (default)')
    parser.add_argument('--optimized_temporal', action='store_true', help='Optimize temporal edges')
    add_graph_arguments(parser)
    args = parser.parse_args()
    num_rounds = args.num_rounds or 3
    if args.cache_capacity < 0:
        parser.error('--cache_capacity must be nonnegative')
    if args.optimized_temporal and num_rounds < 2:
        parser.error('Temporal edges require at least two rounds')
    if args.train_json and args.train_json.resolve() == args.checkpoint.resolve():
        parser.error('The checkpoint must not overwrite the training data')
    config = graph_config(args)
    config.update(optimized_spatial=args.optimized_spatial or not args.optimized_temporal,
                  optimized_temporal=args.optimized_temporal,
                  num_sampling_steps=args.num_sampling_steps, cache_capacity=args.cache_capacity)
    if not (config['optimized_spatial'] and any(map(any, config['fixed_spatial_masks'])) or
            config['optimized_temporal'] and any(map(any, config['fixed_temporal_masks']))):
        parser.error('No trainable edges in this topology. Use experiments.evaluate --baseline instead.')
    records = load_records(args.domain, 'train', args.train_json)
    graph = build_graph(config)
    trained_tasks = asyncio.run(train(graph, records, num_iterations=args.num_iterations,
                                      batch_size=args.batch_size, num_rounds=num_rounds, lr=args.lr))
    save_checkpoint(args.checkpoint, graph, config, num_rounds, trained_tasks)
    print(f'Saved {args.checkpoint} ({len(trained_tasks)} distinct training prompts)')


if __name__ == '__main__':
    main()
