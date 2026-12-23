"""Configuration and per-query execution shared by training and evaluation."""

import argparse
import asyncio
import copy
import hashlib
import random
from itertools import islice


# (agent, number of agents, final decision) from the benchmark launch scripts.
DEFAULTS = {
    'mmlu': ('AnalyzeAgent', 6, 'FinalRefer'),
    'gsm8k': ('MathSolver', 4, 'FinalRefer'),
    'aqua': ('MathSolver', 4, 'FinalRefer'),
    'multiarith': ('MathSolver', 4, 'FinalRefer'),
    'svamp': ('MathSolver', 5, 'FinalRefer'),
    'humaneval': ('CodeWriting', 5, 'FinalWriteCode'),
    'ds1000': ('CodeJustWriting', 6, 'FinalRefer'),
}
MODES = ('FullConnected', 'Random', 'Chain', 'Debate', 'Layered', 'Star', 'Mesh',
         'DirectAnswer', 'FakeFullConnected', 'FakeRandom', 'FakeChain',
         'FakeStar', 'FakeMesh', 'FakeAGRandom', 'FakeAGFull')


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def add_graph_arguments(parser):
    group = parser.add_argument_group('graph configuration')
    group.add_argument('--mode', choices=MODES)
    group.add_argument('--agent_names', nargs='+')
    group.add_argument('--agent_nums', nargs='+', type=positive_int)
    group.add_argument('--decision_method')
    group.add_argument('--llm_name')
    group.add_argument('--num_rounds', type=positive_int, help='Dialogue rounds (default: 3)')


def topology(mode, n):
    """Materialize masks once, including the random and layered topologies."""
    node_kwargs = None
    if mode.startswith('Fake'):
        normal = None if mode.startswith('FakeAG') else 'Normal'
        node_kwargs = [{'role': 'Fake' if i % 2 == n % 2 else normal} for i in range(n)]
        mode = mode.removeprefix('Fake').removeprefix('AG')
        if mode == 'Full':
            mode = 'FullConnected'

    spatial = [[int(i != j) for j in range(n)] for i in range(n)]
    temporal = [[1] * n for _ in range(n)]
    if mode == 'DirectAnswer':
        temporal = [[0]]
    elif mode == 'Random':
        spatial = [[random.randint(0, 1) if i != j else 0 for j in range(n)] for i in range(n)]
        temporal = [[random.randint(0, 1) for _ in range(n)] for _ in range(n)]
    elif mode == 'Chain':
        spatial = [[int(j == i + 1) for j in range(n)] for i in range(n)]
        temporal = [[int(i == n - 1 and j == 0) for j in range(n)] for i in range(n)]
    elif mode == 'Debate':
        spatial = [[0] * n for _ in range(n)]
    elif mode == 'Layered':
        layers = [0] * ((n + 1) // 2) + [1] * (n // 2)
        random.shuffle(layers)
        spatial = [[int(dst == src + 1) for dst in layers] for src in layers]
    elif mode == 'Star':
        spatial = [[int(i == 0 and j != 0) for j in range(n)] for i in range(n)]
    elif mode == 'Mesh':
        spatial = [[int(j > i) for j in range(n)] for i in range(n)]
    return dict(fixed_spatial_masks=spatial, fixed_temporal_masks=temporal, node_kwargs=node_kwargs)


def graph_config(args):
    agent, count, decision = DEFAULTS[args.domain]
    mode = args.mode or 'FullConnected'
    names = args.agent_names or [agent]
    counts = args.agent_nums or [1 if mode == 'DirectAnswer' else count]
    if len(names) != len(counts):
        raise ValueError('Supply one --agent_nums count per --agent_names entry')
    if mode == 'DirectAnswer' and sum(counts) != 1:
        raise ValueError('DirectAnswer requires exactly one agent')
    if mode.startswith('Fake') and args.domain != 'mmlu':
        raise ValueError('Fake topologies are only available for MMLU')
    agents = [name for name, number in zip(names, counts) for _ in range(number)]
    return dict(domain=args.domain, llm_name=args.llm_name or 'openai/gpt-oss-120b',
                agent_names=agents, decision_method=args.decision_method or decision,
                **topology(mode, len(agents)))


def build_graph(config):
    from STEVO.graph.graph import Graph
    from STEVO.agents.agent_registry import AgentRegistry

    unknown = set(config['agent_names']).difference(AgentRegistry.keys())
    if unknown:
        raise ValueError(f'Unknown agents: {sorted(unknown)}')
    return Graph(**config)


def task_id(record):
    # Identify the prompt, not its position, answer or file name. This also catches
    # duplicates in reordered evaluation files and across different batch sizes.
    return hashlib.sha256(record['task'].strip().encode('utf-8')).hexdigest()


def batches(records, batch_size):
    records = iter(records)
    while batch := list(islice(records, batch_size)):
        yield batch


async def run_batch(graph, batch, num_rounds):
    # Each conversation owns its node outputs. Share weights and the trajectory
    # cache so training accesses count towards eviction. Only train() inserts
    # trajectories, after the whole batch completes.
    shared = {id(value): value for value in (
        graph.rag, graph.evolver, graph.temporal_logits, graph.features, graph.role_adj_matrix,
        graph.spatial_masks, graph.temporal_masks,
    )}
    return await asyncio.gather(*(
        copy.deepcopy(graph, shared.copy()).arun({'task': record['task']}, num_rounds)
        for record in batch
    ))
