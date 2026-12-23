"""Exercise real graph optimization and inference without contacting model servers."""

import asyncio
import json
import sys

import numpy as np
import pytest
import torch

from experiments.benchmarks import load_records
from experiments.checkpoint import load_checkpoint
from experiments.common import task_id
from experiments.evaluate import evaluate
from experiments.train import main as train_main
from STEVO.prompt import gsm8k_prompt_set


@pytest.mark.parametrize('depth,capacity', [(2, 1), (6, 0), (12, 1)])
def test_held_out_evaluation_after_reload(tmp_path, monkeypatch, depth, capacity):
    # Keep the two external inference dependencies deterministic. The graph,
    # policy gradient, memory, checkpoint, dataset and scorer are the real ones.
    async def answer(model, msg, *, temperature):
        return ('The answer is 4', [{'top_logprobs': [{'logprob': -0.5}]}],
                {'prompt_tokens': 10, 'completion_tokens': 4})

    def embed(text):
        return np.random.default_rng(len(text)).normal(size=8).astype(np.float32)

    monkeypatch.setattr('STEVO.graph.graph.get_sentence_embedding', embed)
    monkeypatch.setattr('STEVO.llm.gpt_chat.achat', answer)
    monkeypatch.setattr(gsm8k_prompt_set, 'roles', iter(['Math Solver', 'Inspector']))
    checkpoint = tmp_path / 'policy.pt'
    source = tmp_path / 'train.jsonl'
    rows = [json.dumps({'question': f'What is {i} + 1?', 'answer': f'work\n#### {i+1}'})
            for i in (3, 1, 2)]
    # Iteration budget ends before the last record. The second training answer
    # is wrong: it must still be excluded even though it is not in retrieval.
    source.write_text('\n'.join(rows))
    monkeypatch.setattr(sys, 'argv', ['train', 'gsm8k', '--train_json', str(source),
                                    '--checkpoint', str(checkpoint), '--num_iterations', '2',
                                    '--batch_size', '1', '--num_rounds', str(depth), '--agent_nums', '2',
                                    '--num_sampling_steps', '2', '--cache_capacity', str(capacity),
                                    '--optimized_spatial', '--optimized_temporal', '--lr', '0.001'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        train_main()
        source.unlink()
        graph, rounds, seen = load_checkpoint(checkpoint, 'gsm8k')
        assert len(seen) == 2 and len(graph.rag) == capacity
        assert rounds == depth
        assert graph.evolver.flow_match.num_sampling_steps == 2
        assert torch.count_nonzero(graph.temporal_logits).item() > 0
        if capacity:
            assert len(graph.rag.buffer[0].node_features) == depth
            # The second training query retrieved the first query's trajectory.
            assert graph.rag.buffer[0].access_count == 1
        weights = {name: p.detach().clone() for name, p in graph.evolver.named_parameters()}
        logits = graph.temporal_logits.detach().clone()
        prompts = [rows[1], rows[2], rows[0], rows[1]]
        prompts.extend(json.dumps({'question': q, 'answer': f'work\n#### {a}'})
                       for q, a in [('2 + 2?', 4), ('5 + 1?', 6), ('1 + 3?', 4), ('9 + 1?', 10)])
        test_file = tmp_path / 'test.jsonl'
        test_file.write_text('\n'.join(prompts))
        result = tmp_path / 'evaluation.json'
        accuracy = asyncio.run(evaluate(graph, load_records('gsm8k', 'test', test_file),
                                        trained_tasks=seen, batch_size=2, num_rounds=rounds,
                                        result_file=result))

    output = json.loads(result.read_text())
    assert [r['Question'] for r in output] == ['What is 2 + 1?', '2 + 2?', '5 + 1?', '1 + 3?', '9 + 1?']
    assert output[-1]['Total executed'] == 5
    assert accuracy == output[-1]['Accuracy'] == 2 / 5
    assert not graph.evolver.training
    assert all(p.grad is None and torch.equal(p, weights[name]) for name, p in graph.evolver.named_parameters())
    assert graph.temporal_logits.grad is None and torch.equal(graph.temporal_logits, logits)
    assert graph.rag.global_insert_counter == capacity
    if capacity:
        assert graph.rag.buffer[0].access_count == 1


def test_no_test_score_when_all_prompts_were_used(tmp_path):
    from STEVO.graph.graph import Graph

    graph = Graph(domain='gsm8k', llm_name='offline', agent_names=['MathSolver'],
                  decision_method='FinalRefer', node_kwargs=[{'role': 'Inspector'}],
                  profile_features=torch.ones(1, 8))
    prompt = {'task': '2 + 2?'}
    with pytest.raises(ValueError, match='No unseen'):
        asyncio.run(evaluate(graph, [prompt], trained_tasks={task_id(prompt)}, batch_size=4,
                             num_rounds=1, result_file=tmp_path / 'empty.json'))
    assert not (tmp_path / 'empty.json').exists()
