import numpy as np
import pytest
import torch

from experiments.checkpoint import load_checkpoint, save_checkpoint
from STEVO.graph.graph import Graph, min_max_norm
from STEVO.prompt import mmlu_prompt_set


def test_inference_checkpoint_round_trip(tmp_path, monkeypatch):
    # A second implicit assignment would pick a different role. Do not advance
    # the real prompt set's cycle or fetch an embedding model.
    monkeypatch.setattr(mmlu_prompt_set, "roles", iter(["Lawyer", "Doctor"]))
    profiles = iter([np.arange(8, dtype=np.float32), np.ones(8, dtype=np.float32)])
    monkeypatch.setattr("STEVO.graph.graph.get_sentence_embedding", lambda _: next(profiles))
    config = {
        "domain": "mmlu",
        "llm_name": "offline-test",
        "agent_names": ["AnalyzeAgent", "AnalyzeAgent"],
        "decision_method": "FinalRefer",
        "node_kwargs": [{"id": "expert"}, {"role": "Critic"}],
        "optimized_spatial": True,
        "optimized_temporal": True,
        "fixed_spatial_masks": [[0, 1], [1, 0]],
        "fixed_temporal_masks": [[1, 0], [1, 1]],
    }
    graph = Graph(**config)
    with torch.no_grad():
        next(graph.evolver.parameters()).fill_(0.25)
        graph.temporal_logits.copy_(torch.tensor([-1., 0., 1., 2.]))
        graph.spatial_masks[2] = 0
        graph.temporal_masks[3] = 0

    # Exercise eviction so the insertion counter cannot be inferred from size.
    graph.rag.capacity = 1
    key = torch.ones(8)
    trajectory = [torch.zeros(2, 16), torch.ones(2, 16)]
    graph.rag.add_memory(-key, trajectory, 500, 1.0)
    graph.rag.add_memory(key, trajectory, np.int64(42), np.float64(0.125))
    graph.rag.query(key)
    path = tmp_path / "checkpoints" / "graph.pt"
    trained_tasks = {"a" * 64, "b" * 64}
    save_checkpoint(path, graph, config, 2, trained_tasks)
    with pytest.raises(ValueError, match="mmlu.*gsm8k"):
        load_checkpoint(path, "gsm8k")
    restored, rounds, tasks = load_checkpoint(path, "mmlu")

    assert (rounds, tasks) == (2, trained_tasks)
    assert restored.llm_name == graph.llm_name
    assert restored.agent_names == graph.agent_names
    assert restored.decision_node.agent_name == "FinalRefer"
    assert restored.optimized_spatial and restored.optimized_temporal
    assert list(restored.nodes) == list(graph.nodes)
    assert [node.role for node in restored.nodes.values()] == ["Lawyer", "Critic"]
    torch.testing.assert_close(restored.role_adj_matrix, graph.role_adj_matrix)
    torch.testing.assert_close(restored.features, graph.features)
    torch.testing.assert_close(restored.spatial_masks, graph.spatial_masks)
    torch.testing.assert_close(restored.temporal_masks, graph.temporal_masks)
    torch.testing.assert_close(restored.temporal_logits, graph.temporal_logits)
    torch.testing.assert_close(restored.evolver.state_dict(), graph.evolver.state_dict())
    assert not restored.evolver.training
    assert restored.rag.capacity == 1
    assert restored.rag.global_insert_counter == 2
    [(item, score)] = restored.rag.query(key)
    assert score == 8.0
    assert (item.token_cost, item.uncertainty, item.insert_order, item.access_count) == (42, 0.125, 2, 2)
    torch.testing.assert_close(item.node_features, trajectory)


def test_legacy_checkpoint_keeps_original_sampler_and_cache(tmp_path):
    graph = Graph(domain="gsm8k", llm_name="offline", agent_names=["MathSolver"],
                  decision_method="FinalRefer", node_kwargs=[{"role": "Inspector"}],
                  profile_features=torch.ones(1, 8), num_sampling_steps=20, cache_capacity=20)
    path = tmp_path / "old.pt"
    config = dict(domain=graph.domain, llm_name=graph.llm_name,
                  agent_names=graph.agent_names, decision_method="FinalRefer")
    save_checkpoint(path, graph, config, 3, set())
    state = torch.load(path, weights_only=True)
    del state["graph_kwargs"]["num_sampling_steps"]
    torch.save(state, path)
    restored, _, _ = load_checkpoint(path, "gsm8k")
    assert restored.rag.capacity == 20
    graph.evolver.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(4)
        expected = graph.evolver(graph.features, graph.role_adj_matrix, graph.features)[1]
        torch.manual_seed(4)
        actual = restored.evolver(restored.features, restored.role_adj_matrix, restored.features)[1]
    torch.testing.assert_close(actual, expected)


def test_equal_edge_scores_have_neutral_probabilities_and_finite_gradients():
    scores = torch.ones(4, requires_grad=True)
    probabilities = min_max_norm(scores).sigmoid()
    torch.testing.assert_close(probabilities, torch.full_like(scores, 0.5))
    probabilities[1].log().backward()
    assert torch.isfinite(scores.grad).all()
