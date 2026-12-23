"""Save inference state without serializing agents, LLM clients or optimizers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from STEVO.graph.graph import Graph


def save_checkpoint(path: Path, graph: Graph, graph_kwargs: dict, num_rounds: int,
                    trained_tasks: set[str]) -> None:
    # Roles come from process-global cycles. Resolve them before rebuilding the
    # role adjacency, and keep the profile embeddings aligned with that order.
    config = {
        **graph_kwargs,
        "num_sampling_steps": graph.evolver.flow_match.num_sampling_steps,
        "node_kwargs": [
            {**kwargs, "id": node.id, "role": node.role}
            for kwargs, node in zip(graph.node_kwargs, graph.nodes.values(), strict=True)
        ],
        "profile_features": graph.features,
        "fixed_spatial_masks": graph.spatial_masks.view(graph.num_nodes, graph.num_nodes).tolist(),
        "fixed_temporal_masks": graph.temporal_masks.view(graph.num_nodes, graph.num_nodes).tolist(),
    }
    rag = graph.rag
    state = {
        "version": 1,
        "graph_kwargs": config,
        "num_rounds": int(num_rounds),
        "trained_tasks": sorted(trained_tasks),
        "evolver": graph.evolver.state_dict(),
        "temporal_logits": graph.temporal_logits.detach(),
        "rag": {
            "capacity": int(rag.capacity),
            "global_insert_counter": int(rag.global_insert_counter),
            "buffer": [
                {
                    "prompt_embedding": item.prompt_embedding,
                    "node_features": item.node_features,
                    "token_cost": int(item.token_cost),
                    "uncertainty": float(item.uncertainty),
                    "access_count": int(item.access_count),
                    "insert_order": int(item.insert_order),
                }
                for item in rag.buffer
            ],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: Path, domain: str) -> tuple[Graph, int, set[str]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    config = state["graph_kwargs"]
    if config["domain"] != domain:
        raise ValueError(f"Checkpoint is for {config['domain']}, not {domain}")

    from STEVO.graph.graph import Graph
    from STEVO.graph.rag import STMemoryItem

    # Checkpoints predating configurable integration always used 20 steps.
    config.setdefault("num_sampling_steps", 20)
    config["cache_capacity"] = state["rag"]["capacity"]
    graph = Graph(**config)
    graph.evolver.load_state_dict(state["evolver"])
    graph.evolver.eval()
    with torch.no_grad():
        graph.temporal_logits.copy_(state["temporal_logits"])

    rag = state["rag"]
    graph.rag.global_insert_counter = rag["global_insert_counter"]
    graph.rag.buffer = [STMemoryItem(**item) for item in rag["buffer"]]
    return graph, state["num_rounds"], set(state["trained_tasks"])
