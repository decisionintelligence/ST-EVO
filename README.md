<div align="center">

# ST-EVO: Towards Generative Spatio-Temporal Evolution of Multi-Agent Communication Topologies

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3.0](https://img.shields.io/badge/PyTorch-2.3.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026-orange.svg)](https://arxiv.org/pdf/2602.14681)

[**Paper**](https://arxiv.org/pdf/2602.14681) | [**Documentation**](#quick-start) | [**Citation**](#citation)

</div>

---

## 📖 Overview

**ST-EVO** is a novel framework for learning generative spatio-temporal evolution of communication topologies in multi-agent systems. Unlike traditional approaches that rely on fixed or rule-based topologies, ST-EVO dynamically adapts communication structures based on spatial configurations and task requirements.

<div align="center">
  <img src="docs/overview.png" alt="ST-EVO Framework Overview" width="800"/>
  <p><em>Figure 1: ST-EVO Framework - Generative approach for evolving multi-agent communication topologies</em></p>
</div>

### Key Features

- 🔄 **Dynamic Topology Evolution**: Learns to generate communication graphs that evolve over both space and time
- 🎯 **Adaptive Communication**: Integrates spatial relationships with temporal dynamics for optimal coordination
- 🚀 **End-to-End Learning**: Learns optimal structures directly from task objectives without manual design
- 📊 **Multiple Topology Support**: FullConnected, Ring, Star, and custom spatial topologies
- 🧪 **Comprehensive Evaluation**: Benchmarked on MMLU, GSM8K, HumanEval, and more

---

## 🔬 Technical Approach

ST-EVO addresses the challenge of static communication topologies in multi-agent systems through:

1. **Spatio-Temporal Reasoning**: Captures agent positions and relationships to create adaptive communication patterns
2. **Generative Topology Evolution**: Uses generative models to predict and evolve graph structures dynamically
3. **Strategic Multi-Agent Coordination**: Enables agents to reason strategically about when and how to communicate

<div align="center">
  <img src="docs/exp.png" alt="Experimental Results" width="800"/>
  <p><em>Figure 2: Performance comparison across different topologies and benchmarks</em></p>
</div>

### Architecture Components

- **Graph Module** (`STEVO/graph/`): Implements dynamic graph structures and RAG-based knowledge retrieval
- **Evolver** (`STEVO/evolver/`): Handles topology evolution and optimization
- **LLM Backend** (`STEVO/llm/`): Integrates with large language models for agent reasoning
- **Datasets** (`datasets/`): Supports MMLU, GSM8K, HumanEval, DS1000, AQUA, SVAMP, and MultiArith

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.1+ (for GPU support)
- 16GB+ RAM recommended

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/decisionintelligence/ST-EVO.git
cd ST-EVO
```

2. **Create conda environment**

```bash
conda create -n stevo python=3.10
conda activate stevo
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Configuration

1. **Set up API keys**

Copy `template.env` to `.env` and configure your API credentials:

```bash
cp template.env .env
```

Edit `.env` with your settings:

```bash
BASE_URL=your_openai_compatible_base_url_here
API_KEY=your_api_key_here
```

2. **Prepare datasets**

The repository includes the non-MMLU data under `datasets/`. For MMLU, place
the benchmark CSVs in `datasets/MMLU/data/{dev,val,test}/` or run
`python datasets/MMLU/download.py` before starting an experiment.

---

## 🧪 Running Experiments

Run the following commands from the repository root. Training and evaluation
are **separate processes**. Neither command starts the other.

### Train

```bash
python -m experiments.train gsm8k --checkpoint checkpoints/gsm8k.pt \
    --llm_name openai/gpt-oss-120b --mode FullConnected --agent_nums 4 \
    --num_iterations 10 --batch_size 4 --num_rounds 3 --optimized_spatial
```

Training takes at most `--num_iterations` batches in one pass, including a
partial final batch. It saves the scheduler weights, temporal logits, graph
configuration, agent roles, retrieval memory and hashes of **all** training
prompts, including incorrectly answered ones. No test metrics are produced.
The checkpoint is for inference, not optimizer resumption.

The default is spatial optimization. Use `--optimized_temporal` for temporal
edges or both flags for joint optimization. `--num_rounds` defaults to 3 and
accepts any positive count (at least 2 for temporal optimization), including
6 and 12 for the round-count experiments. The decoding temperature is 0.1.

Training uses `--num_sampling_steps 100` flow integration steps per round and
`--cache_capacity 100` successful trajectories by default. Set the capacity to
0 to train without retrieval. Evaluation restores both settings from the
checkpoint. Older checkpoints retain their original 20 integration steps.

### Evaluate

```bash
python -m experiments.evaluate gsm8k --checkpoint checkpoints/gsm8k.pt \
    --batch_size 8 --result_file result/gsm8k/test.json
```

Evaluation restores the checkpoint's model, topology and round count. It runs
without gradients, optimizer steps or memory updates. It writes only evaluation
records and cumulative accuracy to a new JSON file (by default under
`result/<domain>/`). Choose a different output file for each run.
Use `--limit_questions N` to cap evaluation after excluding training prompts.
For MMLU, use `--split val` for validation; the default is `--split test`.

For a fixed-topology comparison without learned weights, explicitly select
`--baseline` instead of `--checkpoint`. This scores the entire supplied split.
For a fair comparison on a single-file benchmark, pass the same held-out file
to both evaluations with `--test_json`.

```bash
python -m experiments.evaluate mmlu --baseline --mode Chain --limit_questions 153
```

### Data separation

- MMLU uses `dev` for training. AQuA and MultiArith use their separate train
  and test files.
- GSM8K, SVAMP, HumanEval and DS-1000 each ship as one file. By default, the
  training budget selects a prefix of that file. Evaluation skips every prompt
  seen during training, even if the file is reordered or the batch size changes.
  These are **held-out subset** results, not full official test scores.
- For a full official evaluation, provide an independent training file with
  `--train_json` and the test file with `--test_json` on the respective commands.
  Use the benchmark's native format. Matching prompts are excluded on all
  benchmarks; an empty evaluation split is an error.
- The agents and code benchmarks can execute generated Python. Run experiments
  in an isolated environment without sensitive data or credentials beyond those
  required for inference.

To run all seven benchmarks in parallel on seven GPUs, use
`bash scripts/run_all.sh train` or `bash scripts/run_all.sh evaluate`.
The two commands share `checkpoints/<domain>.pt` and write separate logs.

---

## 📊 Datasets Supported

| Dataset | Task Type | Domain argument |
|---------|-----------|-----------------|
| **MMLU** | Multi-task Q&A | `mmlu` |
| **GSM8K** | Math Reasoning | `gsm8k` |
| **HumanEval** | Code Generation | `humaneval` |
| **DS1000** | Data Science | `ds1000` |
| **AQUA** | Algebraic QA | `aqua` |
| **SVAMP** | Math Word Problems | `svamp` |
| **MultiArith** | Arithmetic | `multiarith` |

---

## 📁 Project Structure

```
STEVO/
├── STEVO/                  # Core framework
│   ├── llm/               # LLM integration
│   ├── graph/             # Graph and topology management
│   ├── evolver/           # Topology evolution logic
│   └── tools/             # Utility tools
├── experiments/           # Experimental scripts
│   ├── train.py           # Optimize and save a scheduler
│   ├── evaluate.py        # Score held-out examples
│   ├── checkpoint.py      # Save and restore inference state
│   ├── common.py          # Graph configuration and batch execution
│   └── benchmarks.py      # Data loading and scoring
├── datasets/              # Dataset loaders
├── docs/                  # Documentation and figures
├── requirements.txt       # Python dependencies
└── template.env          # Environment configuration template
```

---

## 📈 Results

ST-EVO demonstrates superior performance across multiple benchmarks:

- **MMLU**: Improved accuracy through adaptive topology evolution
- **GSM8K**: Enhanced mathematical reasoning via strategic agent communication
- **HumanEval**: Better code generation through dynamic collaboration patterns

For detailed results, please refer to our [paper](https://arxiv.org/pdf/2602.14681).

---

## 🔧 Advanced Usage

### Custom Topologies and Datasets

Add graph masks to `topology` in `experiments/common.py`. To support a new
benchmark, register its agent defaults in `DEFAULTS` and implement its record
loading and scoring in `experiments/benchmarks.py`. Only the `task` field is
passed to agents; keep reference answers and tests in separate fields.

---

## 📝 Citation

If you find ST-EVO useful in your research, please cite our paper:

```bibtex
@inproceedings{wu2026stevo,
  title={ST-EVO: Towards Generative Spatio-Temporal Evolution of Multi-Agent Communication Topologies},
  author={Wu, Xingjian and Liu, Xvyuan and Lu, Junkai and Wang, Siyuan and Qiu, Xiangfei and Shu, Yang and Hu, Jilin and Guo, Chenjuan and Yang, Bin},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2026},
  url={https://arxiv.org/pdf/2602.14681}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

We welcome contributions! Please feel free to submit issues and pull requests.

---

## 📧 Contact

For questions or collaboration opportunities, please contact:

- [Xingjian Wu](https://ccloud0525.github.io/) ([xjwu@stu.ecnu.edu.cn](mailto:xjwu@stu.ecnu.edu.cn))

---

## 🙏 Acknowledgments

This work was accepted at **EMNLP 2026 Main Conference**. We thank the reviewers for their valuable feedback and the community for their support.

---