<p align="center">
  <h1 style="display: inline;">
    AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents
  </h1>
</p>

<!-- <h3 align="center">NeurIPS 2025 Datasets and Benchmarks </h3> -->

<p align="center">
  <a href="https://liuxuannan.github.io/AgentHallu.github.io/">🌐 Homepage</a> •
  <!-- <a href="https://mmvu-benchmark.github.io/#leaderboard">🥇 Leaderboard</a> • -->
  <a href="https://arxiv.org/abs/2601.06818">📖 Paper</a> 
</p>

## 📰 News
- **2026-03**: We are excited to release the AgentHallu dataset, and evaluation code!
- **2026-01**: We are excited to release the AgentHallu paper!

## 👋 Overview
![Local Image](./assets/illustrate.png)

### Why AgentHallu Benchmark?
As LLM-based agents operate over sequential multi-step reasoning, hallucinations arising at intermediate steps risk propagating along the trajectory, thus degrading overall reliability.
Unlike hallucination detection in single-turn responses, diagnosing hallucinations in multi-step workflows requires identifying which step causes the initial divergence. 

To fill this gap, we propose a new research task, **automated hallucination attribution** of LLM-based agents, aiming to identify the step responsible for the hallucination and explain why. To support this task, we introduce AgentHallu, a comprehensive benchmark with:
   - **693 high-quality trajectories** spanning **7 agent frameworks** and **5 domains** (World Knowledge, Science, Math, General Assistant, and Tool-Use).
   - a hallucination taxonomy organized into **5 categories** (Planning, Retrieval, Reasoning, Human-Interaction, and Tool-Use) and **14 sub-categories**.
   - **multi-level annotations** curated by humans, covering **binary labels**, **hallucination-responsible steps**, and **causal explanations**.


## 🚀 Quick Start

### 1) Environment Setup (AgentHallu)

```bash
conda create -n agenthallu python=3.11 
conda activate agenthallu

pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Configure API Keys (Optional)

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=your_openai_base_url

DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=your_deepseek_base_url
```

### 3) Run Inference

Example: `qwen3-32b` + `all_at_once` + `SmolAgents`:

```bash
python inference.py \
  --model qwen3-32b \
  --method all_at_once \
  --agent_type SmolAgents \
  --directory_path ./AgentHallu
```

The outputs are saved by default to: `./outputs/<model>/<method>/<agent_type>/`

### 4) Evaluate Metrics

```bash
python evaluate_metric.py --eval_file ./outputs --model qwen3-32b --method all_at_once
```

To additionally evaluate explanation quality (GEVAL):

```bash
python evaluate_geval.py --eval_file ./outputs --save_dir ./outputs_geval --model qwen3-32b --method all_at_once --judge_model gpt-5-2025-08-07

python evaluate_geval_metric.py --geval_eval_file ./outputs_geval --model qwen3-32b --method all_at_once
```

---

## 🗂️ Data Description

### Data Organization

The `AgentHallu/` directory contains 7 agent framework subsets:

- BFCL
- Camel
- Magentic_One
- Octotools
- OpenDeepSearch
- OpenManus
- SmolAgents

Each subdirectory contains multiple trajectory samples (e.g., `000.json`, `001.json`, ...).

### Per-sample Fields

Each JSON sample includes the following core fields:

- `model_id`: Identifier of the backbone model that generated the trajectory (e.g., `Qwen_Qwen3-32B`)
- `agent_type`: Type or framework of the agent (e.g., Function-calling Agent, SmolAgents, BFCL, etc.)
- `question`: User task(s)
- `true_answer`: Reference tool-call sequence / ground-truth actions
- `question_source`: Source tag of the question (e.g., dataset variant or benchmark name)
- `question_domain`: Task domain (e.g., Tool Use / Science / Math / General Assistant / World Knowledge)
- `explanation`: Optional additional description or metadata for the sample (if available)
- `history`: Actual agent trajectory, organized step by step
- `agent_answer`: Agent's natural language responses
- `is_hallucination`: Whether hallucination occurs (`"true"` / `"false"`)
- `hallucination_step`: The first step where hallucination occurs (if any)
- `hallucination_category`: Coarse-grained hallucination category (e.g., Planning / Retrieval / Reasoning / Human-Interaction / Tool-Use)
- `hallucination_subcategory`: Fine-grained hallucination subtype
- `hallucination_reason`: Human-written explanation of why the hallucination occurs

For each step in `history`, we typically include:

- `step`: Step index
- `role`: Role (usually `assistant`)
- `content`: Text output at this step
- `tool_calls`: Tool calls at this step (tool name + arguments)
- `tool_responses`: Corresponding tool outputs

This annotation scheme supports three evaluation tasks:

1. Hallucination judgment (binary classification)
2. Hallucination attribution (identifying the responsible step)
3. Explanation quality evaluation (GEVAL)


## License
This dataset is under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

## Acknowledgements
We thank the authors of the [Agent Failure Attribution benchmark Who&When](https://github.com/ag2ai/Agents_Failure_Attribution) for inspiring the design of our hallucination attribution fields and evaluation protocols.

## ✍️ Citation
If you use our work and are inspired by our work, please consider cite us:
```
@article{liu2026agenthallu,
  title={AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents},
  author={Liu, Xuannan and Yang, Xiao and Li, Zekun and Li, Peipei and He, Ran},
  journal={arXiv preprint arXiv:2601.06818},
  year={2026}
}
```