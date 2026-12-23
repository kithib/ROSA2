# Words & Weights: Streamlining Multi-Turn Interactions via Co-Adaptation

This repository contains the implementation and experimental code for the paper: **Words & Weights: Streamlining Multi-Turn Interactions via Co-Adaptation**.


## Introduction to ROSA

Test-time policy adaptation for multi-turn interactions (T
PAM) is essential for aligning Large Language Models (LLMs) with dynamic user needs during inference time. However, existing paradigms commonly treat test-time adaptation as a single-axis problem, either purely refining instructions (Prompt Engineering) or only adjusting weights (Test-Time Training), ignoring that interaction failures stem from a coupled mix of ambiguity and incapacity. We argue that these two optimization paths are not merely additive but synergistic: semantic clarity acts as a pre-conditioner for effective parameter updates. To this end, we propose ROSA2, a framework that reformulates interaction as a joint optimization problem over the heterogeneous space of Words and Weights. By mathematically decomposing the error signal, ROSA2 utilizes textual gradients to rectify intent ambiguity and parameter updates to bridge capability gaps. Theoretically, we prove that this co-adaptation strictly reduces the required parameter shift for convergence. Empirically, ROSA2 outperforms state-of-the-art baselines by 30% on MATH while reducing interaction turns by 40%, demonstrating that refining the context unlocks the true potential of parameter updates.

## File Structure

- **data**: Contains the testing data for ROSA2.
- **rosa2.py**: The test script of ROSA2.
- **run_direct.sh**: Startup Script.

## Getting Started

### Prerequisites

- Python 3.10.15
- torch==2.5.1
- transformers==4.49.0.dev0
- datasets==3.2.0

### Installation



```bash
 
conda create --name rosa2 python=3.10 pytorch torchvision pytorch-cuda -c nvidia -c pytorch -y
conda activate rosa2
pip install -r requirements.txt
```
### Then, run the test script:
```bash
 bash run_direct.sh
```

## License

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) applies to original contributions in this repository that Chenxing Wei owns or is authorized to license. Third-party code and datasets, including those under `dataset/`, retain their original terms and notices.
