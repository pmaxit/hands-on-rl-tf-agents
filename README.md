# Hands-On Reinforcement Learning with TF-Agents

A practical, code-first Quarto book from tensors to production-ready agents.

**Live book:** https://pmaxit.github.io/hands-on-rl-tf-agents/

## Chapters

1. TensorFlow & Tensor Basics
2. TF-Agents Introduction
3. Multi-Armed Bandits
4. Thompson Sampling
5. Contextual Bandits
6. Markov Decision Processes
7. Deep Q-Networks (DQN)
8. Policy Gradients
9. Actor-Critic (A2C)
10. Proximal Policy Optimization (PPO)
11. Soft Actor-Critic (SAC)
12. Custom Environments
13. Distributed Training & Production
14. Model-Free RL on Tic-Tac-Toe (Case Study)

## Build locally

```bash
# Python deps (recommended: TF 2.19 + TF-Agents 0.19)
pip install tensorflow tensorflow-probability tf-agents gym matplotlib numpy quarto

export TF_CPP_MIN_LOG_LEVEL=2
export TF_USE_LEGACY_KERAS=1
export QUARTO_PYTHON=$(which python)

quarto render --to html
# Open _book/index.html
```

## Publish

Rendered HTML is published to the `gh-pages` branch (GitHub Pages).
