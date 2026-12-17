# ai-cluster-recipes

Reproducible reference recipes for multi-node, multi-NPU AI inference clusters on openEuler, covering example BOMs, network topologies, software version matrices, deployment steps, key parameters and verification results.

Currently includes [`ai_cluster_tui/`](ai_cluster_tui/): a terminal-UI toolset for MindIE-Motor inference clusters (ops console, autoscaling demo, and three dedicated verification tools). See [ai_cluster_tui/README.md](ai_cluster_tui/README.md) for the component table, usage, environment requirements, and caveats.

Deployment guide: [`README.md`](recipes/mindie-motor-cluster/README.md) — single-node 8×Ascend 950PR on openEuler 24.03-LTS-SP3 (Kubernetes + MindIE-Motor + vLLM-Ascend + ai_cluster_tui).
