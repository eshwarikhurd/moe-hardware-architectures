# Architectural Support for Mixture-of-Experts Models: GPUs, TPU Pods, and Dataflow Accelerators

## Abstract

Mixture-of-Experts (MoE) models grow their capacity by activating only a few experts for each token. This sparsity
moves the bottleneck from compute to the memory system and the interconnect. The expert weights are far larger than
on-chip memory, which experts a token needs is only known at run time, and spreading experts across devices requires
all-to-all communication at every MoE layer.

This project studies how three classes of hardware meet these demands: GPU clusters, TPU pods, and reconfigurable
dataflow accelerators with tiered memory. Drawing on recent architecture and systems papers (ISCA, MICRO and SIGCOMM), it compares how each architecture
handles expert memory capacity, expert offloading and prefetching, and the communication pattern of expert
parallelism, and where each one falls short.

To ground the comparison, the project records real expert-routing traces from an open MoE model and uses them to drive
two simulators. The first maps experts onto modeled interconnect topologies and measures load imbalance and all-to-all
traffic under random and topology-aware placement. The second models a two-tier memory and measures the expert cache
hit rate under LRU replacement and under prediction from the previous layer's routing. Based on these results, it
proposes hardware-assisted expert prediction and topology-aware expert placement as directions for future AI
architectures.

## Papers

**Scale-out and interconnect:** how MoE stresses GPU clusters, TPU pods and the network

1. Zhao et al., "Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures," ISCA 2025. [DBLP](https://dblp.org/search?q=Insights+into+DeepSeek-V3+Scaling+Challenges+Reflections+on+Hardware+for+AI+Architectures)
2. Jouppi et al., "TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings," ISCA 2023. [DBLP](https://dblp.org/search?q=TPU+v4+Optically+Reconfigurable+Supercomputer+Machine+Learning+Hardware+Support+Embeddings)
3. Liao et al., "MixNet: A Runtime Reconfigurable Optical-Electrical Fabric for Distributed Mixture-of-Experts Training," SIGCOMM 2025. [DBLP](https://dblp.org/search?q=MixNet+Runtime+Reconfigurable+Optical-Electrical+Fabric+Distributed+Mixture-of-Experts+Training)

**Memory and new hardware:** how chips store, move and predict experts

4. Prabhakar et al., "SambaNova SN40L: Scaling the AI Memory Wall with Dataflow and Composition of Experts," MICRO 2024. [DBLP](https://dblp.org/search?q=SambaNova+SN40L+Scaling+the+AI+Memory+Wall+Dataflow+Composition+of+Experts)
5. Hwang et al., "Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference," ISCA 2024. [DBLP](https://dblp.org/search?q=Pre-gated+MoE+Algorithm-System+Co-Design+Fast+Scalable+Mixture-of-Expert+Inference)
6. Yun et al., "Duplex: A Device for Large Language Models with Mixture of Experts, Grouped Query Attention, and Continuous Batching," venue to be confirmed. [DBLP](https://dblp.org/search?q=Duplex+Device+Large+Language+Models+Mixture+of+Experts+Grouped+Query+Attention+Continuous+Batching)

Full references are exported from DBLP.

## Simulator

```
configs/            base.yaml (cited hardware numbers) and grid.yaml (the sweep)
src/moe_sim/        trace collection, characterization, placement, fast-tier cache, predictor, cost model
notebooks/          trace collection on Colab and the notebook that rebuilds every figure
tests/              unit tests on a small synthetic trace (no model or GPU needed)
```

Setup and tests:

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Routing traces are recorded from OLMoE-1B-7B on Colab and saved to `data/traces/`, which is not
committed. Simulation outputs go to `results/`, which is not committed either.

1. Record traces: open `notebooks/collect_traces.ipynb` in Colab, run all, and put the two
   downloaded files in `data/traces/`.
2. Characterize them (tables and figures for the report's problem-characterization section):
   `python -m moe_sim.traces.analyze --out results/characterization`
3. Run the simulation grid in `configs/grid.yaml` (about 20 s on a laptop):
   `python -m moe_sim.sweep --out results/sweep`. Each run's full config is saved next to
   `results.csv`, so any row can be reproduced on its own.
4. Rebuild every report figure and the headline numbers: run all of `notebooks/figures.ipynb`
   (it runs steps 2 and 3 itself). Figures land in `results/characterization/` and
   `results/figures/` as PNG and PDF.

## Author

Eshwari Khurd

## License

[MIT](LICENSE)
