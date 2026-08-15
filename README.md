# Nvolution - Evolutionary Neural Network Creature Simulation

A Python simulation where creatures with neural network brains evolve to find food, communicate via scent, and survive across generations.

## Features

- 🧠 Neural network brains (1 hidden layer, configurable neurons)
- 👁️ Ray-cast vision system (36 segments)
- 👃 Scent-based communication between creatures
- 🧬 Genetic mutation and evolution across generations
- 🏗️ Wall obstacles (in `walls.py`)
- 📊 Graph visualization of evolution progress (in `graph.py`)
- 🔧 Multiple backends: NumPy, PyTorch, or hybrid CPU/GPU
- 🏁 Headless mode for server/cloud training (in `headless.py`)
- 📈 Benchmark tool for comparing configurations (in `benchmark.py`)

## Quick Start

```bash
pip install -r requirements.txt
python numpy_only.py    # CPU-only version
python pytorch_only.py  # GPU/CPU PyTorch version
python hybrid.py        # Hybrid NumPy+PyTorch
python walls.py         # With wall obstacles
python graph.py         # With evolution graphs
python headless.py      # Headless server mode
python benchmark.py     # Compare NN configurations
```

## Controls

- **Right-click**: Spawn food
- **Q**: Quit simulation

## Configuration

Edit `config.py` for centralized parameter tuning, or the config section at the top of each `.py` file:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `CREATURE_COUNT` | Creatures per generation | 30 |
| `FOOD_COUNT` | Food items | 300 |
| `LAYER_NEURONS` | Hidden layer neurons | 64 |
| `VISION_SEGMENTS` | Vision rays | 36 |
| `VISION_RANGE` | Vision distance | 200 |
| `GENERATION_STEPS` | Steps per generation | 1000 |
| `REPRODUCE_ENERGY` | Energy needed to reproduce | 170 |

## How It Works

1. **Creatures** have neural network brains that take sensory inputs (vision, scent, energy, direction to food) and output actions (speed, turn, scent deposit, jump)
2. **Each step**: Creatures sense environment → brain processes → creature moves → energy decreases
3. **Reproduction**: When energy > threshold, two creatures reproduce with mutations
4. **Evolution**: Best neural networks saved to `newest.json` each generation
5. **Next generation** starts with mutated versions of successful brains

## File Structure

| File | Description |
|------|-------------|
| `numpy_only.py` | NumPy CPU-only version |
| `pytorch_only.py` | PyTorch version (GPU if available) |
| `hybrid.py` | Hybrid NumPy+PyTorch |
| `walls.py` | Adds wall obstacles to environment |
| `graph.py` | Shows evolution progress graphs |
| `headless.py` | Headless server mode (no display, CLI args) |
| `benchmark.py` | Compare NN configs (neurons, crossover, timing) |
| `config.py` | Centralized configuration parameters |
| `analyze.py` | Analyze simulation logs and evolution stats |
| `requirements.txt` | Python dependencies |
| `newest.json` | Saved best neural network |
| `simulation_log.json` | Generation statistics log |

## License

Apache 2.0
