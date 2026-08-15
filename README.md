# Nvolution
<p align="center"> 
    <img src="https://img.shields.io/github/issues/Simonko-912/nvolution" alt="Issues">
    <img src="https://img.shields.io/github/forks/Simonko-912/nvolution" alt="Forks">
    <img src="https://img.shields.io/github/stars/Simonko-912/nvolution" alt="Stars">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License (Apache 2.0)">
    <img src="https://img.shields.io/badge/version-0.0.1-blue" alt="Version">
    <img src="https://img.shields.io/badge/contributors-2-orange" alt="Contributors">
    <img src="https://img.shields.io/github/downloads/Simonko-912/nvolution/total" alt="Downloads">
    <img src="https://img.shields.io/badge/build-passing-brightgreen" alt="Build Status"
</p>

### Evolution creature neural network python game

Watch creatures evolve after generations!

## 📊 Evolution Analysis (58 generations)

The simulation shows **clear evolutionary improvement**:

| Phase | Avg Survival | Avg Food/Gen |
|-------|-------------|--------------|
| Early (1-10) | 56.9% | 53 |
| Mid (11-30) | 68.0% | 280 |
| Late (31-58) | 72.5% | 304 |

**Key finding:** Food consumption increased **5.7x** from early to late generations. The creatures evolved dramatically better foraging strategies through neural network evolution!

## Creatures
1. Have 1 layer neural network brains (16 neurons total)
2. Have 13 segment vision segments
3. Communicate using scent
4. Rare mutations
5. Only the fittest survive
6. (Default neuron amount is 64, you can set it to whatever you want the neurons to be, lower for worse devices, delete newest.json before updating)

## Gameplay
1. Only right click to make food right now

## Features
1. A lot of settings
2. Saves best neural network to newest.json each generation
3. Saves generation logs to simulation_log.json
4. Three implementations: PyTorch, NumPy-only, and Hybrid (CPU/GPU)

## Setting example:
```python
SCREEN_WIDTH, SCREEN_HEIGHT = 1000, 650 # Window size
CREATURE_COUNT = 30 
CREATURE_LIMIT = 100
FOOD_COUNT = 300
REPRODUCE_ENERGY = 170 # Minimal energy needed for 2 random creatures to reproduce
START_ENERGY = 140 # Energy the creature starts with
SCENT_GRID_SIZE = 20
SCENT_DECAY = 0.95
SCENT_STRENGTH = 17.0
VISION_SEGMENTS = 36
VISION_RANGE = 200
GENERATION_STEPS = 1000  # cycles per generation
SCENT_SPREAD_RADIUS = 6
SCENT_FALLOFF = 1.5
SHOW_SCENT = True
LAYER_NEURONS = 64 # number of neurons for the hidden layer, before changing delete the old model!

MODEL_SAVE_PATH = "newest"
```

## Example photos
<img width="997" height="679" alt="image" src="https://github.com/user-attachments/assets/8b690143-55cf-4528-afa1-4196578fb4ff" />
<img width="995" height="677" alt="image" src="https://github.com/user-attachments/assets/0fb21a0e-f192-4b00-b62d-bb070afa45eb" />
<img width="399" height="306" alt="image" src="https://github.com/user-attachments/assets/79ef6730-3954-5062-b62d-1e6e8bac0052" /> <img width="884" height="653" alt="image" src="https://github.com/user-attachments/assets/44c45698-5c6f-4bc0-8f28-de28dec82cd2" />
