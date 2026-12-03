# Pokémon Emerald Line Matching

**MSc Dissertation in Artificial Intelligence and Data Science**  
*University of Hull — August 2026*  
**Author:** Kim Lizette Salinas Villanueva

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-DOI-blue)](https://doi.org/10.5281/zenodo.24601700)
[![Live Showcase](https://img.shields.io/badge/GitHub%20Pages-Live%20Showcase-black)](https://kimlizette.github.io/team_builder/)
[![Code](https://img.shields.io/badge/Source%20Code-Private%20(Available%20on%20Request)-lightgrey)](mailto:kimlizsalinas@gmail.com)

---

## Abstract

This research investigates whether a neural network can generate viable counter-team recommendations for *Pokémon Emerald* by analysing Pokémon type interactions and matchup characteristics. With **202 available species** in the Hoenn regional Pokédex and teams of up to six Pokémon, the search space spans **87 billion unique combinations**.

To address this, a **dual-pipeline hybrid AI framework** was developed, combining:
1. A **Multi-Task Learning (MTL) Neural Network** to predict 1v1 win probabilities (regression) and tactical classifications (classification).
2. A **Genetic Algorithm (GA)** for progression-aware team optimisation.
3. A **Semantic Asset Recommender** using TF-IDF vectorisation and cosine similarity for held-item and berry selection.
4. A **Natural Language Generation (NLG)** module powered by **Llama 3** (via Ollama) to translate numerical outputs into human-readable battle tips.

---

## System Architecture

The framework is split into an **Offline Pipeline** (data engineering, synthetic battle simulation, and MTL model training) and an **Online Pipeline** (real-time API service powering a web interface, returning 3 optimal teams, item/berry recommendations, and battle tips in **~50 seconds**).

![Dual-Pipeline Hybrid Framework](assets/architecture.png)

### 1. Data Collection & Feature Engineering (Offline)
- **Base Dataset:** Filtered *The Complete Pokémon Dataset* (Banik, 2017) to the **202 Pokémon Emerald species**, aligned with Generation 3 mechanics (Fairy type removed, defence/attack type charts recalculated, evolution levels and in-game obtainability flags added).
- **Web Scraping:** Collected Gym Leader, Rival (May/Brendan), and Elite Four rosters, levels, held berries, items, and move pools from Pokémon Database, Serebii, and Bulbapedia.
- **Encoding & Vectorisation:** Built a shared **TF-IDF** vocabulary across items, berries, and moves (removing stop words and generic combat terms) and applied **One-Hot Encoding** (summed for dual-type species).
- **Synthetic Data Generation:** Simulated **100,000 1v1 matchups** (80,000 train / 20,000 validation), pairing random species with vectorised held berries to compute continuous win probabilities and tactical labels.

### 2. Multi-Task Learning (MTL) Neural Network
![MTL Neural Network Architecture](assets/mtl_architecture.png)

- **Stat Branch:** 64-unit dense layer (ReLU), L2 regularisation, 30% dropout.
- **Math Branch:** Two stacked 32-unit layers (ReLU) processing 36 type-interaction features.
- **Shared Layer:** 64-unit decision layer feeding two output heads:
  - **Regression Head (Sigmoid / Huber Loss):** Predicts continuous 1v1 win probability.
  - **Classification Head (SoftMax / SCCE Loss):** Classifies the tactical scenario (3 classes).
- **Training:** Adam optimiser, batch size 128, 50 epochs (~40 seconds total training time), no overfitting observed.

### 3. Online Pipeline (Real-Time Recommendation)
- **Genetic Algorithm (Team Optimisation):** Population of 50 unique 6-Pokémon teams filtered by in-game progression gates and level caps. Evaluates fitness using the MTL win probability (`× 200`) plus structural heuristics. Runs up to 30 generations (early stopping after 8), converging in **~10 seconds** and returning the top 3 unique teams.
- **Semantic Asset Recommender:** Compares a composite query vector (opponent's held berries, opponent's move pool, and recommended team types) against all game assets via **cosine similarity**, returning the top 8 items and berries.
- **NLG Battle Tips:** Runs **Llama 3** locally via **Ollama** (`temperature = 0.2` to minimise hallucinations) to generate three context-aware strategic tips based on lead win probability, tactical class, and opponent profile.

---

## Results

### MTL Neural Network Performance
| Task | Metric | Baseline | MTL Model | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Regression** (Win Probability) | MAE | `0.2708` | **`0.0172`** | **93.64% error reduction** |
| **Classification** (Tactical Class) | Accuracy | `44.21%` | **`100.00%`** | **+55.79 pp** (`0.9999` F1) |

![Training and Validation Loss Curves](assets/loss_curves.png)

### Genetic Algorithm Convergence
Tested across three game-progression milestones—early-game (**Roxanne**), mid-game (**Norman**), and late-game (**Wallace**)—the GA adapted to expanding Pokémon pools (16 → 72 → 91), penalising unevolved Pokémon in later stages and balancing offensive coverage with defensive resistances.

![Genetic Algorithm Fitness Progression](assets/ga_progress.png)

### End-to-End Pipeline & PvPoke Validation
Recommended lead matchups were validated against the **PvPoke** 1v1 battle simulator (scores > 500 indicate a win):

| Milestone | Level Cap | Available Pool | Recommended Lead vs. Opponent | MTL Win Prob. | PvPoke Rating | Alignment |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Roxanne** (Rock — Early) | 15 | 16 | Lombre vs. Geodude | `100.0%` | `758` (Win) | Consistent |
| **Norman** (Normal — Mid) | 30 | 72 | Heracross vs. Spinda | `94.4%` | `895` (Win) | Consistent |
| **Wallace** (Water — Late) | 58 | 91 | Ludicolo vs. Wailord | `99.5%` | `508` (Win) | Consistent* |

*\*The narrow PvPoke victory in the late-game matchup highlights the limitation of static probability evaluation versus turn-by-turn combat simulation.*

---

## Limitations & Future Work

- **Static vs. Turn-Based Evaluation:** The MTL network evaluates matchups statically and does not model turn order, move sequencing, HP changes, passive abilities, weather, or complex held-item effects.
- **NLG Ground Truth:** Battle tips accurately reflect pipeline metrics but lack a ground-truth benchmark and cannot yet provide turn-by-turn move sequencing.
- **Future Work:** Integrate a dynamic turn-based simulation engine (potentially via **Reinforcement Learning**) to improve late-game accuracy and enable turn-by-turn NLG guidance across additional game generations.

---

## Tech Stack
`Python` · `Neural Networks (MTL)` · `Genetic Algorithms` · `TF-IDF & Cosine Similarity` · `Llama 3 (Ollama)` · `Web Scraping` · `Synthetic Data` · `REST API`

---

## Citation
```bibtex
@mastersthesis{salinasvillanueva2026pokemon,
  author  = {Salinas Villanueva, Kim Lizette},
  title   = {Pokémon Emerald Line Matching},
  school  = {University of Hull},
  year    = {2026},
  month   = {August},
  note    = {Available at: https://doi.org/10.5281/zenodo.24601700}
}
