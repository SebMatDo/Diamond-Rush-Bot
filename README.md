# Diamond Rush Bot

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Proof of Concept](https://img.shields.io/badge/Status-Proof%20of%20Concept-orange.svg)](#status)

An intelligent automated bot for playing **Diamond Rush** from the [Minijuegos](https://www.minijuegos.com) gaming platform. This project combines **computer vision** for real-time game perception with **AI-powered decision making** to autonomously solve Diamond Rush puzzles.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Demo](#demo)
- [How It Works](#how-it-works)
- [Limitations](#limitations)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

## 🎮 Overview

Diamond Rush Bot autonomously plays Diamond Rush puzzle games by:

1. **Capturing** the game screen in real-time
2. **Analyzing** the game state using computer vision (object detection, grid mapping)
3. **Planning** optimal action sequences using A* pathfinding
4. **Simulating** game mechanics to find winning states
5. **Executing** commands via keyboard input automation

The bot is designed for the standard web version of Diamond Rush and works by intelligently prioritizing objectives (collecting diamonds, avoiding hazards, using keys to open doors) and computing optimal paths to solve each puzzle.

## ✨ Features

- **Real-time Computer Vision**: Automatically detects game elements (player, diamonds, rocks, spikes, doors, keys, ladders)
- **Intelligent Path Planning**: Uses A* algorithm to find optimal routes between objectives
- **Game State Simulation**: Predicts game outcomes before executing actions
- **Autonomous Gameplay**: Handles puzzle solving without human intervention
- **Multiple Game Objects**: Supports interaction with diamonds, rocks, doors, keys, spike traps, and more
- **Physics Simulation**: Simulates rock physics and falling mechanics
- **Debug Mode**: Supports testing with pre-recorded screenshots

## 🏗️ Architecture

The project is built on a modular architecture with clear separation of concerns:

```
Diamond-Rush-Bot/
├── diamond_rush_vision.py    # Computer vision & object detection
├── game_state.py              # Game state representation & logic
├── smart_agent.py             # AI decision making (delegates to StateSolver; keeps legacy DFS)
├── state_solver.py            # Compact A* state solver with macro-steps & exact game rules
├── a_star.py                  # A* pathfinding algorithm (legacy)
├── keyboard_simulator.py       # Input automation
├── cell.py                     # Grid cell data structure
├── game_action.py              # Action representation
├── rock_simulation.py          # Physics simulation (legacy helper)
└── main.py                     # Entry point (--show-image flag & probe_button re-scan)
```

### Key Components

| Module | Responsibility |
|--------|---------------|
| **diamond_rush_vision.py** | Screen capture, object detection via template matching, grid extraction |
| **game_state.py** | Grid state management, objective detection, action planning |
| **smart_agent.py** | Game simulation, action sequencing, win condition detection |
| **a_star.py** | Pathfinding between player and objectives |
| **keyboard_simulator.py** | Executes planned actions via keyboard input |
| **cell.py** | Individual grid cell properties (walkability, weight, neighbors) |

## 📦 Requirements

- **Python**: 3.10 or higher
- **Operating System**: Windows/macOS/Linux

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Diamond-Rush-Bot.git
cd Diamond-Rush-Bot
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Detailed dependencies:**
```bash
pip install opencv-python      # Computer vision & image processing
pip install numpy              # Numerical operations & image arrays
pip install pyautogui          # Screen capture & automation
pip install Pillow             # Image support for pyautogui screenshots
pip install "pyKey @ git+https://github.com/gauthsvenkat/pyKey.git"  # Keyboard control (Windows SendInput)
```

## 💻 Usage

### Running the Bot

```bash
python main.py
```

The bot will:
1. Continuously capture the game screen
2. Detect the game grid and all objects
3. Compute an optimal solution path
4. Execute keyboard commands to play the game

### Debug Visualization

The bot supports debug visualization of the detected grid with tagged cells. You can control this behavior through the `show_image` parameter:

**With Debug Visualization (`show_image=True`):**
```python
first_grid = vision.realtime_mode(True)
```
- Displays the detected game grid with all tagged cells (labels and bounding boxes)
- Pauses and waits for you to press **ENTER** to continue
- You need to refocus game after pressing enter

**Example of Tagged Cells Visualization:**

![Tagged grid example showing detected diamonds, rocks, spikes, and player position](readme_screenshot/example.jpg)

**Without Visualization (`show_image=False`):**
```python
first_grid = vision.realtime_mode(False)
```
- No debug image is displayed
- Game window remains focused throughout execution
- Recommended for actual gameplay without interruptions

### Debug Mode (Using Saved Screenshots)

To test the bot with a pre-recorded game state:

```python
from diamond_rush_vision import DiamondRushVision

vision = DiamondRushVision()
grid = vision.debug_mode("screenshots/screenshot18.png")
```

## 🎬 Demo

Watch the agent in action solving Diamond Rush puzzles:

[![Watch the demo on YouTube](https://img.shields.io/badge/YouTube-Watch%20Demo-red?logo=youtube)](https://youtu.be/J1k1kEa-UyU)

This video demonstrates the complete flow of the bot:
- Real-time game detection and grid analysis
- Vision system identifying all game objects
- AI agent computing the optimal solution path
- Autonomous execution of keyboard commands to solve the puzzle

## 🧠 How It Works

### 1. Vision System
- Captures screen via `pyautogui`
- Uses **template matching** to detect game objects (diamonds, rocks, spikes, etc.)
- Extracts game area using color-based contour detection
- Maps detected objects to a 2D grid representation

### 2. Game State Analysis
- Builds an internal grid model from detected objects
- Identifies key objectives: diamonds, keys, doors, ladder
- Calculates walkable paths considering spikes and obstacles
- Tracks player position and inventory (keys held)

### 3. Pathfinding
- Implements **A* algorithm** with heuristic-based search
- Computes optimal routes considering:
  - Terrain weights (normal terrain, spikes, diamonds, keys)
  - Walkability (respecting fall zones and obstacles)
  - Objective priorities (get gems → find ladder)

### 4. Decision Making (`StateSolver` vs. Legacy Prototype)
- **Legacy prototype (`simulate_legacy_dfs`):** originally built in limited time using DFS + weighted BFS with action priorities. It reliably solved levels without rocks, but rock simulation had bugs and `copy.deepcopy` of full 15×10 `Cell` grids caused heavy combinatorial explosion.
- **Current solver (`state_solver.py`):** keeps the same high-level idea (game states + macro-actions + prioritizing safe objectives before pushing rocks or triggering spikes), improved in three ways:
  1. **Lower RAM and CPU overhead:** separates the static map from a compact, immutable, hashable state tuple of `frozenset` coordinates `(player_pos, keys_held, rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up)` instead of cloning 150 `Cell` objects per step.
  2. **Explores far more combinations without repeating:** `best_g` (`O(1)` lookup) prevents revisiting worse states, `_safe_free_collect` collapses redundant permutations for safe nearby diamonds/keys, and a two-queue Weighted A\* (`pq_fast` + `pq_phase`) orders exploration.
  3. **Exact game rules modeled:** pushing rocks any number of tiles (including into corners), pushing rocks onto diamonds without collecting them (the player collects them when stepping on that tile), pushing rocks onto untriggered spikes (never `spike-up`), filling `fall` holes, single-key carry limit (`keys_held` ∈ `{0, 1}`), and targeted `probe_button` re-scans when multiple metal doors exist.

### 5. Execution
- Converts planned path into keyboard commands (↑ ↓ ← →)
- Simulates input with timing delays (~150ms per move)
- Monitors game progress in real-time

## ⚠️ Limitations

**Computer Vision Limitations:**
- Object detection relies on **template matching** and may fail with:
  - Screen resolution changes or non-standard game rendering
  - Graphical glitches or overlays
  - Different lighting/contrast conditions
  - Game UI elements appearing in unexpected locations

**Agent Limitations:**
- Decision-making can fail when:
  - Game state estimation diverges from actual game state
  - Complex puzzle mechanics are encountered
  - Rock physics simulation is inaccurate
  - Hidden or context-dependent game rules are present

**General Limitations:**
- Designed for standard Minijuegos web version
- Requires consistent game screen positioning
- Limited to the objects and mechanics in the training set
- No learning/adaptation between games - uses hardcoded logic
- May not solve all puzzle variations or custom difficulty levels

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚡ Status

**Proof of Concept (improved with `StateSolver`)** — The original legacy DFS prototype was built quickly and left rock simulation incomplete. The current compact A\* `StateSolver` keeps the same high-level design while making state simulation much faster and able to explore far more combinations.

- **Verified through Level 17** of the game (including multi-step rock pushes, single-key multi-door levels, spikes, and button/metal-door puzzles such as Levels 4, 6, 10, 11, and 17).
- **Known limitation after Level 17:** begins failing on later levels where multiple buttons and metal doors share identical sprites, making it visually ambiguous which button opens which door from a screenshot.