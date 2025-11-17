# Project 1 — Bayes Filter

---

## 1. How to Run the Project

This project provides two maze layouts and multiple configuration options for testing your Bayes Filter and Pacman agent implementation.

### **Available Layouts**
- `large_filter`
- `large_filter_walls` (contains many internal walls)

### **Configurable Parameters**
You can change:
- **Ghost personality**: `afraid`, `fearless`, `terrified`
- **Number of ghosts**: `--nghosts N`
- **Layout**: `--layout layout_name`
- **Random seed**: `--seed S`

### **Run Commands (copy–paste in the terminal)**

```bash
python run.py --ghost afraid --nghosts 1 --layout large_filter_walls --seed 3
```

```bash
python run.py --ghost terrified --nghosts 2 --layout large_filter_walls --seed 300
```

```bash
python run.py --ghost fearless --nghosts 3 --layout large_filter --seed 42
```

You must run all commands from inside the project root directory:
```
IA_project1_2526-main/
```

---

## 2. Project Instructions

Pacman is equipped with:
- a magic gun that makes ghosts **edible** but also **invisible**,
- and a **noisy distance sensor** returning a Manhattan distance corrupted by binomial noise  
    *(e = d_true + z − n·p ,  where z ∼ Binom(n = 4, p = 0.5))*

Your task is to implement a **Bayes Filter** to track ghost positions and a **Pacman agent** that eats all ghosts as fast as possible.

### **What you must implement**
You must modify **only** the file `bayesfilter.py`.

#### 1) BeliefStateAgent  
Implement the three core components of the Bayes filter:
- `transition_matrix`
- `observation_matrix`
- `update`

The `update` function **must** use your `transition_matrix` and `observation_matrix`.

#### 2) PacmanAgent  
Implement the method:
- `_get_action`

This agent only knows:
- its own position,
- and the belief states about ghost positions.

It must use these beliefs to efficiently eat all ghosts.

### **Ghost Policies**
All ghosts use the same policy (`afraid`, `fearless`, or `terrified`).  
The policies are defined in:  
`pacman_module/ghostAgents.py`

---

## Evaluation

Your project grade is based on:

### Bayesian Components
- **transition_matrix** — 25%
- **observation_matrix** — 25%
- **update** — 25%

Each component is evaluated **independently** to avoid error propagation (your update is tested with the instructor's transition/observation matrices).

### Pacman Controller (20%)
Your agent is run on several layouts.  
Scores are interpreted as:

- `< 500` → too low, full penalty  
- `500–700` → below expectations, half penalty  
- `700–900` → penalty decreases linearly  
- `≥ 900` → full points

### Code Style (5%)
- Must be PEP‑8 compliant.

---