# 🤖 Q-Bot Arena

<p align ="center">
  <img src="assets/banner.png" alt="Q-Bot Arena Banner" width="100%">
</p>

<p align ="center">
  <strong>Train. Adapt. Win.</strong><br>
  Interactive reinforcement learning simulation where robots learn optimal paths in dynamic environments.
</p>

A reinforcement learning sandbox where different robot types learn to navigate a grid world with rewards, traps, and uncertainty.
Built to  demonstrate practical Q-learning, environment design, and interactive simulation systems.

## 🚀 Overview

Q-Bot Arena is a grid-based reinforcement learning simulation where an agent must:

- Reach the exit  
- Collect a treasure for maximum reward  
- Avoid traps (or learn how to deal with them)  
- Adapt to uncertainty in action execution  

Different robot types introduce different constraints, forcing the learning algorithm to adapt its strategy.

## 📸 Demo
### Robot Learning Comparison

![Robot Comparison](assets/robot_comparison.png)

### Training Performance

![Training Curve](assets/training_curve.png)

### Full Interface

![Dashboard](assets/full_dashboard.png)

## 🧠 Why this project matters

This project focuses on understanding behavior, not just implementing an algorithm.
It demonstrates:

- How reward design shapes decision-making  
- Trade-offs between exploration and efficiency  
- The impact of environmental noise (stochasticity)  
- How constraints change optimal policies  

## ⚙️ Features

- Tabular Q-learning (epsilon-greedy)  
- Multiple robot types:
  - ⚙️ Wheels → efficient but vulnerable  
  - 🚜 Tracks → safer but costlier  
  - 🤖 Legs → balanced with reward bias  
  - 🚀 Jetpack → can cross traps at high cost  
- Configurable environment:
  - Grid size  
  - Trap density  
  - Stochasticity (action noise)  
- First episode vs learned policy comparison  
- Training reward curves  
- Automated diagnostics and recommendations  
- Interactive UI with Streamlit  

## 🏗️ Project Structure
Q-Bot Arena/
│
├── app/
│ └── streamlit_app.py
│
├── src/
│ ├── agent.py
│ ├── environment.py
│ ├── simulation.py
│ ├── config.py
│
├── README.md
├── requirements.txt
└── .gitignore

## How it works

### Training
- The agent explores using an epsilon-greedy policy  
- Q-values are updated using the Bellman equation  
- Exploration decays over time  

### Evaluation
- The agent follows a greedy policy (no exploration)  
- The learned path is executed  
- Performance is analyzed automatically
- 
## ▶️ Run locally

Install dependencies:

pip install -r requirements.txt

Run the app:

streamlit run app/streamlit_app.py

## 📊 Example experiments

Try:

- Grid: 8x8 or 10x10  
- Traps: 8–15  
- Episodes: 1200+  
- Stochasticity: 5–10%  

Compare:

- Wheels vs Tracks  
- Legs vs Jetpack  


## 🧠 Design principles

- Clear separation between environment, agent, simulation, and UI  
- Reproducibility through random seeds  
- Focus on readability over premature optimization  
- Interactive visualization to understand learning behavior  

## 👤 About this project
This project is also personal.
From a young age, I’ve been deeply interested in automation and robotics.  
Growing up as the son of an electronics engineer, I was constantly exposed to technology that felt almost magical at the time.
One of my earliest memories is watching a Smith Corona XD 6500 typewriter.  
You could type a sentence, review it on a small screen, and then the machine would "write it by itself" on paper.
At that moment, I didn’t just want to use it — I wanted to understand how it worked inside.
Years later, while studying reinforcement learning, the idea of autonomous agents brought me back to that same curiosity.
What once felt like magic is now something we can design, train, and understand.
Q-Bot Arena is a continuation of that curiosity — turning early fascination into something concrete and interactive.

## 🔜 Version 1.1 (Planned)
- Deep Q-Network (DQN)  
- Neural network-based agent  
- Improved learning on larger environments  
- Q-learning vs DQN comparison  
- Advanced visualization tools  

## ⭐ Final note

This project was designed to bridge theory and practice — turning reinforcement learning into something interactive, testable, and easy to understand.
