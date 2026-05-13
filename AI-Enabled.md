# 01219462 Software Engineering for AI-Enabled System: Final Project

**Academic Year:** 2567 (2024-2025)  
**Project Title:** Turn-Based Fighting Game with AI companion
using Reinforcement Learning  
**GitHub Repository:** https://github.com/SpezSpellz/sync-and-strike

## Team Members

| Name                 | Student ID | Role (Data Scientist / Software Engineer) |
| :------------------- | :--------- | :---------------------------------------- |
| Pawat Sarnchawanakit | 6610545898 | Data Scientist + Software Engineer        |
| Jiramate Kedmake     | 6610545201 | Software Engineer                         |
| Yutivich Tun-ueng    | 6610545910 | Software Engineer                         |

---

## PART A: AI-Enabled System Design

## 1. Project Definition

- **Motivation:**  
   Many games that include companions that fight alongside the player  
   However, these companions often:
  - feel useless, unreliable, and lifeless
  - make poor or confusing decisions
  - do not align with the player’s playstyle

  As a result, players often feel that:
  - the AI is a burden rather than a teammate
  - there is no real sense of cooperation
  - the companion does not feel like a “partner” or “friend”

  AI is necessary because:
  1. Reinforcement Learning AI is needed to adjust
     the companion to the player’s play-style and
     preferences, This makes it feels more like an
     actual teammate and not a burden.
  2. In such a complex turn-based fighting game, the number of possible situations is
     extremely large: - different positions - different fine-tuned movement - different moves - different continous angle values for jump power / knockback - timing (frame) differences - predicting the opponent
  3. There is no complete solution
     - Player behavior is constantly shifting, using RL's online learning allows the model to constantly adapt to the player's changing playstyle
  4. Partial solution is acceptable
     - The model need not be making the best perfect move as long as it's good enough that the player feels that it is a reliable teammate or a challenging enemy

  Because of this complexity and requirements, it is impossible to write rules for every situation.
  Using reinforcement learning, the AI can learn effective strategies through
  experience by interacting with the environment and improving its decisions
  over time.

  Our target users are gamers who wants a reliable and lifelike teammate / enemy for an engaging fight in-game.

- **Expected Impact:** With our game, we hope to be able offer a fun experience for gamers when interacting with our immersive and life-like enemies and companions.

For this part we will focus on the enemy agent system.

## 2. System Components Design

### 2.1 System Objectives

- **System Goals:** The enemy AI must be able to fight well against users, and the companion AI must be able to learn and adapt to the player preferences.
- **Leading Indicators:** Damage taken : Damage received ratio, k/d ratio
- **User Outcomes:** User able to have a fun challenging fight against the enemy AI agent.

### 2.2 AI Component Design

- **Problem Identification:** What moves the enemy agent has to make to be able to fight against a player in a life-like fashion and be challenging.
- **AI Canvas:**
  ![](images/ai-canvas.png)

- **MLOps Stack Canvas:**
  ![](images/mlops-canvas.png)

- **Risk Analysis:**  
  **REQ/ENV/SPEC:**

| Category                 | Description                                                                                | Constraints                                                                                                      |
| ------------------------ | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| **Environment (ENV)**    | The external world where the system operates. Things the developer _cannot_ fully control. | Player's hardware, OS stability, input latency, player's tendency to click buttons rapidly.                      |
| **Requirements (REQ)**   | What the user needs the system to do. The "What."                                          | The system must allow move selection, and provide visual feedback of the outcome.            |
| **Specification (SPEC)** | The hardware/software rules to meet requirements. The "How."                               | on lock in button triggers simulation; AI uses a PPO algorithm; Result is rendered via 2D Sprite Renderer. |

* **Fault Tree Analysis (FTA):**
![](./images/fta.svg)

| ID | Cut Set | Gate Type | Description |
| --- | --- | --- | --- |
| **MCS 1** | {UI Component Freezes} | OR | An environmental crash stops the player from interacting. |
| **MCS 2** | {Lock-In Logic Bug} | OR | A code error prevents the "Lock In" signal from reaching the Manager. |
| **MCS 3** | {AI Infinite Loop} | OR | The AI never returns a move, causing the Manager to wait forever. |
| **MCS 4** | {Battle Engine Exception} | OR | A math error (e.g., divide by zero) crashes the simulation. |

Mitigation Strategies

#### **A. Input & UI Safeguards (Mitigating MCS 1 & 2)**

* **Input Validation:** Ensure the "Lock In" button is disabled until a valid move is selected to prevent "null" data from being sent.
#### **B. AI & Logic Robustness (Mitigating MCS 3 & 4)**

* **Loop removel:** Make the AI a "single-pass" neural net, preventing deadlocks from loops.
* **Try-Catch Blocks:** Wrap the Game logic in exception handling. If a crash occurs, the game should revert to the state *before* the turn started rather than crashing the game.

### 2.3 User Interaction & Intelligence Experience

- **Interaction Design:** Automation (for enemy) Automation with feedback prompt after each move chosen (for companion)
- **Deployment Location:** Embedded since this is a single-player game with offline support and the model is pretty light.
- **Operational Considerations:** The model must not be too large < 300MB and speed need not be too slow < 3 seconds per inference.

### 2.4 Feedback & Monitoring

- **Feedback Mechanism:** There will be a simple prompt after each time the AI companion has chosen a move to ask whether the move is good or not.
- **Monitoring Plan:** A monitoring page in made in Unity will be used to observe AI and gameplay performance metrics such as win rate, match results, and AI companion contribution. The collected data will help evaluate AI effectiveness vs other AI that is not RL and personally trained by the player.
- **Feedback Loop:** Gameplay data from matches is continuously collected and stored in a circular buffer containing recent gameplay samples such as player actions, AI decisions, positions, and match outcomes. Older samples are gradually replaced by newer data to keep the training dataset relevant to current player behavior.
  The retraining pipeline supports incremental learning by training on smaller batches of newly collected data first, allowing players to observe AI improvements earlier instead of waiting for large datasets. Performance metrics such as win rate and contribution are monitored through the Unity monitoring interface and used to identify behaviors that require further retraining and balancing.

---

## PART B: Proof-of-Concept ML Implementation

### 1. Input Data Description and Exploration

- **Data Characteristics:** vectors of position / velocities, Character orientation
- **Fairness Analysis:** No sensitive features.

### 2. Model Training Implementation

- **Methodology:** For training, we used reinforcement learning, preprocessing by cliping to -1 to 1. Rewards given when heading towards enemy, reducing enemy health, and winning, and negative reward given for running away from enemy and health lost, or death.
- **Hyperparameters:**

```yaml
behaviors:
  Basic:
    trainer_type: ppo
    hyperparameters:
      batch_size: 64
      buffer_size: 512
      learning_rate: 0.0003
      beta: 0.005
      epsilon: 0.2
      lambd: 0.95
      num_epoch: 3
      learning_rate_schedule: linear
    network_settings:
      normalize: false
      hidden_units: 64
      num_layers: 3
      vis_encode_type: simple
    reward_signals:
      extrinsic:
        gamma: 0.9
        strength: 1.0
    keep_checkpoints: 5
    max_steps: 50000000
    time_horizon: 64
    summary_freq: 2000
```

- **Training loop:**  
  For training, we run a simulation simulating the agent fighting another agent. The other agent are of different types as shown below in the experimentation summary.  
  We give reward on enemy health lost, closing the distance, and winning the round.
  We subtract reward when the agent died, the agent retreats, or the agent loses health.  
  Once the agent or the enemy died or time is up, we reset the environment and start a new round and repeat.  
  The rest follows standard PPO training.

### 3. Model Fairness Analysis

The model does not use sensitive demographic features such as gender, race, or age during training. The input features mainly consist of gameplay-related variables including character positions, velocities, action states, and orientation. Therefore, traditional demographic fairness concerns are not directly applicable to this project.

However, gameplay-related bias may still occur if the training data overrepresents certain player strategies, movement patterns, or combat situations. For example, the AI may favor aggressive actions if the majority of training matches contain offensive playstyles. But that is intended so that the companion AI adapts to the player playstyle.

### 4. Model Versioning and Experimentation

- **ML-agents Versioning and Experimentation:**

![image](./images/ai-enabled-summary.png)

For the first run, I trained it on a random acting agent, this is because it's pretty simple to program.

After doing this, while it does attack, it doesn't work very well and the player can easily beat it.

For the second run, I trained it on a rule based agent that will pathfind toward the AI agent and spam attacks.

When training using this approach, it takes a very long time to train.  
After doing this, the AI seems to act weirdly when facing a real player, it's like following some kind of predetermined script causing it to appear unlifelike and not challenging.

For the final run, I mixed the two approach by interlacing the two types of bots between rounds.

After training this run, The bot was very fun to fight, it is very lifelike and can fight well and is pretty challenging so this model was chosen.

- **Selection Justification:** The final model was chosen because it is challenging enough to be fun and not dumb-looking unlike the adversarial-like ones trained solely using rule-based agent.


### 5. Model Explainability

- **Global Explainability:** The model primarily relies on spatial and movement-related features to make decisions during gameplay. The most influential features include the X and Y coordinates of both the player and enemy and their movement velocities. These inputs help the model determine relative positioning, distance, attack range, and movement direction. Decision boundaries are mainly formed around combat distance, vertical positioning, and movement prediction, allowing the AI to adapt its actions based on the current game state.  
  To help explain the model, we plot some graph using PCA and created a smaller inherently explainable models and trained it on the output of our model to get an idea of how it works:

For the flip attribute:
![](./images/pca_flipped.png)  
you can see a clear dividing line.  
![](./images/flip_tree.png)  
From the tree we can see it is mainly based on the enemy x position and self position x.

For the moves attribute:
![PCA moves](images/pca_moves.png)
I was a bit surprised when I see how orderly it seems and how there seems to be mainly two moves used.  
To get more info I looked at the tree:  
![Moves Tree](images/moves_tree.png)

Interesting it only mainly uses, Walk Forward, Horizontal Slash, and Vertical Slash. The most influential attributes are the enemy positions and self positions, and self x velocity.

### 6. Prediction Reasoning

1. ![](images/explain1.png)
   Here we can see that the model choosing **Horizontal Slash** based on mainly the x coordinates of enemies and self. This is because horizontal slash has a certain range requirements. Furthermore, the Y coordinates is also considered because the move has very small height compared to vertical slash.
2. ![](images/explain2.png)
   For isFlipped, it mainly uses Enemy X and Self X to orient itself towards the enemy, you can see how input differ from previous example. Y coords is also used as it may want to dodge an attack when the agent is falling in front of the enemy by dashing.
3. ![](images/explain3.png)
   This uses same input as last explanation but I want to look at jump direction. you can see once again the X coordinates dominate as maybe if you are close enough, you might just want to attack instead but you might want to escape if you can't close the distance, the y coordinates is usedas well for the same reason above. the velocities are used a little to help predict where the enemy might go next.

### 7. Model Deployment

- **API Documentation:**

While the model is primarily embedded within the game engine for low-latency performance, this **FastAPI** service (`main.py`) provides an external interface for remote inference and model interpretability.

### Endpoints Summary

| Method   | Endpoint   | Description                                                      |
| -------- | ---------- | ---------------------------------------------------------------- |
| **GET**  | `/`        | Web interface for manual inference testing.                      |
| **POST** | `/predict` | Predicts the next game action based on state data.               |
| **POST** | `/explain` | Generates a SHAP visualization explaining a specific prediction. |

---

### Detailed Documentation

### 1. Predict Action

**`POST /predict`**

Calculates the optimal move, jump parameters, and knockback (KB) values based on the current spatial state of both the player and the enemy.

#### Request Body

```json
{
  "data": [pos_x, pos_y, vel_x, vel_y, e_pos_x, e_pos_y, e_vel_x, e_vel_y]
}

```

_All values should be passed as `float`._

#### Success Response (Example)

```json
{
  "isFlipped": false,
  "isFlippedIndex": 1,
  "move": "Dash",
  "move_index": 2,
  "kb_power": 0.85,
  "kb_direction": 3.14159,
  "jump_power": 1.2,
  "jump_direction": 1.5707
}
```

---

### 2. Explain Prediction (SHAP)

**`POST /explain`**

Analyzes the contribution of each input feature toward a specific output using SHAP (SHapley Additive exPlanations). Returns a **waterfall plot** in SVG format.

#### Request Body

| Field    | Type          | Description                                                |
| -------- | ------------- | ---------------------------------------------------------- |
| `data`   | `list[float]` | The 8-element state vector (same as `/predict`).           |
| `target` | `string`      | The specific output key to explain (e.g., `"jump_power"`). |
| `index`  | `integer`     | The index of the specific class or continuous output.      |

```json
{
  "data": [10.5, 2.0, 0.1, -0.5, 15.0, 2.0, 0.0, 0.0],
  "target": "move",
  "index": 0
}
```

#### Response

- **Type:** `image/svg+xml`
- **Content:** A visual breakdown showing which features (e.g., `Enemy X` or `Self Velocity Y`) most influenced the model's decision for the requested target.

---

### Feature Mapping

When using the `/explain` endpoint, the following feature names are mapped to your input vector:

1. **Self X / Y**: Current player coordinates.
2. **Self Velocity X / Y**: Current player momentum.
3. **Enemy X / Y**: Current opponent coordinates.
4. **Enemy Velocity X / Y**: Current opponent momentum.

- **Scalability:** Runs on a per player basis on the client, horizontally scales by default no need for servers.

---

## PART C: UI-Model Interface

### 1. UI Design & Mockups

- For the UI, we use standard game interface, AI will do automation (playing as companions/enemies automatically).
  Moves the player made will affect their position/velocity allowing the AI agent to calculate its next moves.

### 2. Interface Contract

- **Request Payload (JSON Schema):** See above
- **Response Payload:** See above
- **Error Handling:** error 400 bad request if bad request payload.
- **Sequence Diagram:** ![](./images/sequence.svg)

### 3. Interface Testing

- **Scenarios:**

1. Select move, lock in
   Result AI plays move and everything works.
2. Select move, flip, then lock in.
   Result AI plays move and everything works.
3. Select jump, select power and direction, then lock in.
   Result Jump according to power and direction and everything works.

- **Integration Challenges:** nil

---

## AI Usage Disclosure

Gemini was used to draft a template for this document.
