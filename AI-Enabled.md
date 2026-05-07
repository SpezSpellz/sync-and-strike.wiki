# 01219462 Software Engineering for AI-Enabled System: Final Project
**Academic Year:** 2567 (2024-2025)  
**Project Title:** Turn-Based Fighting Game with AI companion
using Reinforcement Learning  
**GitHub Repository:** https://github.com/SpezSpellz/sync-and-strike

## Team Members
| Name | Student ID | Role (Data Scientist / Software Engineer) |
| :--- | :--- | :--- |
| Pawat Sarnchawanakit | 6610545898 | Data Scientist + Software Engineer |
| Jiramate Kedmake | 6610545201 | Software Engineer |
| [Name 3] | [ID 3] | Software Engineer |

---

## PART A: AI-Enabled System Design

### 1. Project Definition
* **Motivation:**  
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
    extremely large:
        - different positions
        - different fine-tuned movement
        - different moves
        - different continous angle values for jump power / knockback
        - timing (frame) differences
        - predicting the opponent
    
    3. There is no complete solution
        - Player behavior is constantly shifting, using RL's online learning allows the model to constantly adapt to the player's changing playstyle
    4. Partial solution is acceptable
        - The model need not be making the best perfect move as long as it's good enough that the player feels that it is a reliable teammate or a challenging enemy

    Because of this complexity and requirements, it is impossible to write rules for every situation.
    Using reinforcement learning, the AI can learn effective strategies through
    experience by interacting with the environment and improving its decisions
    over time.

    Our target users are gamers who wants a reliable and lifelike teammate / enemy for an engaging fight in-game.
* **Expected Impact:** [Value delivered to end users].

For this part we will focus on the enemy agent system.  

### 2. System Objectives (MAC)
* **System Goals:** Able to fight well against users.  
* **Leading Indicators:** Damage taken : Damage received ratio, k/d ratio  
* **User Outcomes:** User able to have a fun challenging fight against the agenet. 

### 3. AI Component Design
* **Problem Identification:** What moves the enemy agent has to make to be able to fight against a player in a life-like fashion and be challenging.
* **AI Canvas / MLOps Stack Canvas:** [Attach or link your diagram here].
* **Risk Analysis:** * **REQ/ENV/SPEC:**
    * **Fault Tree Analysis (FTA):** [Minimum Cut Sets and mitigation strategies].

### 4. User Interaction & Intelligence Experience
* **Interaction Design:** Automation.
* **Deployment Location:** Embedded since this is a single-player game with offline support and the model is pretty light.
* **Operational Considerations:** The model must not be too large < 300MB and speed need not be too slow < 3 seconds per inference.

### 5. Feedback & Monitoring
* **Feedback Mechanism:** [How users provide feedback after predictions].
* **Monitoring Plan:** [Metrics and tools for production monitoring].

---

## PART B: Proof-of-Concept ML Implementation

### 1. Data Exploration & Fairness
* **Data Characteristics:** vectors of position / velocities.
* **Fairness Analysis:** No sensitive features.

### 2. Model Training & Experimentation
* **Methodology:** [Preprocessing, architecture, and validation steps].
* **ML-agents Experimentation:** [Summary of at least three versions/runs].
* **Selection Justification:** [Why the final model was chosen].

### 3. Explainability & Reasoning
* **Global Explainability:** [Feature importance or decision boundaries].
* **Prediction Reasoning:** [SHAP/LIME output for 3 test cases, explained for non-technical users].

### 4. Model Deployment
* **API Documentation:** model is embedded internally, but for API's sake is also available using the main.py fastapi see [INSERT FastAPI docs here] for documentation.
* **Scalability:** Runs on a per player basis on the client, horizontally scales by default no need for servers.

---

## PART C: UI-Model Interface

### 1. UI Design & Mockups
* [Insert Wireframes/Mockups showing AI uncertainty and feedback loops].

### 2. Interface Contract
* **Request Payload (JSON Schema):**
* **Response Payload:**
* **Error Handling:** [HTTP status codes and error formats].
* **Sequence Diagram:** [End-to-end interaction flow].

### 3. Interface Testing
* **Scenarios:** [Description and results of at least three test scenarios].
* **Integration Challenges:** [How challenges were resolved].

---

## AI Usage Disclosure
Gemini was used to draft a template for this document.