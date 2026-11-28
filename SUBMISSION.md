# HW7 submission — Blackjack

## AI-use declaration

I used ChatGPT to understand the assignment, explain formulas,
develop Python code and compare the results. I used Jupyter
Notebook to run the experiments and GitHub to save the files.

## Setup and reproduction

Environment: Windows, Anaconda, Jupyter Notebook.

Dependencies and versions are recorded in requirements.txt.

Installation:
pip install -r requirements.txt

Paper replay:
python paper_replay.py

Training and frozen-policy evaluation:
python blackjack_experiments.py

Parameters:
- Alpha = 0.1
- Gamma = 1.0
- Seeds: 11, 22, 33

## Part A — Count states and actions

[Paper answers and comparison table](paper/)

- Blackjack: 10 × 10 × 2 = 200 observation states.
  Two actions: Hit and Stick. Q-table size = 400.

- Durak: C(36,6) = 1,947,792 possible hands.
  Opponent hands: C(29,6) = 475,020.
  Legal actions: 6 attacking actions or 4 defense actions.

- Tic-tac-toe: 3^9 = 19,683 raw board configurations.
  There are 9 action labels and 5 legal actions in the example.

- Nim: (2+1)(3+1)(4+1) = 60 pile configurations.
  Including player turn: 60 × 2 = 120 encodings.
  Legal action counts: 9, 3 and 0.

Blackjack and Durak contain hidden information.
Tic-tac-toe and Nim have fully observable states.

These counts depend on the state representation and assumptions.

## Part B — Paper calculations

[Paper calculations](paper/)

Four methods were calculated using the given game histories:

- Model-Based Learning: two synchronous sweeps.
- Monte Carlo: one pass.
- TD(0): two passes.
- Q-Learning: two passes.

All initial V-values and Q-values were zero.

The final results were:

- Model-Based V(A) = -0.333333
- Monte Carlo V(A) = -0.333333
- TD(0) V(A) = -0.14003
- TD(0) V(B) = -0.0181
- Q(A, Hit) = -0.13922
- Q(B, Stick) = -0.0181

Unobserved actions retained their initial zero values.

## Part C — Reproduce the calculations

[Fixed-history replay output](outputs/paper-replay/)

[Detailed comparison](outputs/paper-replay/detailed_comparison.csv)

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-Based | A | Sweep 1 | -0.333333 | -0.333333 | 0 | Match |
| Model-Based | A | Sweep 2 | -0.333333 | -0.333333 | 0 | Match |
| Monte Carlo | A | Final | -0.333333 | -0.333333 | 0 | Match |
| Monte Carlo | B | Final | 0 | 0 | 0 | Match |
| TD(0) | A | Pass 1 | -0.08 | -0.08 | 0 | Match |
| TD(0) | B | Pass 1 | -0.01 | -0.01 | 0 | Match |
| TD(0) | A | Pass 2 | -0.14003 | -0.14003 | ≈ 0 | Numerical precision |
| TD(0) | B | Pass 2 | -0.0181 | -0.0181 | ≈ 0 | Numerical precision |
| Q-Learning | A / Hit | Pass 1 | -0.08 | -0.08 | 0 | Match |
| Q-Learning | B / Stick | Pass 1 | -0.01 | -0.01 | 0 | Match |
| Q-Learning | A / Hit | Pass 2 | -0.13922 | -0.13922 | ≈ 0 | Numerical precision |
| Q-Learning | B / Stick | Pass 2 | -0.0181 | -0.0181 | ≈ 0 | Numerical precision |

Total checks: 50.
All checks passed: True.

The maximum final difference was approximately 2.78e-17.
This is caused by floating-point precision.

The complete intermediate results are saved in the CSV files.

## Part D — Simulated games

### Fixed-policy value estimates

The fixed policy hits below 20 and sticks at 20 or 21.

I collected 10,000 games for each seed: 11, 22 and 33.
The checkpoints were 100, 1000 and 10000 games.

- [Shared logs](outputs/logs/)
- [Checkpoint values and visit counts](outputs/tables/state_values.csv)
- [Model convergence](outputs/tables/model_convergence.csv)
- [Frequent and rare states](outputs/tables/frequent_rare_comparison.csv)

Model-Based Learning estimates transition probabilities
and expected rewards.

Monte Carlo uses complete episode returns.

TD(0) updates state values after every transition.

Missing states are represented as NaN because they were
not observed or had insufficient model information.
Missing values are not equal to zero.

Rare states have fewer observations, so their estimates
can differ more between methods.

### Q-learning and baseline evaluation

Q-Learning was trained for 50,000 games per seed.
Epsilon values were 0.2 and 0.

Each frozen policy was evaluated using 10,000 new games.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Fixed Policy | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-Learning / 0.2 | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q-Learning / 0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | Fixed Policy | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-Learning / 0.2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q-Learning / 0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | Fixed Policy | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-Learning / 0.2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q-Learning / 0 | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |

[Evaluation results](outputs/tables/evaluation_results.csv)

[Final summary](outputs/tables/final_summary.csv)

Average mean rewards:

- Fixed Policy: -0.3531
- Q-Learning, epsilon = 0: -0.0732
- Q-Learning, epsilon = 0.2: -0.0697

Both learned policies performed better than the fixed policy.

### Plots and learned policies

- [Training curve, epsilon = 0.2](outputs/plots/learning_curve_eps0.2.png)
- [Training curve, epsilon = 0](outputs/plots/learning_curve_eps0.0.png)
- [Q-tables and state-action counts](outputs/tables/q_values_and_visits.csv)
- [Hit and Stick policy tables](outputs/tables/)
- [Final evaluation plot](outputs/plots/final_evaluation.png)

Without usable ace:

- [Model-Based](outputs/plots/Model-Based_ace0.png)
- [Monte Carlo](outputs/plots/Monte%20Carlo_ace0.png)
- [TD(0)](outputs/plots/TD(0)_ace0.png)

With usable ace:

- [Model-Based](outputs/plots/Model-Based_ace1.png)
- [Monte Carlo](outputs/plots/Monte%20Carlo_ace1.png)
- [TD(0)](outputs/plots/TD(0)_ace1.png)

Q-tables, greedy policies and action counts were saved
separately for usable-ace and no-usable-ace states.

### Explain your results

Prediction versus control:

Model-Based Learning, Monte Carlo and TD(0) estimate
the value of the fixed policy. Q-Learning learns action
values and improves the policy.

Terminal updates:

The terminal state value is zero. Therefore, terminal
updates use only the final reward.

Usable aces:

An ace can count as 1 or 11. A usable ace changes the
risk of hitting, so it must be included in the state.

Exploration:

Epsilon = 0.2 allows random actions and helps the agent
explore more state-action pairs. Epsilon = 0 uses greedy
actions with random tie-breaking.

Coverage:

Frequently visited states receive more updates.
Rare or unvisited actions have less reliable estimates.
An initial Q-value of zero does not mean an action is good.

Variation across seeds:

The results vary because cards and action choices are random.
Epsilon = 0.2 performed better for seeds 11 and 22,
while epsilon = 0 performed better for seed 33.

Policy improvement:

The fixed policy achieved a win rate of 29.49%.
Q-Learning with epsilon = 0.2 achieved 41.97%.

The improvement was 12.48 percentage points.
The mean reward improved from -0.3531 to -0.0697.

Q-Learning improved the policy, but the average reward
remained negative. Exploration performed slightly better
on average, but not for every seed.
