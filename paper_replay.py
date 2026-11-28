
from IPython.display import display
import pandas as pd

games = pd.read_csv("data/paper-games.csv")
states = pd.read_csv("data/states.csv")

display(games)
display(states)
import numpy as np
from pathlib import Path

alpha = 0.1
gamma = 1.0

labels = states["label"].tolist()
actions = [0, 1]

games = games.sort_values(["game", "step"])

output = Path("outputs/paper-replay")
output.mkdir(parents=True, exist_ok=True)

print("States:", labels)
print("Alpha:", alpha)
print("Gamma:", gamma)
print("Actions: 0 = Stick, 1 = Hit")
model = games.groupby(
    ["state", "action", "next_state"]
).agg(
    count=("reward", "size"),
    mean_reward=("reward", "mean")
).reset_index()

model["probability"] = (
    model["count"] /
    model.groupby(["state", "action"])["count"].transform("sum")
)

display(model)

model.to_csv(output / "model.csv", index=False)
policy = {
    row.label: int(row.player_sum < 20)
    for row in states.itertuples()
}

V = {s: 0.0 for s in labels}
V["END"] = 0.0

model_results = pd.DataFrame(index=labels)
model_results["V0"] = 0.0

for sweep in range(1, 3):
    new_V = V.copy()

    for s in labels:
        rows = model[
            (model["state"] == s) &
            (model["action"] == policy[s])
        ]

        new_V[s] = sum(
            row.probability *
            (row.mean_reward + gamma * V[row.next_state])
            for row in rows.itertuples()
        )

    V = new_V
    model_results[f"V{sweep}"] = [V[s] for s in labels]

display(model_results)

model_results.to_csv(output / "model_values.csv")
observed = set(zip(games["state"], games["action"]))

unobserved = pd.DataFrame([
    {"state": s, "action": a, "status": "Unobserved"}
    for s in labels
    for a in actions
    if (s, a) not in observed
])

display(unobserved)

unobserved.to_csv(output / "unobserved.csv", index=False)
mc_rows = []

for game_id, episode in games.groupby("game"):
    G = 0.0

    for row in reversed(list(episode.itertuples())):
        G = row.reward + gamma * G

        mc_rows.append({
            "game": game_id,
            "step": row.step,
            "state": row.state,
            "return": G
        })

mc_returns = pd.DataFrame(mc_rows)
mc_returns = mc_returns.sort_values(["game", "step"])

mc_results = mc_returns.groupby("state").agg(
    count=("return", "size"),
    value=("return", "mean")
)

display(mc_returns)
display(mc_results)

mc_returns.to_csv(output / "mc_returns.csv", index=False)
mc_results.to_csv(output / "mc_values.csv")
V_td = {s: 0.0 for s in labels}
V_td["END"] = 0.0

td_logs = []

td_results = pd.DataFrame(index=labels)
td_results["Initial"] = 0.0

for p in range(1, 3):

    for row in games.itertuples():

        old = V_td[row.state]

        next_v = 0.0 if row.terminated else V_td[row.next_state]

        target = row.reward + gamma * next_v

        new = old + alpha * (target - old)

        V_td[row.state] = new

        td_logs.append({
            "pass": p,
            "game": row.game,
            "step": row.step,
            "state": row.state,
            "old_value": old,
            "reward": row.reward,
            "next_value": next_v,
            "target": target,
            "new_value": new
        })

    td_results[f"Pass {p}"] = [V_td[s] for s in labels]

td_updates = pd.DataFrame(td_logs)

display(td_updates)
display(td_results)

td_updates.to_csv(output / "td_updates.csv", index=False)
td_results.to_csv(output / "td_values.csv")
Q = {s: np.zeros(2) for s in labels}

q_logs = []
q_history = []

for p in range(1, 3):

    for row in games.itertuples():

        s = row.state
        a = row.action

        old = Q[s][a]

        max_next = (
            0.0 if row.terminated
            else np.max(Q[row.next_state])
        )

        target = row.reward + gamma * max_next

        new = old + alpha * (target - old)

        Q[s][a] = new

        q_logs.append({
            "pass": p,
            "game": row.game,
            "step": row.step,
            "state": s,
            "action": a,
            "old_q": old,
            "reward": row.reward,
            "max_next_q": max_next,
            "target": target,
            "new_q": new
        })

    for s in labels:
        q_history.append({
            "pass": p,
            "state": s,
            "Stick": Q[s][0],
            "Hit": Q[s][1]
        })

q_updates = pd.DataFrame(q_logs)
q_passes = pd.DataFrame(q_history)

display(q_updates)
display(q_passes)

q_updates.to_csv(output / "q_updates.csv", index=False)
q_passes.to_csv(output / "q_passes.csv", index=False)
q_results = pd.DataFrame.from_dict(
    Q, orient="index", columns=["Stick", "Hit"]
)

def greedy_action(row):
    if np.isclose(row["Hit"], row["Stick"]):
        return "Tie"
    elif row["Hit"] > row["Stick"]:
        return "Hit"
    else:
        return "Stick"

q_results["Greedy"] = q_results.apply(
    greedy_action, axis=1
)

display(q_results)

q_results.to_csv(output / "q_values.csv")
comparison = pd.DataFrame({
    "Model-Based": model_results["V2"],
    "Monte Carlo": mc_results["value"],
    "TD(0)": td_results["Pass 2"],
    "Q(Hit)": q_results["Hit"],
    "Q(Stick)": q_results["Stick"]
})

comparison.index.name = "State"

display(comparison)

comparison.to_csv(output / "comparison.csv")
paper = pd.DataFrame({
    "Model-Based": [-1/3, 0, 0, 0, 0],
    "Monte Carlo": [-1/3, 0, 0, 0, 0],
    "TD(0)": [-0.14003, -0.0181, 0, 0, 0],
    "Q(Hit)": [-0.13922, 0, 0, 0, 0],
    "Q(Stick)": [0, -0.0181, 0, 0, 0]
}, index=labels)

check_rows = []

for method in paper.columns:
    for s in labels:

        expected = paper.loc[s, method]
        actual = comparison.loc[s, method]

        check_rows.append({
            "Method": method,
            "State": s,
            "Paper": expected,
            "Program": actual,
            "Difference": actual - expected
        })

paper_check = pd.DataFrame(check_rows)

display(paper_check.round(8))

paper_check.to_csv(
    output / "paper_vs_program.csv", index=False
)

print("All results match:",
      np.allclose(paper, comparison))

print("Maximum difference:",
      paper_check["Difference"].abs().max())
for file in sorted(output.iterdir()):
    print(file.name)
checks = []

def compare(method, stage, state, expected, actual):
    checks.append({
        "method": method,
        "stage": stage,
        "state_action": state,
        "paper": expected,
        "program": actual,
        "difference": actual - expected
    })

# Model-Based
for sweep in [1, 2]:
    for s in labels:
        expected = -1/3 if s == "A" else 0

        compare(
            "Model-Based", f"Sweep {sweep}", s,
            expected, model_results.loc[s, f"V{sweep}"]
        )

# Monte Carlo
expected_returns = [1, 1, -1, 0, 0, 0, -1, -1]

for i, row in enumerate(mc_returns.to_dict("records")):
    compare(
        "Monte Carlo", f"Visit {i+1}", row["state"],
        expected_returns[i], row["return"]
    )

# TD(0)
expected_td = [
    0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
    -0.073, 0.091, -0.1657, 0, 0, 0,
    -0.14003, -0.0181
]

for i, row in enumerate(td_updates.itertuples()):
    compare(
        "TD(0)", f"Pass {row._1}, Update {i+1}",
        row.state, expected_td[i], row.new_value
    )

# Q-Learning
expected_q = [
    0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
    -0.072, 0.091, -0.1648, 0, 0, 0,
    -0.13922, -0.0181
]

for i, row in enumerate(q_updates.itertuples()):
    action = "Hit" if row.action == 1 else "Stick"

    compare(
        "Q-Learning", f"Update {i+1}",
        f"{row.state}, {action}",
        expected_q[i], row.new_q
    )

detailed_check = pd.DataFrame(checks)

display(detailed_check.round(8))

detailed_check.to_csv(
    output / "detailed_comparison.csv", index=False
)

print("Total checks:", len(detailed_check))
print("All checks passed:",
      np.allclose(detailed_check["difference"], 0))