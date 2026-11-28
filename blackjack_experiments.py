import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import defaultdict
from pathlib import Path

env = gym.make("Blackjack-v1")

alpha = 0.1
gamma = 1.0

seeds = [11, 22, 33]
checkpoints = [100, 1000, 10000]

print("Environment:", env.spec.id)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)

tables = Path("outputs/tables")
logs = Path("outputs/logs")
plots = Path("outputs/plots")

for folder in [tables, logs, plots]:
    folder.mkdir(parents=True, exist_ok=True)

print("Folders created successfully")

def fixed_policy(state):
    return 1 if state[0] < 20 else 0

print("Fixed policy is ready")

def collect_games(seed, n_games=10000):

    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    records = []

    for game in range(1, n_games + 1):

        state, _ = env.reset(
            seed=seed if game == 1 else None
        )

        for step in range(1, 101):

            action = fixed_policy(state)

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            cutoff = truncated or (
                step == 100 and not terminated
            )

            records.append({
                "seed": seed,
                "game": game,
                "step": step,
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": "END" if terminated else next_state,
                "terminated": terminated,
                "cutoff": cutoff
            })

            state = next_state

            if terminated or cutoff:
                break

    env.close()

    return pd.DataFrame(records)

fixed_data = {}

for seed in seeds:

    df = collect_games(seed)

    fixed_data[seed] = df

    df.to_csv(
        logs / f"fixed_seed_{seed}.csv",
        index=False
    )

    print(
        "Seed:", seed,
        "| Games:", df["game"].nunique(),
        "| Transitions:", len(df),
        "| Cutoffs:", df["cutoff"].sum()
    )

summary = []

for seed, df in fixed_data.items():

    final = df[df["terminated"] & ~df["cutoff"]]

    summary.append({
        "Seed": seed,
        "Games": len(final),
        "Wins": (final["reward"] == 1).sum(),
        "Losses": (final["reward"] == -1).sum(),
        "Draws": (final["reward"] == 0).sum(),
        "Mean reward": final["reward"].mean(),
        "Cutoffs": df["cutoff"].sum()
    })

fixed_summary = pd.DataFrame(summary)

display(fixed_summary)

fixed_summary.to_csv(
    tables / "fixed_policy_summary.csv",
    index=False
)

fixed_summary.set_index("Seed")[
    ["Wins", "Losses", "Draws"]
].plot(
    kind="bar",
    figsize=(9, 5),
    color=["green", "red", "gray"]
)

plt.title("Blackjack Fixed Policy Results")
plt.xlabel("Seed")
plt.ylabel("Number of games")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    plots / "fixed_policy_results.png",
    dpi=300
)

plt.show()

def model_based(df):

    model = df.groupby(
        ["state", "action", "next_state"],
        sort=False
    ).agg(
        count=("reward", "size"),
        mean_reward=("reward", "mean")
    ).reset_index()

    model["probability"] = (
        model["count"] /
        model.groupby(["state", "action"])["count"].transform("sum")
    )

    V = {s: 0.0 for s in df["state"].unique()}
    V["END"] = 0.0

    groups = list(model.groupby("state", sort=False))

    converged = False
    missing = set()

    for row in model.itertuples():
        if row.next_state not in V:
            missing.add(row.state)

    # Identify states affected by missing successors
    while True:
        affected = missing.copy()

        for row in model.itertuples():
            if row.next_state in missing:
                affected.add(row.state)

        if affected == missing:
            break

        missing = affected

    for sweep in range(1, 10001):

        new_V = V.copy()

        for s, rows in groups:

            new_V[s] = sum(
                row.probability *
                (row.mean_reward + gamma *
                 V.get(row.next_state, 0))
                for row in rows.itertuples()
            )

        delta = max(
            abs(new_V[s] - V[s]) for s in V
        )

        V = new_V

        if delta < 0.000001:
            converged = True
            break

    V.pop("END")

    for s in missing:
        V[s] = np.nan

    return V, model, sweep, converged, missing

def monte_carlo(df):

    returns = defaultdict(list)

    for game, episode in df.groupby("game"):

        if not episode["terminated"].iloc[-1]:
            continue

        G = 0.0

        for row in reversed(list(episode.itertuples())):

            G = row.reward + gamma * G
            returns[row.state].append(G)

    V = {
        s: np.mean(values)
        for s, values in returns.items()
    }

    counts = {
        s: len(values)
        for s, values in returns.items()
    }

    return V, counts

def td_learning(df):

    V = defaultdict(float)
    counts = defaultdict(int)

    for row in df.itertuples():

        s = row.state

        next_v = (
            0.0 if row.terminated
            else V[row.next_state]
        )

        target = row.reward + gamma * next_v

        V[s] += alpha * (target - V[s])

        counts[s] += 1

    observed_V = {s: V[s] for s in counts}

    return observed_V, dict(counts)

value_rows = []
model_info = []

for seed in seeds:

    for n in checkpoints:

        df = fixed_data[seed]

        subset = df[df["game"] <= n]

        mb, model, sweeps, converged, missing = model_based(subset)

        mc, mc_counts = monte_carlo(subset)

        td, td_counts = td_learning(subset)

        counts = subset["state"].value_counts().to_dict()

        for s in counts:

            value_rows.append({
                "Seed": seed,
                "Games": n,
                "Player sum": s[0],
                "Dealer": s[1],
                "Usable ace": int(s[2]),
                "Visits": counts[s],
                "Model-Based": mb.get(s, np.nan),
                "Monte Carlo": mc.get(s, np.nan),
                "TD(0)": td.get(s, np.nan)
            })

        model_info.append({
            "Seed": seed,
            "Games": n,
            "Sweeps": sweeps,
            "Converged": converged,
            "Missing affected": len(missing)
        })

        model.to_csv(
            tables / f"model_{seed}_{n}.csv",
            index=False
        )

        print(
            "Seed:", seed,
            "| Games:", n,
            "| Converged:", converged
        )

value_results = pd.DataFrame(value_rows)

model_summary = pd.DataFrame(model_info)

value_results.to_csv(
    tables / "state_values.csv", index=False
)

model_summary.to_csv(
    tables / "model_convergence.csv", index=False
)

display(model_summary)

for seed in seeds:

    for n in checkpoints:

        for ace in [0, 1]:

            subset = value_results[
                (value_results["Seed"] == seed) &
                (value_results["Games"] == n) &
                (value_results["Usable ace"] == ace)
            ]

            for method in [
                "Model-Based",
                "Monte Carlo",
                "TD(0)",
                "Visits"
            ]:

                table = subset.pivot(
                    index="Player sum",
                    columns="Dealer",
                    values=method
                )

                table = table.reindex(
                    index=range(4, 22),
                    columns=range(1, 11)
                )

                name = method.replace(" ", "_")

                table.to_csv(
                    tables /
                    f"{name}_{seed}_{n}_ace{ace}.csv"
                )

print("All value tables saved")

sample = value_results[
    (value_results["Seed"] == 11) &
    (value_results["Games"] == 10000) &
    (value_results["Usable ace"] == 0)
]

for method in [
    "Model-Based",
    "Monte Carlo",
    "TD(0)",
    "Visits"
]:

    print(method)

    table = sample.pivot(
        index="Player sum",
        columns="Dealer",
        values=method
    )

    display(table.round(4))

sample = value_results[
    (value_results["Seed"] == 11) &
    (value_results["Games"] == 10000)
]

frequent = sample.nlargest(3, "Visits")
rare = sample.nsmallest(3, "Visits")

selected = pd.concat([frequent, rare])

selected_states = selected[
    ["Player sum", "Dealer", "Usable ace"]
]

comparison_states = value_results[
    value_results["Seed"] == 11
].merge(
    selected_states,
    on=["Player sum", "Dealer", "Usable ace"]
)

comparison_states = comparison_states.sort_values([
    "Player sum", "Dealer", "Usable ace", "Games"
])

display(comparison_states.round(5))

comparison_states.to_csv(
    tables / "frequent_rare_comparison.csv",
    index=False
)

for ace in [0, 1]:

    subset = value_results[
        (value_results["Seed"] == 11) &
        (value_results["Games"] == 10000) &
        (value_results["Usable ace"] == ace)
    ]

    for method in [
        "Model-Based",
        "Monte Carlo",
        "TD(0)"
    ]:

        matrix = subset.pivot(
            index="Player sum",
            columns="Dealer",
            values=method
        ).reindex(
            index=range(12, 22),
            columns=range(1, 11)
        )

        plt.figure(figsize=(9, 6))

        plt.imshow(
            matrix,
            cmap="RdYlGn",
            vmin=-1,
            vmax=1,
            aspect="auto",
            origin="lower"
        )

        plt.colorbar(label="State value")

        plt.xticks(range(10), range(1, 11))
        plt.yticks(range(10), range(12, 22))

        plt.xlabel("Dealer showing")
        plt.ylabel("Player sum")

        plt.title(
            f"{method} | Usable ace = {ace}"
        )

        plt.tight_layout()

        plt.savefig(
            plots / f"{method}_ace{ace}.png",
            dpi=300
        )

        plt.show()

def choose_action(Q, state, epsilon, rng):

    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.integers(2))

    values = Q.get(state, np.zeros(2))

    best_actions = np.flatnonzero(
        values == np.max(values)
    )

    return int(rng.choice(best_actions))

def train_q_learning(seed, epsilon, n_games=50000):

    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    rng = np.random.default_rng(seed)

    Q = defaultdict(lambda: np.zeros(2))
    visits = defaultdict(lambda: np.zeros(2, dtype=int))

    records = []

    for game in range(1, n_games + 1):

        state, _ = env.reset(
            seed=seed if game == 1 else None
        )

        total_reward = 0

        for step in range(1, 101):

            action = choose_action(
                Q, state, epsilon, rng
            )

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            cutoff = truncated or (
                step == 100 and not terminated
            )

            max_next = (
                0.0 if terminated
                else np.max(Q[next_state])
            )

            target = reward + gamma * max_next

            Q[state][action] += alpha * (
                target - Q[state][action]
            )

            visits[state][action] += 1

            total_reward += reward

            state = next_state

            if terminated or cutoff:
                break

        records.append({
            "Seed": seed,
            "Epsilon": epsilon,
            "Game": game,
            "Reward": total_reward if terminated else np.nan,
            "Steps": step,
            "Cutoff": cutoff
        })

    env.close()

    return dict(Q), dict(visits), pd.DataFrame(records)

trained_models = {}
training_logs = []

for epsilon in [0.2, 0.0]:

    for seed in seeds:

        Q, visits, history = train_q_learning(
            seed, epsilon
        )

        trained_models[(epsilon, seed)] = {
            "Q": Q,
            "visits": visits
        }

        training_logs.append(history)

        history.to_csv(
            logs / f"training_eps{epsilon}_seed{seed}.csv",
            index=False
        )

        print(
            "Epsilon:", epsilon,
            "| Seed:", seed,
            "| Games:", len(history),
            "| Mean reward:", round(history["Reward"].mean(), 4),
            "| Cutoffs:", history["Cutoff"].sum()
        )

training_results = pd.concat(
    training_logs, ignore_index=True
)

training_results.to_csv(
    logs / "q_training_all.csv",
    index=False
)

q_rows = []

for (epsilon, seed), result in trained_models.items():

    Q = result["Q"]
    visits = result["visits"]

    for s, counts in visits.items():

        values = Q[s]

        if values[0] == values[1]:
            greedy = "Tie"
        elif values[0] > values[1]:
            greedy = "Stick"
        else:
            greedy = "Hit"

        q_rows.append({
            "Epsilon": epsilon,
            "Seed": seed,
            "Player sum": s[0],
            "Dealer": s[1],
            "Usable ace": int(s[2]),
            "Q(Stick)": values[0],
            "Q(Hit)": values[1],
            "Stick visits": counts[0],
            "Hit visits": counts[1],
            "Greedy": greedy
        })

q_table = pd.DataFrame(q_rows)

q_table.to_csv(
    tables / "q_values_and_visits.csv",
    index=False
)

display(q_table.head(15))

for epsilon in [0.2, 0.0]:

    for seed in seeds:

        for ace in [0, 1]:

            subset = q_table[
                (q_table["Epsilon"] == epsilon) &
                (q_table["Seed"] == seed) &
                (q_table["Usable ace"] == ace)
            ]

            for method in [
                "Q(Stick)",
                "Q(Hit)",
                "Stick visits",
                "Hit visits",
                "Greedy"
            ]:

                matrix = subset.pivot(
                    index="Player sum",
                    columns="Dealer",
                    values=method
                ).reindex(
                    index=range(4, 22),
                    columns=range(1, 11)
                )

                matrix.to_csv(
                    tables /
                    f"{method}_eps{epsilon}_seed{seed}_ace{ace}.csv"
                )

print("All Q-tables and policy tables saved")

training_results["Block"] = (
    (training_results["Game"] - 1) // 1000 + 1
) * 1000

learning_curve = training_results.groupby(
    ["Epsilon", "Seed", "Block"]
)["Reward"].mean().reset_index()

learning_curve.to_csv(
    tables / "learning_curve.csv",
    index=False
)

display(learning_curve.head(10))

for epsilon in [0.2, 0.0]:

    plt.figure(figsize=(11, 5))

    for seed in seeds:

        subset = learning_curve[
            (learning_curve["Epsilon"] == epsilon) &
            (learning_curve["Seed"] == seed)
        ]

        plt.plot(
            subset["Block"],
            subset["Reward"],
            label=f"Seed {seed}"
        )

    plt.axhline(
        fixed_summary["Mean reward"].mean(),
        color="red",
        linestyle="--",
        label="Fixed policy training baseline"
    )

    plt.title(
        f"Q-Learning Training | Epsilon = {epsilon}"
    )

    plt.xlabel("Training games")
    plt.ylabel("Mean reward per 1000 games")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        plots / f"learning_curve_eps{epsilon}.png",
        dpi=300
    )

    plt.show()

def evaluate_policy(seed, Q=None, n_games=10000):

    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    rng = np.random.default_rng(seed)

    results = []
    cutoffs = 0

    for game in range(1, n_games + 1):

        state, _ = env.reset(
            seed=seed if game == 1 else None
        )

        for step in range(1, 101):

            if Q is None:
                action = fixed_policy(state)
            else:
                action = choose_action(
                    Q, state, 0.0, rng
                )

            state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            if terminated:
                results.append(reward)
                break

            if truncated or step == 100:
                cutoffs += 1
                break

    env.close()

    results = np.array(results)

    return {
        "Games": n_games,
        "Completed": len(results),
        "Wins": int((results == 1).sum()),
        "Losses": int((results == -1).sum()),
        "Draws": int((results == 0).sum()),
        "Mean reward": results.mean(),
        "Cutoffs": cutoffs
    }

evaluation_rows = []

for seed in seeds:

    eval_seed = seed + 1000

    result = evaluate_policy(eval_seed)

    evaluation_rows.append({
        "Method": "Fixed Policy",
        "Training seed": seed,
        "Evaluation seed": eval_seed,
        **result
    })

    for epsilon in [0.2, 0.0]:

        Q = trained_models[(epsilon, seed)]["Q"]

        result = evaluate_policy(eval_seed, Q)

        evaluation_rows.append({
            "Method": f"Q-Learning eps={epsilon}",
            "Training seed": seed,
            "Evaluation seed": eval_seed,
            **result
        })

evaluation = pd.DataFrame(evaluation_rows)

evaluation.to_csv(
    tables / "evaluation_results.csv",
    index=False
)

display(evaluation.round(5))

final_summary = evaluation.groupby("Method").agg({
    "Wins": "sum",
    "Losses": "sum",
    "Draws": "sum",
    "Completed": "sum",
    "Mean reward": "mean",
    "Cutoffs": "sum"
})

final_summary["Win rate (%)"] = (
    final_summary["Wins"] /
    final_summary["Completed"] * 100
)

display(final_summary.round(4))

final_summary.to_csv(
    tables / "final_summary.csv"
)

evaluation.pivot(
    index="Training seed",
    columns="Method",
    values="Mean reward"
).plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Blackjack Policy Evaluation")
plt.xlabel("Training seed")
plt.ylabel("Mean reward")
plt.xticks(rotation=0)
plt.axhline(0, color="black")
plt.legend()
plt.tight_layout()

plt.savefig(
    plots / "final_evaluation.png",
    dpi=300
)

plt.show()