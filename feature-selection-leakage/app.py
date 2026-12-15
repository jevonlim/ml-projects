import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

N_RUNS = 500

def get_result(data):
    avg = np.mean(data)
    std = np.std(data, ddof=1)
    ste = std / len(data) ** 0.5
    return {"mean": avg, "std": std, "ste": ste}

def make_data(seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(loc=0, scale=1, size=(40,100)))
    y = pd.Series(rng.integers(low=0, high=2, size=40))

    return X, y

def get_leaky_honest_accuracy(seed):
    X_raw, y = make_data(seed)
    selector_leaky = SelectKBest(k=5)

    # LEAKY
    X_selected_leaky = selector_leaky.fit_transform(X_raw, y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    score_leaky = cross_val_score(LogisticRegression(), X_selected_leaky, y, cv=cv)
    accuracy_leaky = score_leaky.mean() * 100

    # HONEST
    model_honest = Pipeline([("select", SelectKBest(k=5)), ("clf", LogisticRegression())])
    score_honest = cross_val_score(model_honest, X_raw, y, cv=cv)
    accuracy_honest = score_honest.mean() * 100
    
    return accuracy_leaky, accuracy_honest

if __name__ == "__main__":
    seeds = []
    leaky_accs = []
    honest_accs = []

    for seed in range(N_RUNS):
        seeds.append(seed)
        l_acc, h_acc = get_leaky_honest_accuracy(seed)
        leaky_accs.append(l_acc)
        honest_accs.append(h_acc)

    # Plot graph to show the trend for leaky and honest accuracies
    bins = np.linspace(-1.25, 101.25, 42)

    plt.hist(leaky_accs, bins=bins, alpha=0.6, label="Leaky")
    plt.hist(honest_accs, bins=bins, alpha=0.6, label="Honest")
    plt.axvline(50, color="black", linestyle="--", label="50% chance")
    plt.xlabel("Cross-validated accuracy (%)")
    plt.ylabel("Number of runs")
    plt.title("Leaky vs Honest Feature Selection on Random Labels\n500 seeds · 5-fold CV · 40 rows × 100 features · SelectKBest(k=5) + LogisticRegression", fontsize=10)
    plt.legend()
    plt.savefig("accuracy_distribution.png")
    plt.show()

    diff = np.array(leaky_accs) - np.array(honest_accs)
    leaky_won = (diff > 0).sum()
    leaky_won_acc = (leaky_won / len(diff)) * 100
    

    results_full = pd.DataFrame({
        "leaky_acc": leaky_accs,
        "honest_acc": honest_accs,
        "diff": diff
    }, index=seeds)

    results_full.index.name = "seed"

    results_full.to_csv("results.csv") # save results to make it reproducable

    leaky_result = get_result(leaky_accs) # return {"mean": avg, "std": std, "ste": ste}
    honest_result = get_result(honest_accs)
    diff_result = get_result(diff)

    summary = pd.DataFrame([leaky_result, honest_result, diff_result], index=["Leaky", "Honest", "Leaky - Honest (paired)"])
    summary = summary.round(2)
    print(summary)
    print(f"Leaky beats honest {leaky_won_acc}% of the time")
    
