from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_score(title, file, output=None):
    path = Path(file)
    data = np.atleast_1d(np.loadtxt(path))
    averages = [float(np.mean(data[max(0, i - 9) : i + 1])) for i in range(len(data))]
    fig, ax = plt.subplots()
    ax.plot(data, label="score")
    ax.plot(averages, label="10-episode average")
    ax.set(title=title, xlabel="Episode", ylabel="Score")
    ax.grid(True)
    ax.legend()
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=140, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)
    return averages
