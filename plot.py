import json
import matplotlib.pyplot as plt
import numpy as np

beta_list = []
fitness_list = []
iteration_list = []
binarity_list = []

with open("./history.json", "r") as historyFile:
    data = json.load(historyFile)

    for iteration_data in data:
        beta_list.append(iteration_data["beta"])
        fitness_list.append(iteration_data["fitness"])
        iteration_list.append(iteration_data["iteration"])
        binarity_list.append(iteration_data["binarity"])

max_beta = max(beta_list)
beta_list_normalized = [b /  max_beta for b in beta_list]

start = 0
end = 500

x = iteration_list[start : end]

plt.figure()
plt.plot(x ,  beta_list_normalized[start:end], label = "beta")
plt.plot(x , fitness_list[start:end], label = "fitness")
plt.plot(x , binarity_list[start: end], label = "binary")
plt.xlabel("iteration number")
plt.ylabel("beta, fitness, binarity")
plt.legend(loc="upper left", framealpha = 0.2)
plt.xticks(np.arange(min(x), max(x) + 1, 10), rotation = 70, fontsize = 8) # for the x axis
plt.gca().set_xticks(np.arange(min(x), max(x) + 1, 1), minor = True)
plt.grid(which = "minor", alpha = 0.4)
plt.grid(which = "major", alpha = 0.8)
plt.savefig(f"beta_and_fitness_vs_iter_{start}_to_{end}.png", dpi = 500 )
plt.show()