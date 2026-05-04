import matplotlib.pyplot as plt
import numpy as np
plt.switch_backend('pgf')


def styleplot(fig, savefile, width=8, height=4):
    fig.set_size_inches(width, height)
    plt.tight_layout()
    # plt.gcf().subplots_adjust(bottom=0.15)
    fig.savefig(savefile, dpi=400)

# Assuming that there are 10 data points for each category in the chart
n_groups = 10

# Generating random data to mimic the distribution in the provided graph
# Success rates are high and mean times are relatively low for RL, and vice versa for MPPI
rl_success_rate = np.array([122/139*100, 67/102*100, 51/92*100, 49/91*100, 42/86*100, 47/89*100, 37/82*100, 31/78*100, 31/78*100, 27/75*100])
mmpi_success_rate = np.array([64, 43, 31, 18, 8, 2, 1, 0, 0, 0])

# X axis points for the groups
index = np.arange(n_groups)
bar_width = 0.35

# Plotting the success rate
fig, ax = plt.subplots(1, 1, figsize=(15, 10))

# Grouped bar chart for mean success time
ax.bar(index, rl_success_rate, bar_width, label='RL', color='skyblue')
ax.bar(index + bar_width, mmpi_success_rate, bar_width, label='MPC', color='orange')

# Labels and Custom x-axis tick labels, etc.
ax.set_xlabel('Measurment Noise [cm]')
ax.set_ylabel('Success rate [%]')
ax.set_xticks(index + bar_width / 2)
ax.set_xticklabels([f'{i:.2f}' for i in np.linspace(1, 10, n_groups)])
ax.legend()

# Adjust layout
plt.tight_layout()


styleplot(fig, 'rl_compare.png', width=8, height=5)
# Show the plot
# plt.show()
