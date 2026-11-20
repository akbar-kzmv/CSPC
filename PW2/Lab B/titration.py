import numpy as np
import matplotlib.pyplot as plt


V, pH = np.loadtxt(
    "titration.csv",
    delimiter=",",
    skiprows=1,
    unpack=True,
)

slope = np.gradient(pH, V)
eq_index = np.argmax(slope)
eq_volume = V[eq_index]

print("Equivalence point:", eq_volume, "mL")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(V, pH)
axes[0].axvline(eq_volume, color="red", linestyle="--")
axes[0].set_xlabel("Volume of base (mL)")
axes[0].set_ylabel("pH")
axes[0].set_title("Titration curve")

axes[1].plot(V, slope)
axes[1].axvline(eq_volume, color="red", linestyle="--")
axes[1].set_xlabel("Volume of base (mL)")
axes[1].set_ylabel("pH slope")
axes[1].set_title("Slope of titration curve")

plt.tight_layout()
plt.savefig("titration.png")
plt.show()

#READY