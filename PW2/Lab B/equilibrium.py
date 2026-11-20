import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import newton, minimize


K = 15.6

def k_imbalance(x):
    return (2*x)**2 / (1 - x)**2 - K

def imbalance_derivative(x):
    return 8*x / (1 - x)**3

x_newton = newton(
    k_imbalance,
    x0=0.5,
    fprime=imbalance_derivative,
)

def objective(values):
    x = values[0]
    return k_imbalance(x)**2

result = minimize(
    objective,
    x0=[0.5],
    method="SLSQP",
    bounds=[(0, 0.999)],
)

x_slsqp = result.x[0]

print("Equilibrium x (Newton):", x_newton)
print("Equilibrium x (SLSQP):", x_slsqp)

h2 = 1 - x_slsqp
i2 = 1 - x_slsqp
hi = 2 * x_slsqp

print("H2:", h2, "mol")
print("I2:", i2, "mol")
print("HI:", hi, "mol")

x_values = np.linspace(0, 1, 300)

plt.plot(x_values, 1 - x_values, label="H2")
plt.plot(x_values, 1 - x_values, "--", label="I2")
plt.plot(x_values, 2 * x_values, label="HI")
plt.axvline(x_slsqp, color="black", linestyle=":", label="Equilibrium")
plt.scatter([x_slsqp, x_slsqp], [h2, hi], color="black")

plt.xlabel("Reaction extent x")
plt.ylabel("Amount (mol)")
plt.legend()
plt.tight_layout()
plt.savefig("equilibrium.png")
plt.show()

#READY


