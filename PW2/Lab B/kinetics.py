import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


t, c_measured = np.loadtxt(
    "kinetics.csv",
    delimiter=",",
    skiprows=1,
    unpack=True,
)

c0 = c_measured[0]


def concentration(k, time):
    return c0 * np.exp(-k * time)


def total_error(values):
    k = values[0]
    predicted = concentration(k, t)
    return np.sum((c_measured - predicted)**2)


result = minimize(
    total_error,
    x0=[0.5],
    method="SLSQP",
    bounds=[(0, 5)],
)

fitted_k = result.x[0]
print("Fitted k:", fitted_k)

smooth_t = np.linspace(t.min(), t.max(), 300)

plt.scatter(t, c_measured, label="Measured data")
plt.plot(
    smooth_t,
    concentration(fitted_k, smooth_t),
    color="red",
    label="Fitted curve",
)
plt.xlabel("Time")
plt.ylabel("Concentration")
plt.legend()
plt.tight_layout()
plt.savefig("kinetics.png")
plt.show()

#READY