import numpy as np
from scipy.integrate import trapezoid, cumulative_trapezoid
import matplotlib.pyplot as plt

t, y = np.loadtxt("freefall.csv", delimiter=',', skiprows=1, unpack=True)
v = np.gradient(y, t)
a = np.gradient(v, t)

print(np.mean(a)) #Printing the mean value of acceleration

v2 = cumulative_trapezoid(a, t, initial=0) + v[0]
y2 = cumulative_trapezoid(v2, t, initial=0) + y[0]

print(np.max(abs(y2-y))) #Prints the largest difference between these 2 arrays

fig, axes = plt.subplots(3, 1, sharex = True, figsize=(8, 8))

axes[0].plot(t, y)
axes[0].set_ylabel("Position (m)")
axes[0].set_title("Motion")

axes[1].plot(t, v)
axes[1].set_ylabel("Velocity (m/s)")

axes[2].plot(t, a)
axes[2].axhline(-9.81, linestyle="--")
axes[2].set_ylabel("Acceleration (m/s2)")
axes[2].set_xlabel("Time (s)")

plt.tight_layout()
plt.savefig("motion.png")
plt.show()

#Bonus
t, x, y = np.loadtxt("trajectory.csv", delimiter=',', skiprows = 1, unpack = True)
vx = np.gradient(x, t)
ax = np.gradient(vx, t)

vy = np.gradient(y, t)
ay = np.gradient(vy, t)

v = np.sqrt(vx**2 + vy**2)

#Plotting the path
fig, axes = plt.subplots(2, 1, sharex = True, figsize=(8, 8))

