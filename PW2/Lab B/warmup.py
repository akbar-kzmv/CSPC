from scipy.optimize import newton, minimize


def gradient_descent(derivative, start, step_size, tolerance=1e-10):
    x = float(start)

    for _ in range(10000):
        next_x = x - step_size * derivative(x)
        if abs(next_x - x) < tolerance:
            return next_x
        x = next_x

    raise RuntimeError("Gradient descent did not converge")

def f(x):
    return (x - 3)**2 + 1

def f_prime(x):
    return 2 * (x - 3)

def f_second(x):
    return 2


print("f(x) = (x - 3)^2 + 1, starting at x = 0")
print(f"Gradient descent: {gradient_descent(f_prime, 0, 0.1):.6f}")
print(f"Newton:           {newton(f_prime, 0, fprime=f_second):.6f}")

result = minimize(lambda values: f(values[0]), x0=[0.0], method="SLSQP")
if not result.success:
    raise RuntimeError(result.message)
print(f"SLSQP:            {result.x[0]:.6f}")


def g(x):
    return x**4 - 3*x**2 + x + 5
def g_prime(x):
    return 4*x**3 - 6*x + 1

def g_second(x):
    return 12*x**2 - 6


for start in (0.0, 2.0):
    print(f"\ng(x) = x^4 - 3x^2 + x + 5, starting at x = {start:g}")

    descent_x = gradient_descent(g_prime, start, 0.05)
    print(f"Gradient descent: x = {descent_x:.6f}, g(x) = {g(descent_x):.6f}")

    newton_x = newton(g_prime, start, fprime=g_second)
    point_type = "minimum" if g_second(newton_x) > 0 else "maximum"
    print(
        f"Newton:           x = {newton_x:.6f}, "
        f"g(x) = {g(newton_x):.6f} ({point_type})"
    )

    result = minimize(
        lambda values: g(values[0]),
        x0=[start],
        method="SLSQP",
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    slsqp_x = result.x[0]
    print(f"SLSQP:            x = {slsqp_x:.6f}, g(x) = {g(slsqp_x):.6f}")