# ZOF_CLI.py
import sympy as sp
import numpy as np

x = sp.symbols('x')

def evaluate_function(f_expr, x_val):
    return float(f_expr.subs(x, x_val))

def bisection_method(f_expr, a, b, tol=1e-6, max_iter=100):
    f_a = evaluate_function(f_expr, a)
    f_b = evaluate_function(f_expr, b)
    if f_a * f_b >= 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    
    iterations = []
    for i in range(max_iter):
        c = (a + b) / 2
        f_c = evaluate_function(f_expr, c)
        error = abs(b - a) / 2
        iterations.append((i+1, c, f_c, error))
        if error < tol or abs(f_c) < tol:
            break
        if f_a * f_c < 0:
            b = c
        else:
            a = c
    return c, error, i+1, iterations

def regula_falsi_method(f_expr, a, b, tol=1e-6, max_iter=100):
    f_a = evaluate_function(f_expr, a)
    f_b = evaluate_function(f_expr, b)
    if f_a * f_b >= 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    
    iterations = []
    for i in range(max_iter):
        c = (a * f_b - b * f_a) / (f_b - f_a)
        f_c = evaluate_function(f_expr, c)
        error = abs(c - (a if i == 0 else iterations[-1][1]))
        iterations.append((i+1, c, f_c, error))
        if error < tol or abs(f_c) < tol:
            break
        if f_a * f_c < 0:
            b = c
            f_b = f_c
        else:
            a = c
            f_a = f_c
    return c, error, i+1, iterations

def secant_method(f_expr, x0, x1, tol=1e-6, max_iter=100):
    iterations = []
    for i in range(max_iter):
        f_x0 = evaluate_function(f_expr, x0)
        f_x1 = evaluate_function(f_expr, x1)
        if f_x1 - f_x0 == 0:
            raise ValueError("Division by zero in secant method.")
        x2 = x1 - f_x1 * (x1 - x0) / (f_x1 - f_x0)
        f_x2 = evaluate_function(f_expr, x2)
        error = abs(x2 - x1)
        iterations.append((i+1, x2, f_x2, error))
        if error < tol or abs(f_x2) < tol:
            break
        x0, x1 = x1, x2
    return x2, error, i+1, iterations

def newton_raphson_method(f_expr, df_expr, x0, tol=1e-6, max_iter=100):
    iterations = []
    for i in range(max_iter):
        f_x = evaluate_function(f_expr, x0)
        df_x = evaluate_function(df_expr, x0)
        if df_x == 0:
            raise ValueError("Derivative is zero.")
        x1 = x0 - f_x / df_x
        f_x1 = evaluate_function(f_expr, x1)
        error = abs(x1 - x0)
        iterations.append((i+1, x1, f_x1, error))
        if error < tol or abs(f_x1) < tol:
            break
        x0 = x1
    return x1, error, i+1, iterations

def fixed_point_iteration(g_expr, x0, tol=1e-6, max_iter=100):
    iterations = []
    for i in range(max_iter):
        x1 = evaluate_function(g_expr, x0)
        f_x1 = evaluate_function(g_expr, x1)  # Approximate f(x) as g(x) - x, but for display
        error = abs(x1 - x0)
        iterations.append((i+1, x1, f_x1, error))
        if error < tol:
            break
        x0 = x1
    return x1, error, i+1, iterations

def modified_secant_method(f_expr, x0, delta=1e-4, tol=1e-6, max_iter=100):
    iterations = []
    for i in range(max_iter):
        f_x0 = evaluate_function(f_expr, x0)
        f_x0_delta = evaluate_function(f_expr, x0 + delta)
        if f_x0_delta - f_x0 == 0:
            raise ValueError("Division by zero.")
        x1 = x0 - f_x0 * delta / (f_x0_delta - f_x0)
        f_x1 = evaluate_function(f_expr, x1)
        error = abs(x1 - x0)
        iterations.append((i+1, x1, f_x1, error))
        if error < tol or abs(f_x1) < tol:
            break
        x0 = x1
    return x1, error, i+1, iterations

def main():
    print("Zero of Functions (ZOF) Solver - CLI")
    print("Methods:")
    print("1. Bisection")
    print("2. Regula Falsi")
    print("3. Secant")
    print("4. Newton-Raphson")
    print("5. Fixed Point Iteration")
    print("6. Modified Secant")
    
    method = int(input("Choose method (1-6): "))
    expr_str = input("Enter function f(x) (e.g., 'x**2 - 4'): ")
    f_expr = sp.sympify(expr_str)
    
    tol = float(input("Tolerance (default 1e-6): ") or 1e-6)
    max_iter = int(input("Max iterations (default 100): ") or 100)
    
    try:
        if method == 1:
            a = float(input("a: "))
            b = float(input("b: "))
            root, error, iters, details = bisection_method(f_expr, a, b, tol, max_iter)
        elif method == 2:
            a = float(input("a: "))
            b = float(input("b: "))
            root, error, iters, details = regula_falsi_method(f_expr, a, b, tol, max_iter)
        elif method == 3:
            x0 = float(input("x0: "))
            x1 = float(input("x1: "))
            root, error, iters, details = secant_method(f_expr, x0, x1, tol, max_iter)
        elif method == 4:
            df_expr = sp.diff(f_expr, x)
            x0 = float(input("x0: "))
            root, error, iters, details = newton_raphson_method(f_expr, df_expr, x0, tol, max_iter)
        elif method == 5:
            g_str = input("Enter g(x) (e.g., '2/x' for fixed point): ")
            g_expr = sp.sympify(g_str)
            x0 = float(input("x0: "))
            root, error, iters, details = fixed_point_iteration(g_expr, x0, tol, max_iter)
        elif method == 6:
            x0 = float(input("x0: "))
            delta = float(input("delta (default 1e-4): ") or 1e-4)
            root, error, iters, details = modified_secant_method(f_expr, x0, delta, tol, max_iter)
        else:
            print("Invalid method.")
            return
        
        print("\nIterations:")
        print("Iter | x | f(x) | Error")
        for it in details:
            print(f"{it[0]} | {it[1]:.6f} | {it[2]:.6f} | {it[3]:.6f}")
        print(f"\nFinal Root: {root:.6f}")
        print(f"Final Error: {error:.6f}")
        print(f"Iterations: {iters}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()