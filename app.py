# app.py
from flask import Flask, render_template, request
import sympy as sp
import numpy as np

app = Flask(__name__)
x = sp.symbols('x')

# [Insert the method functions from ZOF_CLI.py here, e.g., bisection_method, etc.]

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        method = int(request.form['method'])
        expr_str = request.form['expr']
        f_expr = sp.sympify(expr_str)
        tol = float(request.form.get('tol', 1e-6))
        max_iter = int(request.form.get('max_iter', 100))
        
        try:
            if method == 1:
                a = float(request.form['a'])
                b = float(request.form['b'])
                root, error, iters, details = bisection_method(f_expr, a, b, tol, max_iter)
            elif method == 2:
                a = float(request.form['a'])
                b = float(request.form['b'])
                root, error, iters, details = regula_falsi_method(f_expr, a, b, tol, max_iter)
            elif method == 3:
                x0 = float(request.form['x0'])
                x1 = float(request.form['x1'])
                root, error, iters, details = secant_method(f_expr, x0, x1, tol, max_iter)
            elif method == 4:
                df_expr = sp.diff(f_expr, x)
                x0 = float(request.form['x0'])
                root, error, iters, details = newton_raphson_method(f_expr, df_expr, x0, tol, max_iter)
            elif method == 5:
                g_str = request.form['g_expr']
                g_expr = sp.sympify(g_str)
                x0 = float(request.form['x0'])
                root, error, iters, details = fixed_point_iteration(g_expr, x0, tol, max_iter)
            elif method == 6:
                x0 = float(request.form['x0'])
                delta = float(request.form.get('delta', 1e-4))
                root, error, iters, details = modified_secant_method(f_expr, x0, delta, tol, max_iter)
            
            result = {
                'root': f"{root:.6f}",
                'error': f"{error:.6f}",
                'iters': iters,
                'details': details
            }
        except Exception as e:
            result = {'error': str(e)}
    
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)