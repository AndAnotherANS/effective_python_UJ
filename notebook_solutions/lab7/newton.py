import argparse

def newton(
    f: callable,
    df: callable,
    args: argparse.Namespace,
) -> float:
    x = args.x0
    for i in range(args.max_iter):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            raise ValueError("Derivative is zero. No solution found.")
        x_new = x - fx / dfx
        if abs(x_new - x) < args.tol:
            return x_new
        x = x_new
    raise ValueError("Maximum number of iterations reached. No solution found.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Newton's method for root finding.")
    parser.add_argument("function",type=str, help="Function for which to find the root.")
    parser.add_argument("--x0", type=float, required=True, help="Initial guess for the root.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Tolerance for convergence.")
    parser.add_argument("--h", type=float, default=1e-6, help="Step size for numerical derivative.")
    parser.add_argument("--max_iter", type=int, default=100, help="Maximum number of iterations.")
    return parser.parse_args()


def parse_function(func_str: str) -> callable:
    def f(x):
        return eval(func_str)
    return f

if __name__ == "__main__":
    args = parse_args()
    f = parse_function(args.function)
    df = lambda x: (f(x + args.h) - f(x)) / args.h  # Numerical derivative
    root = newton(f, df, args)
    print(f"Root found: {root}")