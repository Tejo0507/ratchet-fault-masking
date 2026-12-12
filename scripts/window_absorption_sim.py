import numpy as np

S, REPS, SPAN = 0.01, 20, 2000
WINDOWS = [20, 100, 200, 500, 1000]


def main() -> None:
    rng = np.random.default_rng(0)
    print("| Window W | one-step-ahead, median z | N-step-ahead (N=W), median z |")
    print("|---|---|---|")
    for w in WINDOWS:
        z1, zn = [], []
        for _ in range(REPS):
            t = np.arange(2 * w + SPAN)
            x = S * t + rng.standard_normal(len(t))
            for i in range(2 * w, 2 * w + SPAN):
                a = x[i - w:i]
                b = x[i - 2 * w + 1:i - w + 1]
                z1.append((x[i] - a.mean()) / a.std(ddof=1))
                zn.append((x[i] - b.mean()) / b.std(ddof=1))
        print(f"| {w} | {np.median(z1):.2f} | {np.median(zn):.2f} |")
    print(f"one-step-ahead limit sqrt(3) = {np.sqrt(3):.2f}")


if __name__ == "__main__":
    main()
