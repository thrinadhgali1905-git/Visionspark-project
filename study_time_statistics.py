from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'outputs'
OUT.mkdir(exist_ok=True)
hours = np.array([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 6], dtype=float)
marks = np.array([45, 53, 51, 65, 70, 76, 82, 94], dtype=float)

def summary(x):
    return np.array([x.mean(), np.median(x), x.var(), x.var(ddof=1), x.std(), x.std(ddof=1)])

def correlation(x, y):
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def descent(rate):
    x = np.array([1., 2., 3.])
    y = 2*x
    w = 0.0
    history = []
    for step in range(21):
        residual = w*x-y
        loss = float(np.mean(residual**2))
        gradient = float(2*np.mean(x*residual))
        history.append((step, w, loss, gradient))
        if step < 20:
            w -= rate*gradient
    return history

def main():
    outlier = hours.copy()
    outlier[-1] = 25
    constant = np.full(8, 5.)
    normal, changed = summary(hours), summary(outlier)
    print('Hours:', hours, '\nMarks:', marks)
    for label, a, b in zip(['Mean','Median','Population variance','Sample variance','Population SD','Sample SD'], normal, changed):
        print(f'{label}: normal={a:.6f}, outlier={b:.6f}')
    dot = np.dot([2, 3], [4, 5])
    cov = np.cov(hours, marks, ddof=0)[0,1]
    corr = correlation(hours, marks)
    print('Dot product:', dot)
    print('Population covariance:', cov)
    print('Pearson correlation:', corr)
    print('Outlier correlation:', correlation(outlier, marks))
    print('Constant SD:', constant.std(), 'Correlation:', correlation(constant, marks), '(undefined)')
    histories = {r: descent(r) for r in (0.01, 0.05, 0.1)}
    with (OUT/'gradient_descent_history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rate','iteration','weight','loss','gradient'])
        for rate, rows in histories.items():
            print(f'Rate {rate}: initial loss={rows[0][2]:.9g}, final loss={rows[-1][2]:.9g}, final weight={rows[-1][1]:.9g}')
            for row in rows:
                writer.writerow([rate, *row])
            plt.plot([r[0] for r in rows], [r[2] for r in rows], marker='o', label=str(rate))
    plt.xlabel('Iteration (updates completed)')
    plt.ylabel('Mean squared error')
    plt.title('Gradient descent: loss versus iteration')
    plt.legend(title='Learning rate')
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(OUT/'loss_vs_iteration.png', dpi=160)
    plt.close()
    tests = []
    def check(case, inputs, expected, actual, passed):
        tests.append([case, inputs, expected, str(actual), 'PASS' if passed else 'FAIL'])
    check('T1', 'Original hours', 'Mean 3.375', normal[0], np.isclose(normal[0], 3.375))
    check('T2', 'Original hours', 'Population variance 1.859375', normal[2], np.isclose(normal[2], 1.859375))
    check('T3', 'Replace 6 with 25', 'Mean increases; median unchanged; variance increases', changed.tolist(), changed[0]>normal[0] and changed[1]==normal[1] and changed[2]>normal[2])
    check('T4', 'Constant hours = 5', 'Undefined correlation', correlation(constant, marks), correlation(constant, marks) is None)
    check('T5', '[2,3], [4,5]', 'Dot = 23', dot, dot==23)
    check('T6', 'Rate 0.1, w=0', 'First weight 28/15', histories[.1][1][1], np.isclose(histories[.1][1][1], 28/15))
    for rate, rows in histories.items():
        losses = np.array([r[2] for r in rows])
        check(f'T7-{rate}', f'Rate {rate}', 'Loss nonincreasing and final below initial', losses[-1], bool(np.all(np.diff(losses)<=1e-12) and losses[-1]<losses[0]))
    with (OUT/'test_report.csv').open('w', newline='') as f:
        writer=csv.writer(f); writer.writerow(['Case','Input','Expected','Actual','Result']); writer.writerows(tests)
    for test in tests:
        print(test[0], test[-1])

if __name__ == '__main__':
    import io
    from contextlib import redirect_stdout
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    report = buffer.getvalue()
    (OUT/'actual_output.txt').write_text(report, encoding='utf-8')
    print(report, end='')
