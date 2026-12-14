# Week 02 - Study-Time Statistics

## Purpose and limitations
Explore descriptive statistics and gradient descent. Eight fictional observations do not establish causation or represent a population. The 25-hour outlier is invalid for a daily measurement.

## Data provenance and plan
Self-created synthetic study hours and quiz marks: [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0] and [45, 53, 51, 65, 70, 76, 82, 94]. Walkthrough and optimization inputs are from Sheet 3. No external dataset is needed. Reproduce the walkthrough, compute statistics, test outlier and constant cases, then compare three rates and save evidence. NumPy and Matplotlib are the only direct dependencies.

## Execution (Windows PowerShell)
Run from the repository root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python walkthrough/lesson.py
python walkthrough/statistics_workshop.py
python walkthrough/learn_one_weight.py
python study_time_statistics.py
```
On macOS/Linux use `source .venv/bin/activate`. To regenerate console evidence, run `python study_time_statistics.py > outputs/run_console_output.txt`. To regenerate combined walkthrough evidence, redirect the three walkthrough commands into `outputs/walkthrough_output.txt` (first with `>`, then with `>>`). The main script writes actual_output.txt, test_report.csv, gradient_descent_history.csv and loss_vs_iteration.png. Manual checks are in calculation_steps.txt. Successful tests print PASS.

## Observations
- Mean changes from 3.375000 to 5.750000; median stays 3.250000; population variance increases from 1.859375 to 53.812500.
- Pearson correlation is 0.983756, a descriptive linear association, not a causal result. Constant-vector correlation is undefined and returns None.
- Population variance and covariance divide by n; sample variance divides by n-1. Both SD conventions are reported.
- Each optimization run starts at w=0 and performs 20 updates on the original Sheet 3 one-weight MSE objective. Rates 0.01, 0.05 and 0.1 are compared; 0.1 converges fastest here, not universally. The plot is independent of the study-hour dataset.
