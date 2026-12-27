# Week 02 – Mathematics & Statistics for Machine Learning

## Project: Study-time Statistics

This project analyzes eight paired observations of daily study hours and quiz marks. It calculates descriptive statistics, vector dot products, covariance, Pearson correlation, tests an outlier and a constant vector, and compares two gradient-descent learning rates.

## Folder contents

- `main.py` – descriptive statistics, dot products, covariance/correlation, outlier and constant-vector tests.
- `gradient_descent.py` – linear-regression gradient descent with learning rates 0.01 and 0.1; creates a loss plot.
- `lesson.py` – exact Sheet 3 Hands-On Code Walkthrough code and inputs.
- `statistics_workshop.py` – exact supplied Sheet 3 numerical workshop code.
- `learn_one_weight.py` – exact supplied Sheet 3 one-weight gradient-descent code.
- `walkthrough.py` – index note for the Sheet 3 scripts.
- `outputs/results.txt` – captured independent-task numerical results and observations.
- `outputs/lesson_output.txt`, `outputs/statistics_workshop_output.txt`, `outputs/learn_one_weight_output.txt` – actual outputs from the supplied Sheet 3 scripts.
- `outputs/calculation_steps.txt` – hand-checkable calculation steps.
- `outputs/loss_comparison.png` – loss against iteration plot.
- `requirements.txt` – Python dependencies.

## Dataset and data provenance

The eight paired observations are synthetic sample values created for this practical assignment; no external dataset or personal data was used.

```python
study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]
```

## Requirements

- Python 3.9 or later
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Run these commands from inside the `week-02` folder:

```bash
python main.py
python lesson.py
python statistics_workshop.py
python learn_one_weight.py
python gradient_descent.py
```

The gradient-descent script saves `outputs/loss_comparison.png`.

## Calculation conventions

- Population variance and standard deviation use `ddof=0`, dividing by N.
- Sample variance and standard deviation use `ddof=1`, dividing by N-1.
- Sample covariance is reported using `ddof=1`; population covariance is also reported using `ddof=0`.
- Pearson correlation is undefined if either input vector has zero standard deviation. The code returns `None` rather than dividing by zero.

## Gradient descent setup

A simple linear regression model `prediction = w*x + b` is optimized using mean squared error. Both study hours and quiz marks are standardized before training so the two learning rates can be compared on a stable scale. The run uses 200 iterations and starts with `w=0` and `b=0`.

## Key observations

1. In this synthetic paired dataset, study hours and quiz marks have a positive correlation. This describes association only; it does not establish that study time caused the marks.
2. Replacing the final study-hour value 5.0 with 25.0 raises the mean and variance sharply, while the median is less affected.
3. A constant vector has zero standard deviation, so Pearson correlation with it is undefined.
4. Compare the two loss curves and final losses to see how the learning rates behave in this run.

## Note about Sheet 3 walkthrough

The supplied Sheet 3 Hands-On Code Walkthrough has now been included exactly in `lesson.py`, with its original inputs and five gradient-descent updates. The supplied `statistics_workshop.py` and `learn_one_weight.py` examples are also included as separate runnable scripts.

## Testing

Run all three scripts using the commands above. Check that:
- statistical values print without errors;
- the constant-vector test reports an undefined correlation cleanly;
- the outlier test displays changed mean and variance;
- gradient descent prints both final losses and creates the graph.
