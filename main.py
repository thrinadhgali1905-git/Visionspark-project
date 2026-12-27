"""
Week 02: Mathematics & Statistics for Machine Learning
Run: python main.py
"""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

def safe_correlation(a, b):
    """Return Pearson correlation, or None if either vector is constant."""
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def main():
    print("WEEK 02 - STUDY-TIME STATISTICS")
    print("Study hours:", study_hours.tolist())
    print("Quiz marks :", quiz_marks.tolist())

    print("\\nDESCRIPTIVE STATISTICS (study hours)")
    print(f"Mean: {np.mean(study_hours):.4f}")
    print(f"Median: {np.median(study_hours):.4f}")
    print(f"Population variance: {np.var(study_hours, ddof=0):.4f}")
    print(f"Sample variance: {np.var(study_hours, ddof=1):.4f}")
    print(f"Population standard deviation: {np.std(study_hours, ddof=0):.4f}")
    print(f"Sample standard deviation: {np.std(study_hours, ddof=1):.4f}")

    print("\\nDOT PRODUCT")
    print("Small vectors [1,2,3] · [4,5,6] =", np.dot([1, 2, 3], [4, 5, 6]))
    print("Study hours · quiz marks =", np.dot(study_hours, quiz_marks))

    print("\\nPAIRED OBSERVATIONS")
    print(f"Population covariance: {np.cov(study_hours, quiz_marks, ddof=0)[0,1]:.4f}")
    print(f"Sample covariance: {np.cov(study_hours, quiz_marks, ddof=1)[0,1]:.4f}")
    print(f"Pearson correlation: {safe_correlation(study_hours, quiz_marks):.4f}")

    changed = study_hours.copy()
    changed[-1] = 25.0
    print("\\nOUTLIER TEST (5.0 changed to 25.0)")
    print(f"Original mean={np.mean(study_hours):.4f}, new mean={np.mean(changed):.4f}")
    print(f"Original median={np.median(study_hours):.4f}, new median={np.median(changed):.4f}")
    print(f"Original population variance={np.var(study_hours):.4f}, new variance={np.var(changed):.4f}")

    constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    print("\\nCONSTANT VECTOR TEST")
    print("Standard deviation:", np.std(constant))
    print("Correlation:", safe_correlation(constant, quiz_marks))
    print("Correlation is undefined for a constant vector (zero standard deviation).")

if __name__ == "__main__":
    main()
