"""Run the donor audit and the active SVM-only SECOM imputation comparison."""

from threadpoolctl import threadpool_limits

from audit_secom_donors import main as audit_donors
from compare_secom_imputers import run
from report_svm_imputation import main as report_results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit_donors()
        run()
        report_results()
