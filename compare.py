"""Compatibility entry point. Prefer python -m cv_agent compare."""

from cv_agent.evaluation.compare import check_pair as check_pair
from cv_agent.evaluation.compare import compare as compare
from cv_agent.evaluation.compare import main

if __name__ == "__main__":
    main()
