"""Compatibility entry point. Prefer python -m cv_agent demo."""

from cv_agent.evaluation.demo import demo as demo
from cv_agent.evaluation.demo import main

if __name__ == "__main__":
    main()
