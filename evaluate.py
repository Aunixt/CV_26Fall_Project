"""Compatibility entry point. Prefer python -m cv_agent evaluate."""

from cv_agent.core.geometry import iou as iou
from cv_agent.core.io import read as read
from cv_agent.evaluation.metrics import evaluate as evaluate
from cv_agent.evaluation.metrics import main
from cv_agent.evaluation.metrics import matches as matches

if __name__ == "__main__":
    main()
