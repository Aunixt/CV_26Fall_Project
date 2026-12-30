"""Compatibility entry point. Prefer python -m cv_agent prepare."""

from cv_agent.dataset.d3 import bbox_values as bbox_values
from cv_agent.dataset.d3 import export as export
from cv_agent.dataset.d3 import image_pairs as image_pairs
from cv_agent.dataset.d3 import main
from cv_agent.dataset.d3 import split as split

if __name__ == "__main__":
    main()
