"""Compatibility entry point. Prefer python -m cv_agent replay."""

from cv_agent.app.replay import main
from cv_agent.simulation import FakeSAM as FakeSAM
from cv_agent.simulation import FakeTools as FakeTools
from cv_agent.simulation import FakeVLM as FakeVLM

if __name__ == "__main__":
    main()
