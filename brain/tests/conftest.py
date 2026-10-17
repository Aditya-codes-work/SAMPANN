import os
import sys
import tempfile
from pathlib import Path

# outputs, models and feedback from the tests go to a temp folder, not into brain/
os.environ["SAMPANN_BRAIN_OUT"] = tempfile.mkdtemp(prefix="sampann_test_")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
