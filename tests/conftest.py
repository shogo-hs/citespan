import sys
from pathlib import Path

# fakes.py を `import fakes` で引けるようにする
sys.path.insert(0, str(Path(__file__).parent))
