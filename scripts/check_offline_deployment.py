"""Portable replacement: uses packaged held-out fixtures, no real_cache required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_audit_integration import main

if __name__=='__main__':
    main()
