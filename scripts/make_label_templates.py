"""Create the Excel workbook for hand-labelling (answers + resume/job pairs)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.labeling import make_templates

if __name__ == "__main__":
    print("written:", make_templates())
