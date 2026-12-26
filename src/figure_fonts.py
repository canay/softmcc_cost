"""The two typefaces of the data figures: D1 (axis titles and tick labels) is Inter, D2 (panel letters, notes, legends) is Barlow. Both are under the SIL Open Font License, see fonts/OFL.txt."""
from pathlib import Path

from matplotlib.font_manager import FontProperties

FILES = {"D1": "Inter-Regular.otf", "D2": "Barlow-Regular.ttf"}


def data_roles(size=8.0):
    folder = Path(__file__).resolve().parent / "fonts"
    return {role: FontProperties(fname=str(folder / name), size=size) for role, name in FILES.items()}
