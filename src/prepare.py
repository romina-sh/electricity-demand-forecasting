"""Download the two original files at a fixed upstream commit."""
from pathlib import Path
from urllib.request import urlretrieve

base = "https://raw.githubusercontent.com/rezanbt/iran-power-electricity-prediction/17cfb21c80665e8503db526f38072778bbc09a5a/"
Path("data").mkdir(exist_ok=True)
for part in ("Train", "Test"):
    urlretrieve(base + "IranPowerConsum_" + part + ".csv", "data/" + part + ".csv")
