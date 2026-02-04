import pickle

path = r"data/WESAD/S2/S2.pkl"

with open(path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("Top keys:", data.keys())
print("Signal keys:", data["signal"].keys())
print("Label shape:", len(data["label"]))
print("Subject:", data["subject"])

# cek kunci wrist/chest
if "wrist" in data["signal"]:
    print("Wrist keys:", data["signal"]["wrist"].keys())
if "chest" in data["signal"]:
    print("Chest keys:", data["signal"]["chest"].keys())
