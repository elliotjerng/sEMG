"""
One-time script: generates train_set_raw_400_all_s1_sf1_restbalanced.npy
required by CNN-LSTM. Run this once, then upload the file to Google Drive.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from load_data import load_data

files = [
    "Ninapro Data/s1/S1_A1_E1.mat",
    "Ninapro Data/s1/S1_A1_E2.mat",
    "Ninapro Data/s1/S1_A1_E3.mat",
]

print("Computing features and saving caches (this takes a few minutes)...")
load_data(files, window_len=400, feature="all", save=True, stride=1, subsample_factor=1,
          include_rest=True, rest_mode="balanced")
print("Done. Files saved:")
for f in ["train_set_400_all_s1_sf1_restbalanced.npy",
          "train_set_raw_400_all_s1_sf1_restbalanced.npy",
          "test_set_raw_400_all_s1_sf1_restbalanced.npy"]:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / 1e6
        print(f"  {f}  ({size_mb:.0f} MB)")
