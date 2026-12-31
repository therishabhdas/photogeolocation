import numpy as np
import torch
from src.geo import haversine_km, to_xyz
from src.model import Locator, build_head

def test_distance():
    assert haversine_km(10, 20, 10, 20) == 0
    assert abs(haversine_km(0, 0, 0, 90) - 10007.5) < 1

def test_xyz_is_unit_length():
    p = to_xyz(np.array([[22.5, 88.3], [-33.9, 151.2]]))
    assert np.allclose(np.linalg.norm(p, axis=1), 1)

def test_locator_finds_matching_photo():
    emb = np.eye(2, 768, dtype="float32")
    latlon = np.array([[0.0, 0.0], [45.0, 90.0]])
    saved = {"fit": np.arange(2), "w": 1000, "k": 2, "state": build_head(2).state_dict(),
             "cells": torch.tensor([0, 1]), "centres": torch.zeros(2, 3)}
    rows, _ = Locator(saved, emb, latlon).predict(torch.tensor(emb[1:]))
    assert rows[0] == 1