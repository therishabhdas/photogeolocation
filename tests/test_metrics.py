from src.metrics import haversine_km

def test_same_point():
    assert haversine_km(22, 88, 22, 88) == 0

def test_one_degree_at_equator():
    assert abs(haversine_km(0, 0, 0, 1) - 111.195) < 0.01