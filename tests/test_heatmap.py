from ui.heatmap import heat_color, normalize_scores, score_intensity


def test_heatmap_normalizes_negative_and_positive_scores():
    values = normalize_scores({(1, 1): -10, (2, 2): 0, (3, 3): 30})
    assert values[(1, 1)] == 0.0
    assert values[(3, 3)] == 1.0
    assert 0.0 < values[(2, 2)] < 1.0


def test_heatmap_maps_constant_scores_to_full_intensity():
    assert normalize_scores({(1, 1): 4, (2, 2): 4}) == {
        (1, 1): 1.0,
        (2, 2): 1.0,
    }


def test_heatmap_preserves_an_empty_mapping():
    assert normalize_scores({}) == {}


def test_score_intensity_clamps_out_of_range_values():
    assert score_intensity(-20, -10, 30) == 0.0
    assert score_intensity(50, -10, 30) == 1.0
    assert score_intensity(0, -10, 30) == 0.25


def test_heat_color_interpolates_cool_to_warm_rgba():
    assert heat_color(0.0) == (54, 116, 181, 88)
    assert heat_color(1.0) == (238, 88, 68, 152)
    assert heat_color(0.5) == (146, 102, 124, 120)
    assert heat_color(-1.0) == heat_color(0.0)
    assert heat_color(2.0) == heat_color(1.0)
