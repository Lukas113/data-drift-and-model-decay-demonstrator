from ddmd_demonstrator.dataset.text_completion import SwissDialDataset


def test_length(swiss_dial: SwissDialDataset) -> None:
    assert len(swiss_dial) == 42134


def test_subsets(swiss_dial: SwissDialDataset) -> None:
    subsets = swiss_dial.get_subsets()
    subset_names = {sub.name for sub in subsets}
    assert "de" in subset_names
    assert "ch_lu" in subset_names
    assert "ch_vs" in subset_names
    assert "ch_be" in subset_names
    assert "ch_ag" in subset_names
    assert "ch_bs" in subset_names
    assert "ch_gr" in subset_names
