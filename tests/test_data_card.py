import os

from src.curatedata.dataset_documentation.data_card import DataCard


def test_create_card():
	card = DataCard("test")

	assert os.path.exists(os.path.join('outputs','data_card_test.md'))