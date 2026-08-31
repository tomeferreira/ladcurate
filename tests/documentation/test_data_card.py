import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.documentation.data_card import DataCard

#######################################
# Test general DataCard functionality #
#######################################

def test_empty_card():
    card = DataCard(dataset_name="test_dataset")
    card.render()
    compiled = card.compile_card()
    assert isinstance(compiled, str)
    assert "<script>" in compiled
    assert "<style>" in compiled

    markdown = card.get_markdown()
    assert isinstance(markdown, str)

    json_path = card.get_json_path()
    assert isinstance(json_path, str)

########################################
# Test DataCard sections functionality #
########################################

### Summary ###

def test_update_summary_with_authors():
    card = DataCard(dataset_name="test_dataset")
    card.update_summary(
        {
            "dataset_name": "test_dataset",
            "dataset_description": "This is a test dataset.",
            "dataset_link": "https://example.com/test_dataset",
            "datacard_authors":[{"name":"Test Author","team":"Test Team", "role":"Test Role"}],
        }
    )
    card.render()
    markdown = card.get_markdown()
    assert "This is a test dataset." in markdown
    assert "https://example.com/test_dataset" in markdown

def test_update_summary_empty_authors():
    card = DataCard(dataset_name="test_dataset")
    card.update_summary(
        {
            "dataset_name": "test_dataset",
            "dataset_description": "This is a test dataset.",
            "dataset_link": "https://example.com/test_dataset",
            "datacard_authors":[],
        }
    )
    card.render()
    markdown = card.get_markdown()
    assert "This is a test dataset." in markdown
    assert "https://example.com/test_dataset" in markdown

### Authorship ###

def test_update_authorship():
    card = DataCard(dataset_name="test_dataset")
    card.update_authorship(
        {
            "display": True,
            "publishers": {
                "publishing_organizations": ["Test Organization"],
                "industry_types": {
                    "Test Type": "Test Description",
                    "Test Type 2": ""
                },
                "contact_details": {
                    "publishing_poc": "Test POC",
                    "affiliation": "Test Affiliation",
                    "contact": "Test Contact",
                    "mailing_list": "Test Mailing List",
                    "website": "https://example.com/test_organization"
                }
            },
            "dataset_owners": {
                "teams": ["Test Team"],
                "contact_details": {
                    "dataset_owners": ["Test Owner"],
                    "affiliation": "Test Affiliation",
                    "contact": "Test Contact",
                    "group_email": "Test Group Email",
                    "website": "https://example.com/test_team"
                },
                "authors": [
                    {
                        "name": "Test Author",
                        "title": "Test Title",
                        "affiliation": "Test Affiliation",
                        "year": 2024,
                    }
                ]
            },
            "funding_sources": {
                "institutions": ["Test Institution"],
                "funding_or_grant_summaries": "Test Funding Summary",
                "notes": "Test Notes"
            }
        }
    )
    card.render()
    assert "Test Organization" in card.get_markdown()

###
### TODO: Tests for the other sections of the DataCard
###
