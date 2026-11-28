import pytest

from src.recommend.ranking import CatalogIndex, Preferences, WeightedDescriptor
from tests.agent_fakes import make_index


@pytest.fixture
def index() -> CatalogIndex:
    return make_index()


def wish(descriptor: str) -> WeightedDescriptor:
    return WeightedDescriptor(descriptor=descriptor)


def ids(index: CatalogIndex, preferences: Preferences) -> list[str]:
    return [item.tea.tea_id for item in index.recommend(preferences).items]


def test_rare_wish_outranks_common_one(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="osmanthus")], limit=1)
    )

    assert ranking.items[0].tea.tea_id == "shop-a:osmanthus-oolong"
    assert ranking.items[0].matched == ["osmanthus"]
    assert ranking.model_version == "5"


def test_specific_note_satisfies_general_wish(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="floral")], limit=5)
    )
    matched = {item.tea.tea_id: item.matched for item in ranking.items}

    assert matched["shop-b:jasmine-green"] == ["floral"]
    assert "shop-a:osmanthus-oolong" in matched


def test_general_note_gives_partial_credit_for_specific_wish(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="jasmine")], limit=5)
    )
    scores = {item.tea.tea_id: item for item in ranking.items}

    assert scores["shop-b:jasmine-green"].score > scores["shop-c:floral-white"].score
    assert scores["shop-c:floral-white"].missing == ["jasmine"]


def test_exclusion_removes_narrower_forms(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="floral")], exclude=["smoke"], limit=10)
    )

    assert "shop-b:campfire-black" not in [item.tea.tea_id for item in ranking.items]
    assert ranking.excluded == 2


def test_avoid_lowers_but_keeps(index: CatalogIndex) -> None:
    plain = index.recommend(Preferences(wanted=[WeightedDescriptor(descriptor="floral")], limit=10))
    avoided = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="floral")], avoid=["bitter"], limit=10)
    )
    before = {item.tea.tea_id: item.score for item in plain.items}
    after = {item.tea.tea_id: item for item in avoided.items}

    assert after["shop-d:raw-cake"].score < before["shop-d:raw-cake"]
    assert after["shop-d:raw-cake"].avoided_present == ["bitter"]


def test_puerh_category_covers_raw_and_ripe(index: CatalogIndex) -> None:
    result = ids(index, Preferences(categories=["puerh"], limit=5))

    assert set(result) == {"shop-c:ripe-cake", "shop-d:raw-cake"}


def test_packagings_of_one_product_count_once(index: CatalogIndex) -> None:
    result = ids(index, Preferences(wanted=[wish("bergamot")], limit=3))

    assert result[0] == "shop-e:bergamot-oolong"
    assert not {"shop-a:earl-grey", "shop-a:earl-grey-tin"} <= set(result)


def test_different_profile_is_a_different_product(index: CatalogIndex) -> None:
    result = ids(index, Preferences(wanted=[wish("bergamot")], limit=5))

    assert "shop-a:earl-grey-cream" in result


def test_shop_cap_is_lifted_when_shops_are_requested(index: CatalogIndex) -> None:
    capped = ids(index, Preferences(limit=3))
    only_a = ids(index, Preferences(shops=["shop-a"], limit=3))

    assert sum(tea_id.startswith("shop-a:") for tea_id in capped) <= 2
    assert len(only_a) == 3


def test_text_evidence_breaks_profile_ties(index: CatalogIndex) -> None:
    ranking = index.recommend(Preferences(wanted=[wish("bergamot")], limit=3))

    assert ranking.items[0].score > ranking.items[1].score


def test_shop_filter_and_unknown_category(index: CatalogIndex) -> None:
    only_e = ids(index, Preferences(wanted=[wish("bergamot")], shops=["shop-e"], limit=5))
    everything = ids(index, Preferences(limit=10))

    assert only_e == ["shop-e:bergamot-oolong"]
    assert len(everything) == 10


def test_without_wishes_richer_profiles_come_first(index: CatalogIndex) -> None:
    ranking = index.recommend(Preferences(exclude=["smoky"], limit=10))

    assert ranking.items[-1].tea.tea_id == "shop-e:plain"


def test_unknown_terms_get_suggestions(index: CatalogIndex) -> None:
    unknown = index.unknown_terms(["osmantus", "jasmine", "smokes"])

    assert unknown == {"osmantus": ["osmanthus"]}
    assert index.resolve("Smoke") == "smoky"


def test_related_note_is_a_marked_fallback(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="osmanthus")], exclude=["sweet"])
    )

    assert ranking.items
    assert all(item.missing == ["osmanthus"] for item in ranking.items)


def test_impossible_request_returns_nothing(index: CatalogIndex) -> None:
    ranking = index.recommend(
        Preferences(wanted=[WeightedDescriptor(descriptor="bergamot")], exclude=["bergamot"])
    )

    assert ranking.items == []
    assert ranking.excluded == 4


def test_similar_moves_towards_and_away_from_notes(index: CatalogIndex) -> None:
    ranking = index.similar("shop-b:campfire-black", more=["floral"], less=["smoky"], limit=3)
    result = [item.tea.tea_id for item in ranking.items]

    assert "shop-b:campfire-black" not in result
    assert result[0] != "shop-a:smoky-lapsang"


def test_similar_respects_exclusions(index: CatalogIndex) -> None:
    ranking = index.similar("shop-a:smoky-lapsang", exclude=["smoky"], limit=5)

    assert all("smoky" not in index.closures[item.tea.tea_id] for item in ranking.items)


def test_find_by_name_tolerates_partial_names(index: CatalogIndex) -> None:
    matches = index.find_by_name("osmanthus oolong tea")

    assert matches[0][0].tea_id == "shop-a:osmanthus-oolong"
    assert index.find_by_name("!!!") == []


def test_general_type_with_a_member_keeps_only_that_member() -> None:
    from src.recommend.ranking import expand_categories

    assert expand_categories(["puerh"]) == {"puerh", "puerh_raw", "puerh_ripe"}
    assert expand_categories(["puerh", "puerh_raw"]) == {"puerh", "puerh_raw"}


def test_packaging_words_do_not_make_a_new_product() -> None:
    from src.recommend.ranking import core_name

    assert core_name("Earl Grey Tea Teabag Sachets") == core_name("Earl Grey, Tin of 20")
    assert core_name("Cream Earl Grey") != core_name("Earl Grey")


def test_years_and_lot_numbers_keep_products_apart() -> None:
    from src.recommend.ranking import core_name

    assert core_name("Autumn 2019 Jingmai Gushu") != core_name("Autumn 2020 Jingmai Gushu")
    assert core_name("Experimental Black #1") != core_name("Experimental Black #2")
    assert core_name("Classic Black Iced Tea") != core_name("Classic Black Tea")


def test_merchandise_and_bundles_are_recognised() -> None:
    from src.recommend.ranking import BUNDLE, MERCHANDISE

    assert MERCHANDISE.search("Sencha Been Gone Graphic Tee")
    assert MERCHANDISE.search("Earl Grey Creme Candle")
    assert not MERCHANDISE.search('2004 Dadugang "1366 Dai Calendar" Raw Pu-erh Tea Cake')
    assert BUNDLE.search("Green Tea Assortment Presentation Box")
    assert not BUNDLE.search("Hakuyo Heirloom Variety Yamabuki Bancha")


def test_synonyms_do_not_outweigh_other_wishes(index: CatalogIndex) -> None:
    similarity = index.text_similarity({"wood": 1.0, "floral": 1.0})
    by_id = dict(zip([tea.card.tea_id for tea in index.teas], similarity, strict=True))

    assert by_id["shop-c:floral-white"] > 0
