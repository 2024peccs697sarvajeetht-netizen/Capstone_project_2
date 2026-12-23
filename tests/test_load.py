"""Small checks on the data helpers. Owner: Member 3 (Product & MLOps)."""
from freight_opt.data.load import snake
from freight_opt.network.distances import great_circle_km


def test_snake_handles_spaces_symbols_and_camel_case():
    assert snake("PQ First Sent to Client Date") == "pq_first_sent_to_client_date"
    assert snake("Weight (Kilograms)") == "weight_kilograms"
    assert snake("CRSDepTime") == "crs_dep_time"
    assert snake("FlightDate") == "flight_date"


def test_great_circle_known_distance():
    # Chennai airport to Mumbai airport is about 1,030 km in a straight line
    km = great_circle_km(12.99, 80.17, 19.09, 72.87)
    assert 1000 < km < 1060
