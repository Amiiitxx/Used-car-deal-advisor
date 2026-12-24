"""Unit tests for car_tools: EMI, deal evaluation, and input validation."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.agent.tools.car_tools import (
    calculate_emi,
    calculate_emi_details,
    calculate_fuel_cost,
    compare_cars,
    evaluate_deal,
    predict_and_evaluate_car,
    predict_car_price,
    validate_car_data,
)
from src.agent.workflow import chat_advisor_graph, detect_intent


def _sample_car_data(**overrides):
    data = {
        "brand": "Hyundai",
        "model": "Creta",
        "body_type": "SUV",
        "manufacturing_year": 2022,
        "kilometres_driven": 35000,
        "fuel_type": "Petrol",
        "transmission": "Manual",
        "owner_count": 1,
        "engine_cc": 1497,
        "registration_city": "Kochi",
        "registration_state": "Kerala",
        "km_per_year": 8750,
        "owner_category": "First Owner",
    }
    data.update(overrides)
    return data


class TestCalculateEMI(unittest.TestCase):
    def test_standard_emi(self):
        emi = calculate_emi(850000, 200000, 9.5, 5)
        self.assertAlmostEqual(emi, 13651.21, places=2)

    def test_zero_interest_emi(self):
        emi = calculate_emi(600000, 120000, 0, 4)
        # 480000 / 48 months = 10000.0
        self.assertEqual(emi, 10000.0)

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            calculate_emi(0, 0, 9.5, 5)
        with self.assertRaises(ValueError):
            calculate_emi(500000, 500000, 9.5, 5)
        with self.assertRaises(ValueError):
            calculate_emi(500000, -1000, 9.5, 5)
        with self.assertRaises(ValueError):
            calculate_emi(500000, 100000, -2.0, 5)
        with self.assertRaises(ValueError):
            calculate_emi(500000, 100000, 9.5, 0)


class TestEvaluateDeal(unittest.TestCase):
    def test_good_fair_and_overpriced_deals(self):
        good = evaluate_deal(800000, 900000)
        self.assertEqual(good["status"], "GOOD DEAL")

        fair = evaluate_deal(850000, 896420.25)
        self.assertEqual(fair["status"], "FAIR DEAL")

        overpriced = evaluate_deal(1000000, 900000)
        self.assertEqual(overpriced["status"], "OVERPRICED")

    def test_zero_or_negative_prices_raise_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_deal(850000, 0)
        with self.assertRaises(ValueError):
            evaluate_deal(0, 850000)
        with self.assertRaises(ValueError):
            evaluate_deal(850000, -50000)


class TestCarDataValidationAndPrediction(unittest.TestCase):
    def test_maruti_alias_normalized_to_maruti_suzuki(self):
        validated = validate_car_data(
            _sample_car_data(brand="Maruti", model="Swift", body_type="Hatchback")
        )
        self.assertEqual(validated["brand"], "Maruti Suzuki")

    def test_unknown_categorical_raises_value_error(self):
        with self.assertRaises(ValueError):
            validate_car_data(_sample_car_data(brand="UnknownBrand"))
        with self.assertRaises(ValueError):
            validate_car_data(_sample_car_data(fuel_type="Hydrogen"))

    def test_predict_car_price_with_maruti_suzuki(self):
        price = predict_car_price(
            _sample_car_data(brand="Maruti Suzuki", model="Swift", body_type="Hatchback")
        )
        self.assertGreater(price, 0)

    def test_predict_and_evaluate_car(self):
        res = predict_and_evaluate_car(
            brand="Hyundai",
            model="Creta",
            body_type="SUV",
            manufacturing_year=2022,
            kilometres_driven=35000,
            fuel_type="Petrol",
            transmission="Manual",
            listed_price=850000,
        )
        self.assertIn("predicted_price_inr", res)
        self.assertIn("deal_evaluation", res)
        self.assertEqual(res["data_source"], "synthetic_xgboost_model")


class TestFuelCostAndComparison(unittest.TestCase):
    def test_calculate_fuel_cost_petrol_defaults(self):
        res = calculate_fuel_cost(1600, "Petrol")
        self.assertEqual(res["fuel_type"], "Petrol")
        # 1600 km / 16 km/l * 105 = 10500.0
        self.assertEqual(res["monthly_fuel_cost_inr"], 10500.0)
        self.assertEqual(res["annual_fuel_cost_inr"], 126000.0)

    def test_compare_cars_from_synthetic_dataset(self):
        res = compare_cars("Hyundai", "Creta", "Kia", "Seltos")
        self.assertGreater(res["car_1"]["matching_listings"], 0)
        self.assertGreater(res["car_2"]["matching_listings"], 0)
        self.assertEqual(res["data_source"], "synthetic_dataset_6500")

    def test_intent_detection(self):
        self.assertEqual(detect_intent("Compare Hyundai Creta and Kia Seltos"), "car_comparison")
        self.assertEqual(detect_intent("Calculate EMI for 8 lakh loan"), "emi_calculation")
        self.assertEqual(detect_intent("Monthly fuel cost for 1000 km"), "fuel_cost")
        self.assertEqual(detect_intent("Is 8.5 lakh a good deal for Creta?"), "deal_evaluation")
        self.assertEqual(detect_intent("Predict price of 2022 Swift"), "price_prediction")
        self.assertEqual(detect_intent("What documents are needed for RC transfer?"), "general_question")


class TestEMIToolWorkflowRegression(unittest.TestCase):
    def test_calculate_emi_details_returns_valid_json_dict(self):
        result = calculate_emi_details(850000, 200000, 9.5, 5)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["car_price_inr"], 850000.0)
        self.assertEqual(result["down_payment_inr"], 200000.0)
        self.assertEqual(result["loan_amount_inr"], 650000.0)
        self.assertEqual(result["annual_interest_rate_percent"], 9.5)
        self.assertEqual(result["tenure_years"], 5)
        self.assertEqual(result["tenure_months"], 60)
        self.assertAlmostEqual(result["monthly_emi_inr"], 13651.21, places=2)
        # Ensure JSON-serializable object
        serialized = json.dumps(result)
        self.assertIsInstance(json.loads(serialized), dict)

    @patch("src.agent.workflow._get_genai_client")
    def test_langgraph_emi_tool_calling_workflow(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        call_obj = SimpleNamespace(
            name="calculate_emi_details",
            args={
                "price": 850000,
                "down_payment": 200000,
                "interest": 9.5,
                "years": 5,
            },
        )
        first_resp = SimpleNamespace(
            function_calls=[call_obj],
            candidates=[SimpleNamespace(content=None)],
            text=None,
        )
        second_resp = SimpleNamespace(
            function_calls=[],
            candidates=[],
            text="Your estimated monthly EMI is ₹13,651.21.",
        )
        mock_client.models.generate_content.side_effect = [first_resp, second_resp]

        out = chat_advisor_graph.invoke(
            {
                "user_message": "EMI for ₹8,50,000 car, ₹2,00,000 down, 9.5% for 5 years",
                "history": [],
                "intent": "general_question",
                "tool_calls_made": [],
                "response_text": "",
            }
        )

        self.assertEqual(out["intent"], "emi_calculation")
        self.assertEqual(len(out["tool_calls_made"]), 1)
        tc = out["tool_calls_made"][0]
        self.assertEqual(tc["tool"], "calculate_emi_details")
        self.assertFalse(tc["is_error"])
        self.assertIsInstance(tc["result"], dict)
        self.assertAlmostEqual(tc["result"]["monthly_emi_inr"], 13651.21, places=2)

    @patch("src.agent.workflow._get_genai_client")
    def test_langgraph_emi_tool_error_marks_is_error(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        bad_call = SimpleNamespace(
            name="calculate_emi_details",
            args={
                "price": 500000,
                "down_payment": 600000,
                "interest": 9.5,
                "years": 5,
            },
        )
        first_resp = SimpleNamespace(
            function_calls=[bad_call],
            candidates=[SimpleNamespace(content=None)],
            text=None,
        )
        second_resp = SimpleNamespace(
            function_calls=[],
            candidates=[],
            text="Down payment cannot exceed the car price.",
        )
        mock_client.models.generate_content.side_effect = [first_resp, second_resp]

        out = chat_advisor_graph.invoke(
            {
                "user_message": "EMI for 5 lakh car with 6 lakh down payment",
                "history": [],
                "intent": "general_question",
                "tool_calls_made": [],
                "response_text": "",
            }
        )

        tc = out["tool_calls_made"][0]
        self.assertTrue(tc["is_error"])
        self.assertIn("error", tc["result"])
        self.assertNotIn("monthly_emi_inr", tc["result"])


if __name__ == "__main__":
    unittest.main()
