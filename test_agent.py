from src.agent.workflow import car_advisor_agent

car_data = {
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
    "owner_category": "First Owner"
}

input_data = {
    "car_data": car_data,
    "listed_price": 850000,
    "down_payment": 200000,
    "interest": 9.5,
    "years": 5
}

result = car_advisor_agent.invoke(input_data)

print("\n===== USED CAR ADVISOR AGENT =====")

print("Predicted Price:", result["predicted_price"])
print("Deal Analysis:", result["deal_result"])
print("Monthly EMI:", result["emi"])