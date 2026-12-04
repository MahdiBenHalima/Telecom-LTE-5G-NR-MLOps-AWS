
import pandas as pd
from src.inference import predict_rb, load_model_and_features

for technology in ["LTE", "NR"]:
    model, features = load_model_and_features(technology)

    values = {feature: 0.0 for feature in features}

    # Example values for a technical smoke test
    values["rb_utilization"] = 50.0

    # Required identifiers
    values["base_station"] = "BS_TEST"
    values["sector"] = "S1"
    values["timestamp"] = "2000-01-01 10:00:00"

    df = pd.DataFrame([values])

    result = predict_rb(
        technology=technology,
        df=df,
        features_already_built=True
    )

    print(f"{technology}: {result}")
