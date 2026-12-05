"""Price a partition on rounded station temperature using synthetic history."""
from statistics import NormalDist
import numpy as np
import pandas as pd
from residual_model import ResidualUncertaintyModel


def history():
    frame = pd.DataFrame({"station_code": ["LEMD"]*8 + ["EDDM"]*8,
                          "month": [7]*16, "lead_time_bucket": ["12_24h"]*16})
    errors = np.array([-.8, .2, -.5, 1.1, -.4, .6, .3, -.5,
                       -2.8, 2.4, -1.7, 1.6, -2.3, 3.1, -1.4, 1.1])
    return ResidualUncertaintyModel().fit(frame, errors)


def prices(forecast_c, std, target=28):
    dist = NormalDist(forecast_c, std)
    lower, upper = dist.cdf(target-.5), dist.cdf(target+.5)
    return (lower, upper-lower, 1-upper)


if __name__ == "__main__":
    model = history()
    for station in ["LEMD", "UNSEEN"]:
        stats = model.inspect({"station_code": station, "month": 7, "lead_time_bucket": "12_24h"})
        probs = prices(28.2, stats["std"])
        print(f'{station}: {stats["selected_level"]}; fair cents (<28, =28, >28):',
              ', '.join(f'{100*p:.1f}' for p in probs))
