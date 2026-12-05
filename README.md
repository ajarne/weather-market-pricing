# What is a degree of forecast error worth?

A daily-high contract settles on a *particular station* and a rounding rule, not on the generic weather forecast for the city. Even an accurate point forecast does not tell you what price to pay for "exactly 28 C".

This is an offline research extract from a larger paper-trading project. [residual_model.py](residual_model.py) estimates uncertainty by station, month and forecast lead time, falling back to broader groups when the history is thin. [example.py](example.py) uses that spread and a normal error assumption to price three mutually exclusive contract outcomes. The example uses synthetic forecast errors, not an archived trading result.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest -v
```

If settlement rounds to the nearest whole degree, "exactly 28 C" covers 27.5 to 28.5 C. Compare the output for a station with history and one without it. The model's minimum spread avoids certainty when a handful of observations happen to agree. The probability is not the price at which an order will fill; this repo does not estimate realised P&L.
