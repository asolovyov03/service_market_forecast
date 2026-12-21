"""Prophet с годовым ростом цен на услуги в процентах."""

from .prophet_trend import CONFIG as BASE
from .prophet_trend import Model as Model

DRIVER = "services_inflation_yoy"

CONFIG = {
    **BASE,
    "name": "prophet_inflation",
    "features_version": "monthly-fourier-services-cpi-v1",
    "drivers": [{"name": DRIVER, "unit": "% г/г"}],
    "params": {**BASE["params"], "regressors": [DRIVER], "regressor_prior_scale": 0.03},
}
