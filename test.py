import duckdb
import json
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
import statsmodels.formula.api as smf
import torch
from lxml import etree, html
import requests
import requests_cache
from urllib.parse import urlencode

from mizani.breaks import breaks_width
from plotnine import *
from polars import col as c

theme_set(theme_minimal())


session = requests_cache.CachedSession(
    cache_name="requests_cache",
    backend="sqlite",
    expire_after=None
)




requests_cache.install_cache(
    cache_name="requests_cache",
    backend="sqlite",
    expire_after=None
)

base_url = "https://en.wikipedia.org/w/api.php"
params = {
    'action': 'query',
    'format': 'json',
    'prop': 'pageviews',
    'titles': 'Emily Brontë'
}

headers = {
    "User-Agent": "DataScienceBook/1.0 (tarnold2@richmond.edu)"
}

session.get(base_url, params=params, headers=headers)



url = "https://lite.cnn.com/"
headers = {
    "User-Agent": "DataScienceBook/1.0 (tarnold2@richmond.edu)"
}

response = requests.get(url, headers=headers)
html_text = response.text