"""WattWise AI source package."""
import pandas as pd
import warnings

# Parquet engine: pandas default ("auto") tries pyarrow first, then fastparquet

# Suppress pandas deprecation warnings
warnings.filterwarnings("ignore", category=UserWarning)

