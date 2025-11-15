import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class ChartExporter:

    def __init__(self, df):
        self.df = df
        self.returns = self.df.pct_change().dropna()

    # ─────────────────────────────────────
    #  ANALYSIS FUNCTIONS
    # ─────────────────────────────────────

    def moving_average(self, window=20):
        return self.df.rolling(window).mean()

    def rolling_volatility(self, window=20):
        return self.returns.rolling(window).std() * np.sqrt(252)

    def cumulative_returns(self):
        return (1 + self.returns).cumprod()

    def correlation_matrix(self):
        return self.returns.corr()

    def max_drawdown(self):
        cum = self.cumulative_returns()
        peak = cum.cummax()
        dd = (cum - peak) / peak
        return dd

    def sharpe_ratio(self, rf=0.02):
        # Annualized Sharpe ratio
        return (self.returns.mean() - rf/252) / self.returns.std() * np.sqrt(252)
