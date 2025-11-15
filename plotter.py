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

  def plot_price(self, out):
    self.df.plot(figsize=(12,6))
    plt.title("Price Chart")
    plt.savefig(out, dpi=300)
    plt.close()
    
  def plot_moving_average(self, out, window=20):
    ma = self.moving_average(window)
    plt.figure(figsize=(12,6))
    plt.plot(self.df, label="Price")
    plt.plot(ma, label=f"{window}-Day MA")
    plt.legend()
    plt.title("Moving Average")
    plt.savefig(out, dpi=300)
    plt.close()
    
  def plot_volatility(self, out, window=20):
    vol = self.rolling_volatility(window)
    vol.plot(figsize=(12,6))
    plt.title("Rolling Volatility")
    plt.savefig(out, dpi=300)
    plt.close()
    
  def plot_cumulative_returns(self, out):
    cum = self.cumulative_returns()
    cum.plot(figsize=(12,6))
    plt.title("Cumulative Returns")
    plt.savefig(out, dpi=300)
    plt.close()
    
  def plot_correlation_heatmap(self, out):
    import seaborn as sns
    plt.figure(figsize=(8,6))
    sns.heatmap(self.correlation_matrix(), annot=True, cmap="viridis")
    plt.title("Correlation Matrix")
    plt.savefig(out, dpi=300)
    plt.close()
  
  def generate_all(self, prefix="report"):
    print("[+] Generating ALL reports...")

    self.plot_subplots(prefix + "_histograms.png")
    self.plot_price(prefix + "_price.png")
    self.plot_moving_average(prefix + "_ma.png")
    self.plot_volatility(prefix + "_volatility.png")
    self.plot_cumulative_returns(prefix + "_cum_returns.png")
    self.plot_correlation_heatmap(prefix + "_corr.png")
    self.export_pdf_dashboard(prefix + "_dashboard.pdf")

    print("[✔] All reports generated!")
    
    