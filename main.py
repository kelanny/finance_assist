import argparse
import pandas as pd
import yfinance as yf
from chart_exporter import ChartExporter


def load_csv(path):
  df = pd.read_csv(path)

  if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")

  return df


def load_yfinance(tickers, start, end):
  data = yf.download(tickers, start=start, end=end, auto_adjust=True)

  # If multiple tickers → MultiIndex columns → use Close only
  if isinstance(data.columns, pd.MultiIndex):
    data = data["Close"]

  # If single ticker → ensure it's a Series renamed consistently
  if isinstance(data, pd.Series):
    data = data.to_frame(name=tickers)
    return data

  
def main():
  parser = argparse.ArgumentParser(description="Stock/Crypto Chart Generator")
  
  # MUTUALLY EXCLUSIVE: user must choose file OR tickers
  source = parser.add_mutually_exclusive_group(required=True)
  
  source.add_argument("--file", type=str, help="CSV file containing OHLCV data")
  source.add_argument("--tickers", type=str, help="Comma-separated stock symbols")
  
  parser.add_argument("--start", type=str, help="Start date for yfinance (YYYY-MM-DD)")
  parser.add_argument("--end", type=str, default=None, help="End date (optional)")
  
  parser.add_argument("--png", type=str, help="Output path for PNG")
  parser.add_argument("--pdf", type=str, help="Output path for PDF dashboard")
  parser.add_argument("--crypto", type=str, help="Cryptocurrency label (optional)")
  parser.add_argument("--all", action="store_true", help="Generate ALL analyses and plots")
  args = parser.parse_args()
  
  # ---------------------------------
  # CHOOSE DATA SOURCE
  # ---------------------------------
  if args.file:
    print("[+] Loading CSV file...")
    df = load_csv(args.file)
  
  elif args.tickers:
    tick_list = [t.strip() for t in args.tickers.split(",")]
    print(f"[+] Downloading data from yfinance for: {tick_list}")
    df = load_yfinance(tick_list, args.start, args.end)
  
  # ---------------------------------
  # Create Chart Exporter
  # ---------------------------------
  exporter = ChartExporter(df)
  if args.all:
    exporter.generate_all(prefix="full_report")
    return  # Skip other outputs
  
  if args.png:
    print("[+] Generating subplot PNG...")
    exporter.plot_subplots(args.png)
  
  if args.pdf:
    print("[+] Creating PDF dashboard...")
    exporter.export_pdf_dashboard(args.pdf)
  
  if args.crypto:
    print(f"[INFO] Crypto mode: {args.crypto}")
  
  print("\n[✔] Completed successfully.\n")


if __name__ == "__main__":
    main()