# Crypto Signal Predictor

A machine learning model that predicts whether a coin's **next daily close will be higher than today's**, using only information known at today's close. Built as a project for my Bachelor of Artificial Intelligence at NASTP Institute of Information Technology, Lahore.

**This is a learning project, not trading advice.** Daily crypto direction is close to a coin flip, and the point of this project is to test that honestly rather than to promise returns.

**[Try it live](https://kaelvyx.github.io/crypto-signal-predictor/)** (training takes a few minutes in your browser)

## What it does

- Pulls daily candles for 12 coins (BTC, ETH, BNB, XRP, ADA, SOL, DOGE, LINK, LTC, AVAX, DOT, TRX) from the public Hugging Face dataset [rogerdehe/klines-binance](https://huggingface.co/datasets/rogerdehe/klines-binance)
- Builds 19 features per coin per day: returns over several windows, distance from moving averages, RSI, volatility, volume, where the close sits in the day's range, and Bitcoin's own trend as market context
- Splits strictly by time: train up to 2022, validate on 2023, test once on 2024 onward. The day at each boundary is dropped so no label leaks across
- Compares Random Forest, histogram gradient boosting and logistic regression, picks the best on validation AUC, then scores it once on the test period
- Reports it against two baselines (always predict up, and repeat yesterday), plus accuracy on confident days, per-coin accuracy, feature importance and a toy backtest with fees

## Run it

**In the browser:** open the [live version](https://kaelvyx.github.io/crypto-signal-predictor/), or serve this folder from any static host and open `index.html`. It loads Pyodide and scikit-learn, downloads the data and trains the model on your device. No server needed.

**On your computer:**

```bash
pip install -r requirements.txt
python train_local.py
```

This writes `model.joblib` and `results.json`.

## Files

| File | What it is |
| --- | --- |
| `core.py` | Data loading, features, training and evaluation |
| `train_local.py` | Train on your own computer |
| `index.html`, `style.css` | The browser version (Pyodide) |

## Limitations

- Next-day direction is mostly noise. A few points above the baseline is about the best to expect, and it may not hold in other market periods
- The backtest ignores slippage, spreads, taxes and position sizing
- Pooling coins assumes they behave alike; per-coin accuracy varies
- A signal is only valid after that day's candle has closed at 00:00 UTC

## License

MIT
